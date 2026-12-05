#include "tracker.hpp"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <numeric>
#include <tuple>

#include "tools/logger.hpp"
#include "tools/math_tools.hpp"

namespace auto_aim
{
namespace
{
template <typename T>
void load_yaml(const YAML::Node & node, const char * key, T & value)
{
  if (node[key]) value = node[key].as<T>();
}
}  // namespace

Tracker::Tracker(const std::string & config_path, Solver & solver)
: solver_{solver},
  detect_count_(0),
  temp_lost_count_(0),
  state_{"lost"},
  pre_state_{"lost"},
  last_timestamp_(std::chrono::steady_clock::now()),
  omni_target_priority_{ArmorPriority::fifth}
{
  auto yaml = YAML::LoadFile(config_path);
  enemy_color_ = (yaml["enemy_color"].as<std::string>() == "red") ? Color::red : Color::blue;
  min_detect_count_ = yaml["min_detect_count"].as<int>();
  max_temp_lost_count_ = yaml["max_temp_lost_count"].as<int>();
  outpost_max_temp_lost_count_ = yaml["outpost_max_temp_lost_count"].as<int>();
  normal_temp_lost_count_ = max_temp_lost_count_;

  const auto outpost = yaml["outpost"];
  if (outpost && outpost.IsMap()) {
    load_yaml(outpost, "spin_speed", outpost_config_.spin_speed);
    load_yaml(outpost, "max_height_offset", outpost_config_.max_height_offset);
    int observation_max_age_ms =
      static_cast<int>(outpost_config_.observation_max_age.count());
    load_yaml(outpost, "observation_max_age_ms", observation_max_age_ms);
    outpost_config_.observation_max_age = std::chrono::milliseconds(observation_max_age_ms);

    const auto direction = outpost["direction"];
    if (direction && direction.IsMap()) {
      load_yaml(direction, "min_samples", outpost_config_.direction_min_samples);
      load_yaml(direction, "min_span", outpost_config_.direction_min_span);
      load_yaml(direction, "yaw_noise", outpost_config_.yaw_noise);
    }

    const auto height = outpost["height"];
    if (height && height.IsMap()) {
      auto & config = outpost_config_.height;
      load_yaml(height, "step", config.height_step);
      load_yaml(height, "measurement_variance", config.measurement_variance);
      load_yaml(height, "process_variance_per_second", config.process_variance_per_second);
      load_yaml(height, "initial_frames", config.initial_frames);
      load_yaml(height, "remap_frames", config.remap_frames);
      load_yaml(height, "gate", config.gate);
      load_yaml(height, "consistency", config.consistency);
      int observation_max_gap_ms = static_cast<int>(config.max_observation_gap.count());
      load_yaml(height, "max_observation_gap_ms", observation_max_gap_ms);
      config.max_observation_gap = std::chrono::milliseconds(observation_max_gap_ms);
    }
  }

  auto & config = outpost_config_;
  config.height.initial_frames = std::max(1, config.height.initial_frames);
  config.height.remap_frames = std::max(1, config.height.remap_frames);
  config.height.height_step = std::max(0.0, config.height.height_step);
  config.height.measurement_variance = std::max(0.0, config.height.measurement_variance);
  config.height.process_variance_per_second =
    std::max(0.0, config.height.process_variance_per_second);
  config.height.gate = std::max(0.0, config.height.gate);
  config.height.consistency = std::max(0.0, config.height.consistency);
  config.direction_min_samples = std::max(1, config.direction_min_samples);
  config.direction_min_span = std::max(0.0, config.direction_min_span);
  config.yaw_noise = std::max(0.0, config.yaw_noise);
  config.spin_speed = std::max(0.0, config.spin_speed);
  config.max_height_offset = std::max(0.0, config.max_height_offset);
}

std::string Tracker::state() const { return state_; }

std::list<Target> Tracker::track(
  std::list<Armor> & armors, std::chrono::steady_clock::time_point t, bool use_enemy_color)
{
  auto dt = tools::delta_time(t, last_timestamp_);
  last_timestamp_ = t;

  // 时间间隔过长，说明可能发生了相机离线
  if (state_ != "lost" && dt > 0.1) {
    tools::logger()->warn("[Tracker] Large dt: {:.3f}s", dt);
    state_ = "lost";
  }
  // 过滤掉非我方装甲板
  armors.remove_if([&](const auto_aim::Armor & a) { return a.color != enemy_color_; });

  // 过滤前哨站顶部装甲板
  // armors.remove_if([this](const auto_aim::Armor & a) {
  //   return a.name == ArmorName::outpost &&
  //          solver_.oupost_reprojection_error(a, 27.5 * CV_PI / 180.0) <
  //            solver_.oupost_reprojection_error(a, -15 * CV_PI / 180.0);
  // });

  // 优先选择靠近图像中心的装甲板
  armors.sort([](const Armor & a, const Armor & b) {
    cv::Point2f img_center(1440 / 2, 1080 / 2);  // TODO
    auto distance_1 = cv::norm(a.center - img_center);
    auto distance_2 = cv::norm(b.center - img_center);
    return distance_1 < distance_2;
  });

  // 按优先级排序，优先级最高在首位(优先级越高数字越小，1的优先级最高)
  armors.sort(
    [](const auto_aim::Armor & a, const auto_aim::Armor & b) { return a.priority < b.priority; });

  bool found;
  if (state_ == "lost") {
    found = set_target(armors, t);
  }

  else {
    found = update_target(armors, t);
  }

  state_machine(found);

  // Use the age of accepted observations, independent of camera frame rate.
  if (
    state_ != "lost" && target_.name == ArmorName::outpost &&
    !target_.outpost_observation_fresh(t)) {
    state_ = "lost";
    return {};
  }

  // 发散检测
  if (state_ != "lost" && target_.diverged()) {
    tools::logger()->debug("[Tracker] Target diverged!");
    state_ = "lost";
    return {};
  }

  // 收敛效果检测：
  if (
    target_.name != ArmorName::outpost &&
    std::accumulate(
      target_.ekf().recent_nis_failures.begin(), target_.ekf().recent_nis_failures.end(), 0) >=
    (0.4 * target_.ekf().window_size)) {
    tools::logger()->debug("[Target] Bad Converge Found!");
    state_ = "lost";
    return {};
  }

  if (state_ == "lost") return {};

  std::list<Target> targets = {target_};
  return targets;
}

std::tuple<omniperception::DetectionResult, std::list<Target>> Tracker::track(
  const std::vector<omniperception::DetectionResult> & detection_queue, std::list<Armor> & armors,
  std::chrono::steady_clock::time_point t, bool use_enemy_color)
{
  omniperception::DetectionResult switch_target{std::list<Armor>(), t, 0, 0};
  omniperception::DetectionResult temp_target{std::list<Armor>(), t, 0, 0};
  if (!detection_queue.empty()) {
    temp_target = detection_queue.front();
  }

  auto dt = tools::delta_time(t, last_timestamp_);
  last_timestamp_ = t;

  // 时间间隔过长，说明可能发生了相机离线
  if (state_ != "lost" && dt > 0.1) {
    tools::logger()->warn("[Tracker] Large dt: {:.3f}s", dt);
    state_ = "lost";
  }

  // 优先选择靠近图像中心的装甲板
  armors.sort([](const Armor & a, const Armor & b) {
    cv::Point2f img_center(1440 / 2, 1080 / 2);  // TODO
    auto distance_1 = cv::norm(a.center - img_center);
    auto distance_2 = cv::norm(b.center - img_center);
    return distance_1 < distance_2;
  });

  // 按优先级排序，优先级最高在首位(优先级越高数字越小，1的优先级最高)
  armors.sort([](const Armor & a, const Armor & b) { return a.priority < b.priority; });

  bool found;
  if (state_ == "lost") {
    found = set_target(armors, t);
  }

  // 此时主相机画面中出现了优先级更高的装甲板，切换目标
  else if (state_ == "tracking" && !armors.empty() && armors.front().priority < target_.priority) {
    found = set_target(armors, t);
    tools::logger()->debug("auto_aim switch target to {}", ARMOR_NAMES[armors.front().name]);
  }

  // 此时全向感知相机画面中出现了优先级更高的装甲板，切换目标
  else if (
    state_ == "tracking" && !temp_target.armors.empty() &&
    temp_target.armors.front().priority < target_.priority && target_.convergened()) {
    state_ = "switching";
    switch_target = omniperception::DetectionResult{
      temp_target.armors, t, temp_target.delta_yaw, temp_target.delta_pitch};
    omni_target_priority_ = temp_target.armors.front().priority;
    found = false;
    tools::logger()->debug("omniperception find higher priority target");
  }

  else if (state_ == "switching") {
    found = !armors.empty() && armors.front().priority == omni_target_priority_;
  }

  else if (state_ == "detecting" && pre_state_ == "switching") {
    found = set_target(armors, t);
  }

  else {
    found = update_target(armors, t);
  }

  pre_state_ = state_;
  // 更新状态机
  state_machine(found);

  // During omni switching target_ still belongs to the previous target.
  if (
    state_ != "lost" && state_ != "switching" &&
    !(state_ == "detecting" && pre_state_ == "switching") &&
    target_.name == ArmorName::outpost && !target_.outpost_observation_fresh(t)) {
    state_ = "lost";
    return {switch_target, {}};
  }

  // 发散检测
  if (state_ != "lost" && target_.diverged()) {
    tools::logger()->debug("[Tracker] Target diverged!");
    state_ = "lost";
    return {switch_target, {}};  // 返回switch_target和空的targets
  }

  if (state_ == "lost") return {switch_target, {}};  // 返回switch_target和空的targets

  std::list<Target> targets = {target_};
  return {switch_target, targets};
}

void Tracker::state_machine(bool found)
{
  if (state_ == "lost") {
    if (!found) return;

    state_ = "detecting";
    detect_count_ = 1;
  }

  else if (state_ == "detecting") {
    if (found) {
      detect_count_++;
      if (detect_count_ >= min_detect_count_) state_ = "tracking";
    } else {
      detect_count_ = 0;
      state_ = "lost";
    }
  }

  else if (state_ == "tracking") {
    if (found) return;

    temp_lost_count_ = 1;
    state_ = "temp_lost";
  }

  else if (state_ == "switching") {
    if (found) {
      state_ = "detecting";
    } else {
      temp_lost_count_++;
      if (temp_lost_count_ > 200) state_ = "lost";
    }
  }

  else if (state_ == "temp_lost") {
    if (found) {
      state_ = "tracking";
    } else {
      temp_lost_count_++;
      if (target_.name == ArmorName::outpost)
        //前哨站的temp_lost_count需要设置的大一些
        max_temp_lost_count_ = outpost_max_temp_lost_count_;
      else
        max_temp_lost_count_ = normal_temp_lost_count_;

      if (temp_lost_count_ > max_temp_lost_count_) state_ = "lost";
    }
  }
}

bool Tracker::set_target(std::list<Armor> & armors, std::chrono::steady_clock::time_point t)
{
  if (armors.empty()) return false;

  auto & armor = armors.front();
  if (armor.name == ArmorName::outpost) {
    if (
      !solver_.try_solve(armor) || !armor.xyz_in_world.allFinite() ||
      !armor.ypr_in_world.allFinite() || !armor.ypd_in_world.allFinite()) {
      return false;
    }
  } else {
    solver_.solve(armor);
  }

  // 根据兵种优化初始化参数
  auto is_balance = (armor.type == ArmorType::big) &&
                    (armor.name == ArmorName::three || armor.name == ArmorName::four ||
                     armor.name == ArmorName::five);

  if (is_balance) {
    Eigen::VectorXd P0_dig{{1, 64, 1, 64, 1, 64, 0.4, 100, 1, 1, 1}};
    target_ = Target(armor, t, 0.2, 2, P0_dig);
  }

  else if (armor.name == ArmorName::outpost) {
    // Independent heights use the fixed 102 mm model, without vertical velocity.
    Eigen::VectorXd P0_dig{
      {1, 64, 1, 64, outpost_config_.height.measurement_variance, 0, 0.4, 9, 1e-4, 0, 0}};
    target_ = Target(armor, t, 0.2765, 3, P0_dig, outpost_config_);
  }

  else if (armor.name == ArmorName::base) {
    Eigen::VectorXd P0_dig{{1, 64, 1, 64, 1, 64, 0.4, 100, 1e-4, 0, 0}};
    target_ = Target(armor, t, 0.3205, 3, P0_dig);
  }

  else {
    Eigen::VectorXd P0_dig{{1, 64, 1, 64, 1, 64, 0.4, 100, 1, 1, 1}};
    target_ = Target(armor, t, 0.2, 4, P0_dig);
  }

  return true;
}

bool Tracker::update_target(std::list<Armor> & armors, std::chrono::steady_clock::time_point t)
{
  target_.predict(t);

  int found_count = 0;
  double min_x = 1e10;  // 画面最左侧
  for (const auto & armor : armors) {
    if (armor.name != target_.name || armor.type != target_.armor_type) continue;
    found_count++;
    min_x = armor.center.x < min_x ? armor.center.x : min_x;
  }

  if (found_count == 0) return false;

  bool outpost_updated = false;
  for (auto & armor : armors) {
    if (
      armor.name != target_.name || armor.type != target_.armor_type
      //  || armor.center.x != min_x
    )
      continue;

    if (target_.name == ArmorName::outpost) {
      if (!solver_.try_solve(armor)) continue;
      // Target validates association, finite poses and duplicate observations.
      outpost_updated = target_.update(armor) || outpost_updated;
    } else {
      solver_.solve(armor);
      target_.update(armor);
    }
  }

  return target_.name != ArmorName::outpost || outpost_updated;
}

}  // namespace auto_aim