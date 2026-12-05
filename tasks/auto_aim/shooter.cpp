#include "shooter.hpp"

#include <yaml-cpp/yaml.h>

#include "tools/logger.hpp"
#include "tools/math_tools.hpp"

namespace auto_aim
{
Shooter::Shooter(const std::string & config_path) : last_command_{false, false, 0, 0}
{
  auto yaml = YAML::LoadFile(config_path);
  first_tolerance_ = yaml["first_tolerance"].as<double>() / 57.3;    // degree to rad
  second_tolerance_ = yaml["second_tolerance"].as<double>() / 57.3;  // degree to rad
  judge_distance_ = yaml["judge_distance"].as<double>();
  auto_fire_ = yaml["auto_fire"].as<bool>();
}

bool Shooter::shoot(
  const io::Command & command, const auto_aim::Aimer & aimer,
  const std::list<auto_aim::Target> & targets, const Eigen::Vector3d & gimbal_pos)
{
  return shoot(command, aimer, targets, gimbal_pos, std::chrono::steady_clock::now());
}

bool Shooter::shoot(
  const io::Command & command, const auto_aim::Aimer & aimer,
  const std::list<auto_aim::Target> & targets, const Eigen::Vector3d & gimbal_pos,
  std::chrono::steady_clock::time_point decision_time)
{
  if (!command.control || targets.empty() || !auto_fire_) {
    last_was_outpost_ = false;
    return false;
  }

  auto target_x = targets.front().ekf_x()[0];
  auto target_y = targets.front().ekf_x()[2];
  auto tolerance = std::sqrt(tools::square(target_x) + tools::square(target_y)) > judge_distance_
                     ? second_tolerance_
                     : first_tolerance_;
  if (targets.front().name == ArmorName::outpost) {
    const auto & point = aimer.debug_aim_point;
    const bool eligible = point.valid && point.locked_id >= 0 &&
      targets.front().armor_height_known(point.locked_id) &&
      targets.front().outpost_observation_fresh(decision_time) &&
      std::isfinite(command.yaw) && std::isfinite(command.pitch) && gimbal_pos.allFinite();
    // Use the final command so left/right gun offsets are included. Wrap yaw
    // differences at +/-pi and require pitch alignment for the three heights.
    const bool fire = eligible && last_was_outpost_ && last_command_.control &&
      std::abs(tools::limit_rad(last_command_.yaw - command.yaw)) < tolerance * 2 &&
      std::abs(last_command_.pitch - command.pitch) < tolerance * 2 &&
      std::abs(tools::limit_rad(gimbal_pos[0] - command.yaw)) < tolerance &&
      std::abs(gimbal_pos[1] - command.pitch) < tolerance;
    last_command_ = command;
    last_was_outpost_ = eligible;
    return fire;
  }
  last_was_outpost_ = false;
  // tools::logger()->debug("d(command.yaw) is {:.4f}", std::abs(last_command_.yaw - command.yaw));
  if (
    std::abs(last_command_.yaw - command.yaw) < tolerance * 2 &&  //此时认为command突变不应该射击
    std::abs(gimbal_pos[0] - last_command_.yaw) < tolerance &&    //应该减去上一次command的yaw值
    aimer.debug_aim_point.valid) {
    last_command_ = command;
    return true;
  }

  last_command_ = command;
  return false;
}

}  // namespace auto_aim