#include "target.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

#include "tools/logger.hpp"
#include "tools/math_tools.hpp"

namespace auto_aim
{
Target::Target(
  const Armor & armor, std::chrono::steady_clock::time_point t, double radius, int armor_num,
  Eigen::VectorXd P0_dig, const OutpostConfig & outpost_config)
: name(armor.name),
  armor_type(armor.type),
  jumped(false),
  last_id(0),
  armor_num_(armor_num),
  switch_count_(0),
  update_count_(0),
  is_switch_(false),
  is_converged_(false),
  is_outpost_(armor.name == ArmorName::outpost),
  outpost_config_(outpost_config),
  outpost_height_(outpost_config_.height),
  t_(t)
{
  auto r = radius;
  priority = armor.priority;
  const Eigen::VectorXd & xyz = armor.xyz_in_world;
  const Eigen::VectorXd & ypr = armor.ypr_in_world;

  // 旋转中心的坐标
  auto center_x = xyz[0] + r * std::cos(ypr[0]);
  auto center_y = xyz[1] + r * std::sin(ypr[0]);
  auto center_z = xyz[2];

  // x vx y vy z vz a w r l h
  // a: angle
  // w: angular velocity
  // l: r2 - r1
  // h: z2 - z1
  Eigen::VectorXd x0{{center_x, 0, center_y, 0, center_z, 0, ypr[0], 0, r, 0, 0}};  //初始化预测量
  Eigen::MatrixXd P0 = P0_dig.asDiagonal();

  // 防止夹角求和出现异常值
  auto x_add = [](const Eigen::VectorXd & a, const Eigen::VectorXd & b) -> Eigen::VectorXd {
    Eigen::VectorXd c = a + b;
    c[6] = tools::limit_rad(c[6]);
    return c;
  };

  ekf_ = tools::ExtendedKalmanFilter(x0, P0, x_add);  //初始化滤波器（预测量、预测量协方差）
  if (is_outpost_) {
    outpost_observed_t_ = t;
    has_outpost_observation_ = true;
    outpost_initial_z_ = xyz[2];
    outpost_height_.observe(0, xyz[2], t, armor.confidence);
    // The constructor already consumed plate 0 at this capture time.
    outpost_has_planar_[0] = true;
    outpost_planar_t_[0] = t;
    try_decide_outpost_direction(0, ypr[0], t);
  }
}

Target::Target(double x, double vyaw, double radius, double h)
: name(ArmorName::three), armor_num_(4), t_(std::chrono::steady_clock::now())
{
  Eigen::VectorXd x0{{x, 0, 0, 0, 0, 0, 0, vyaw, radius, 0, h}};
  Eigen::VectorXd P0_dig{{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}};
  Eigen::MatrixXd P0 = P0_dig.asDiagonal();

  // 防止夹角求和出现异常值
  auto x_add = [](const Eigen::VectorXd & a, const Eigen::VectorXd & b) -> Eigen::VectorXd {
    Eigen::VectorXd c = a + b;
    c[6] = tools::limit_rad(c[6]);
    return c;
  };

  ekf_ = tools::ExtendedKalmanFilter(x0, P0, x_add);  //初始化滤波器（预测量、预测量协方差）
}

void Target::predict(std::chrono::steady_clock::time_point t)
{
  auto dt = tools::delta_time(t, t_);
  predict(dt);
  t_ = t;
}

void Target::predict(double dt)
{
  if (is_outpost_) {
    if (!std::isfinite(dt)) return;
    // MPC also predicts backwards. Only the state time moves; observation age
    // always remains tied to the actual capture that updated the filter.
    t_ += std::chrono::duration_cast<std::chrono::steady_clock::duration>(
      std::chrono::duration<double>(dt));
    outpost_height_.advance(t_);
  }

  // 状态转移矩阵
  // clang-format off
  Eigen::MatrixXd F{
    {1, dt,  0,  0,  0,  0,  0,  0,  0,  0,  0},
    {0,  1,  0,  0,  0,  0,  0,  0,  0,  0,  0},
    {0,  0,  1, dt,  0,  0,  0,  0,  0,  0,  0},
    {0,  0,  0,  1,  0,  0,  0,  0,  0,  0,  0},
    {0,  0,  0,  0,  1, dt,  0,  0,  0,  0,  0},
    {0,  0,  0,  0,  0,  1,  0,  0,  0,  0,  0},
    {0,  0,  0,  0,  0,  0,  1, dt,  0,  0,  0},
    {0,  0,  0,  0,  0,  0,  0,  1,  0,  0,  0},
    {0,  0,  0,  0,  0,  0,  0,  0,  1,  0,  0},
    {0,  0,  0,  0,  0,  0,  0,  0,  0,  1,  0},
    {0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  1}
  };
  // clang-format on

  // Piecewise White Noise Model
  // https://github.com/rlabbe/Kalman-and-Bayesian-Filters-in-Python/blob/master/07-Kalman-Filter-Math.ipynb
  double v1, v2;
  if (name == ArmorName::outpost) {
    v1 = 4;  // 前哨站加速度方差
    v2 = 4;  // 前哨站角加速度方差
  } else {
    v1 = 100;  // 加速度方差
    v2 = 400;  // 角加速度方差
  }
  auto a = dt * dt * dt * dt / 4;
  auto b = dt * dt * dt / 2;
  auto c = dt * dt;
  // 预测过程噪声偏差的方差
  // clang-format off
  Eigen::MatrixXd Q{
    {a * v1, b * v1,      0,      0,      0,      0,      0,      0, 0, 0, 0},
    {b * v1, c * v1,      0,      0,      0,      0,      0,      0, 0, 0, 0},
    {     0,      0, a * v1, b * v1,      0,      0,      0,      0, 0, 0, 0},
    {     0,      0, b * v1, c * v1,      0,      0,      0,      0, 0, 0, 0},
    {     0,      0,      0,      0, a * v1, b * v1,      0,      0, 0, 0, 0},
    {     0,      0,      0,      0, b * v1, c * v1,      0,      0, 0, 0, 0},
    {     0,      0,      0,      0,      0,      0, a * v2, b * v2, 0, 0, 0},
    {     0,      0,      0,      0,      0,      0, b * v2, c * v2, 0, 0, 0},
    {     0,      0,      0,      0,      0,      0,      0,      0, 0, 0, 0},
    {     0,      0,      0,      0,      0,      0,      0,      0, 0, 0, 0},
    {     0,      0,      0,      0,      0,      0,      0,      0, 0, 0, 0}
  };
  // clang-format on

  if (is_outpost_) {
    F(4, 5) = 0.0;
    Q.block<2, 2>(4, 4).setZero();
    sync_outpost_height();
  }

  // 防止夹角求和出现异常值
  auto f = [&](const Eigen::VectorXd & x) -> Eigen::VectorXd {
    Eigen::VectorXd x_prior = F * x;
    x_prior[6] = tools::limit_rad(x_prior[6]);
    return x_prior;
  };

  // The outpost direction initializer supplies a prior, not a permanent speed clamp.
  this->convergened();

  ekf_.predict(F, Q, f);
  if (is_outpost_) sync_outpost_height();
}

void Target::try_decide_outpost_direction(
  int id, double yaw, std::chrono::steady_clock::time_point t)
{
  if (!is_outpost_ || outpost_dir_decided_) return;
  if (outpost_dir_n_ > 0 && t <= outpost_dir_last_t_) return;
  const double dt = std::chrono::duration<double>(t - outpost_dir_t0_).count();

  if (outpost_dir_n_ == 0 || dt > 0.5) {
    outpost_dir_id0_ = id;
    outpost_dir_yaw0_ = yaw;
    outpost_dir_t0_ = t;
    outpost_dir_last_t_ = t;
    for (auto & v : outpost_dir_sse_) v = 0.0;
    for (auto & v : outpost_dir_sum_) v = 0.0;
    outpost_dir_n_ = 1;
    return;
  }

  outpost_dir_last_t_ = t;

  const double d_id =
    static_cast<double>(id - outpost_dir_id0_) * 2.0 * CV_PI / OUTPOST_ARMOR_NUM;
  // 0: +0.8π，1: -0.8π，2: 静止（w = 0）
  constexpr double spin_hyp[3] = {1.0, -1.0, 0.0};
  for (int k = 0; k < 3; k++) {
    const double pred =
      outpost_dir_yaw0_ + spin_hyp[k] * outpost_config_.spin_speed * dt + d_id;
    const double r = tools::limit_rad(yaw - pred);
    outpost_dir_sse_[k] += r * r;
    outpost_dir_sum_[k] += r;
  }
  outpost_dir_n_++;
  if (
    outpost_dir_n_ < outpost_config_.direction_min_samples ||
    dt < outpost_config_.direction_min_span)
    return;

  const double n = static_cast<double>(outpost_dir_n_);
  double centred[3];
  for (int k = 0; k < 3; k++)
    centred[k] = outpost_dir_sse_[k] - outpost_dir_sum_[k] * outpost_dir_sum_[k] / n;

  int best = 0;
  for (int k = 1; k < 3; k++)
    if (centred[k] < centred[best]) best = k;
  int second = (best == 0) ? 1 : 0;
  for (int k = 0; k < 3; k++) {
    if (k == best) continue;
    if (centred[k] < centred[second]) second = k;
  }

  const double threshold =
    3.0 * n * outpost_config_.yaw_noise * outpost_config_.yaw_noise;
  if (centred[second] - centred[best] < threshold) return;

  const double yaw_span = tools::limit_rad(yaw - d_id - outpost_dir_yaw0_);
  const double w_implied = yaw_span / dt;

  double w = 0.0;
  if (best != 2) {
    if (std::abs(w_implied) < 0.5 * outpost_config_.spin_speed) return;
    w = spin_hyp[best] * outpost_config_.spin_speed;
  }

  ekf_.x[7] = w;
  ekf_.P.row(7).setZero();
  ekf_.P.col(7).setZero();
  ekf_.P(7, 7) = 0.09;  // σ = 0.3 rad/s
  outpost_dir_decided_ = true;
  tools::logger()->info("[Target] outpost spin direction decided: {:.3f} rad/s", w);
}

bool Target::update(const Armor & armor)
{
  if (is_outpost_ &&
      (!armor.xyz_in_world.allFinite() || !armor.ypr_in_world.allFinite() ||
       !armor.ypd_in_world.allFinite() ||
       (has_outpost_observation_ && t_ < outpost_observed_t_)))
    return false;

  // 装甲板匹配
  int id = 0;
  auto min_angle_error = 1e10;
  auto second_angle_error = 1e10;
  const std::vector<Eigen::Vector4d> & xyza_list = armor_xyza_list();

  std::vector<std::pair<Eigen::Vector4d, int>> xyza_i_list;
  for (int i = 0; i < armor_num_; i++) {
    xyza_i_list.push_back({xyza_list[i], i});
  }

  std::sort(
    xyza_i_list.begin(), xyza_i_list.end(),
    [](const std::pair<Eigen::Vector4d, int> & a, const std::pair<Eigen::Vector4d, int> & b) {
      Eigen::Vector3d ypd1 = tools::xyz2ypd(a.first.head(3));
      Eigen::Vector3d ypd2 = tools::xyz2ypd(b.first.head(3));
      return ypd1[2] < ypd2[2];
    });

  // Keep the existing nearest-three association, including the two-plate case.
  const int candidate_count = std::min<int>(3, xyza_i_list.size());
  if (candidate_count == 0) return false;
  for (int i = 0; i < candidate_count; i++) {
    const auto & xyza = xyza_i_list[i].first;
    Eigen::Vector3d ypd = tools::xyz2ypd(xyza.head(3));
    auto angle_error = std::abs(tools::limit_rad(armor.ypr_in_world[0] - xyza[3])) +
                       std::abs(tools::limit_rad(armor.ypd_in_world[0] - ypd[0]));

    if (std::abs(angle_error) < std::abs(min_angle_error)) {
      second_angle_error = min_angle_error;
      id = xyza_i_list[i].second;
      min_angle_error = angle_error;
    } else if (angle_error < second_angle_error) {
      second_angle_error = angle_error;
    }
  }

  if (is_outpost_) {
    if (min_angle_error > 0.9 || second_angle_error - min_angle_error < 0.15) return false;
    if (std::abs(armor.xyz_in_world[2] - outpost_initial_z_) > outpost_config_.max_height_offset)
      return false;
    if (std::hypot(armor.xyz_in_world[0], armor.xyz_in_world[1]) < 0.1) return false;
    const auto predicted = h_armor_xyz(ekf_.x, id);
    if (!predicted.allFinite() || predicted.head<2>().norm() < 0.1) return false;
    // Height keeps all same-frame observations to reject conflicting duplicates.
    outpost_height_.observe(id, armor.xyz_in_world[2], t_, armor.confidence);
    if (outpost_has_planar_[id] && t_ <= outpost_planar_t_[id]) return false;
    outpost_has_planar_[id] = true;
    outpost_planar_t_[id] = t_;
    try_decide_outpost_direction(id, armor.ypr_in_world[0], t_);
    outpost_observed_t_ = t_;
    has_outpost_observation_ = true;
  }

  if (id != 0) jumped = true;

  if (id != last_id) {
    is_switch_ = true;
  } else {
    is_switch_ = false;
  }

  if (is_switch_) switch_count_++;

  last_id = id;
  update_count_++;

  if (is_outpost_) {
    update_outpost_planar(armor, id);
    sync_outpost_height();
  } else {
    update_ypda(armor, id);
  }
  return true;
}

void Target::sync_outpost_height()
{
  ekf_.x[5] = 0.0;
  if (!outpost_height_.initialized(0)) return;
  ekf_.x[4] = outpost_height_.prior_height(0);
  ekf_.P.row(4).setZero();
  ekf_.P.col(4).setZero();
  ekf_.P(4, 4) = outpost_height_.variance(0);
}

void Target::update_outpost_planar(const Armor & armor, int id)
{
  const double angle = ekf_.x[6] + id * 2 * CV_PI / OUTPOST_ARMOR_NUM;
  const auto xyz = h_armor_xyz(ekf_.x, id);
  const double rho = std::hypot(xyz[0], xyz[1]);
  if (rho < 0.1) return;
  const double dx_da = ekf_.x[8] * std::sin(angle);
  const double dy_da = -ekf_.x[8] * std::cos(angle);
  const double dx_dr = -std::cos(angle);
  const double dy_dr = -std::sin(angle);
  // clang-format off
  Eigen::MatrixXd H_armor_xy{
    {1, 0, 0, 0, 0, 0, dx_da, 0, dx_dr, 0, 0},
    {0, 0, 1, 0, 0, 0, dy_da, 0, dy_dr, 0, 0}
  };
  // clang-format on

  Eigen::MatrixXd H = Eigen::MatrixXd::Zero(4, 11);
  H.row(0) = (-xyz[1] * H_armor_xy.row(0) + xyz[0] * H_armor_xy.row(1)) / (rho * rho);
  H.row(2) = (xyz[0] * H_armor_xy.row(0) + xyz[1] * H_armor_xy.row(1)) / rho;
  H(3, 6) = 1.0;

  const double observed_rho = armor.xyz_in_world.head<2>().norm();
  const double observed_bearing = std::atan2(armor.xyz_in_world[1], armor.xyz_in_world[0]);
  const double facing = tools::limit_rad(armor.ypr_in_world[0] - observed_bearing);
  Eigen::Vector4d noise(4e-3, 1.0, std::log(std::abs(facing) + 1) + 1,
                        std::log(observed_rho + 1) / 200 + 9e-2);
  const auto h = [&](const Eigen::VectorXd & x) -> Eigen::VectorXd {
    const auto p = h_armor_xyz(x, id);
    return Eigen::Vector4d(std::atan2(p[1], p[0]), 0.0, p.head<2>().norm(),
                          tools::limit_rad(x[6] + id * 2 * CV_PI / OUTPOST_ARMOR_NUM));
  };
  const auto subtract = [](const Eigen::VectorXd & a, const Eigen::VectorXd & b) {
    Eigen::VectorXd residual = a - b;
    residual[0] = tools::limit_rad(residual[0]);
    residual[3] = tools::limit_rad(residual[3]);
    return residual;
  };

  ekf_.update(Eigen::Vector4d(observed_bearing, 0.0, observed_rho, armor.ypr_in_world[0]),
              H, noise.asDiagonal(), h, subtract);
}

void Target::update_ypda(const Armor & armor, int id)
{
  //观测jacobi
  Eigen::MatrixXd H = h_jacobian(ekf_.x, id);
  // Eigen::VectorXd R_dig{{4e-3, 4e-3, 1, 9e-2}};
  auto center_yaw = std::atan2(armor.xyz_in_world[1], armor.xyz_in_world[0]);
  auto delta_angle = tools::limit_rad(armor.ypr_in_world[0] - center_yaw);
  Eigen::VectorXd R_dig{
    {4e-5, 4e-5, log(std::abs(delta_angle) + 1),
     log(std::abs(armor.ypd_in_world[2]) + 1) / 200 + 9e-2}};

  //测量过程噪声偏差的方差
  Eigen::MatrixXd R = R_dig.asDiagonal();

  // 定义非线性转换函数h: x -> z
  auto h = [&](const Eigen::VectorXd & x) -> Eigen::Vector4d {
    Eigen::VectorXd xyz = h_armor_xyz(x, id);
    Eigen::VectorXd ypd = tools::xyz2ypd(xyz);
    auto angle = tools::limit_rad(x[6] + id * 2 * CV_PI / armor_num_);
    return {ypd[0], ypd[1], ypd[2], angle};
  };

  // 防止夹角求差出现异常值
  auto z_subtract = [](const Eigen::VectorXd & a, const Eigen::VectorXd & b) -> Eigen::VectorXd {
    Eigen::VectorXd c = a - b;
    c[0] = tools::limit_rad(c[0]);
    c[1] = tools::limit_rad(c[1]);
    c[3] = tools::limit_rad(c[3]);
    return c;
  };

  const Eigen::VectorXd & ypd = armor.ypd_in_world;
  const Eigen::VectorXd & ypr = armor.ypr_in_world;
  Eigen::VectorXd z{{ypd[0], ypd[1], ypd[2], ypr[0]}};  //获得观测量

  ekf_.update(z, H, R, h, z_subtract);
}

Eigen::VectorXd Target::ekf_x() const { return ekf_.x; }

const tools::ExtendedKalmanFilter & Target::ekf() const { return ekf_; }

std::vector<Eigen::Vector4d> Target::armor_xyza_list() const
{
  std::vector<Eigen::Vector4d> _armor_xyza_list;

  for (int i = 0; i < armor_num_; i++) {
    auto angle = tools::limit_rad(ekf_.x[6] + i * 2 * CV_PI / armor_num_);
    Eigen::Vector3d xyz = h_armor_xyz(ekf_.x, i);
    _armor_xyza_list.push_back({xyz[0], xyz[1], xyz[2], angle});
  }
  return _armor_xyza_list;
}

bool Target::diverged() const
{
  auto r_ok = ekf_.x[8] > 0.05 && ekf_.x[8] < 0.5;
  auto l_ok = ekf_.x[8] + ekf_.x[9] > 0.05 && ekf_.x[8] + ekf_.x[9] < 0.5;

  if (r_ok && l_ok) return false;

  tools::logger()->debug("[Target] r={:.3f}, l={:.3f}", ekf_.x[8], ekf_.x[9]);
  return true;
}

bool Target::convergened()
{
  if (this->name != ArmorName::outpost && update_count_ > 3 && !this->diverged()) {
    is_converged_ = true;
  }

  //前哨站特殊判断
  if (this->name == ArmorName::outpost && update_count_ > 10 && !this->diverged()) {
    is_converged_ = true;
  }

  return is_converged_;
}

bool Target::armor_height_known(int id) const
{
  if (!is_outpost_) return true;
  return outpost_height_.known(id) && outpost_height_.sigma(id, t_) <= 0.035;
}

bool Target::outpost_armor_usable(int id, bool require_facing) const
{
  if (!is_outpost_ || !armor_height_known(id)) return false;
  if (!require_facing) return true;
  const double angle = tools::limit_rad(
    ekf_.x[6] + id * 2 * CV_PI / OUTPOST_ARMOR_NUM - std::atan2(ekf_.x[2], ekf_.x[0]));
  if (std::abs(angle) > 70 / 57.3) return false;
  if (std::abs(ekf_.x[7]) < 0.3) return true;
  return ekf_.x[7] > 0 ? angle < 60 / 57.3 : angle > -60 / 57.3;
}

int Target::outpost_aim_id(bool require_facing) const
{
  int selected = -1;
  double distance = std::numeric_limits<double>::infinity();
  for (int id = 0; id < OUTPOST_ARMOR_NUM; ++id) {
    if (!outpost_armor_usable(id, require_facing)) continue;
    const double d = h_armor_xyz(ekf_.x, id).head<2>().squaredNorm();
    if (d < distance) { distance = d; selected = id; }
  }
  return selected;
}

bool Target::outpost_observation_fresh(std::chrono::steady_clock::time_point now) const
{
  if (!is_outpost_ || !has_outpost_observation_ || now < outpost_observed_t_) return false;
  return now - outpost_observed_t_ <= outpost_config_.observation_max_age;
}

// 计算出装甲板中心的坐标（考虑长短轴）
Eigen::Vector3d Target::h_armor_xyz(const Eigen::VectorXd & x, int id) const
{
  auto angle = tools::limit_rad(x[6] + id * 2 * CV_PI / armor_num_);
  auto use_l_h = (armor_num_ == 4) && (id == 1 || id == 3);

  auto r = (use_l_h) ? x[8] + x[9] : x[8];
  auto armor_x = x[0] - r * std::cos(angle);
  auto armor_y = x[2] - r * std::sin(angle);
  auto armor_z = (use_l_h) ? x[4] + x[10] : x[4];
  if (is_outpost_ && outpost_height_.initialized(id))
    armor_z = outpost_height_.prior_height(id);

  return {armor_x, armor_y, armor_z};
}

Eigen::MatrixXd Target::h_jacobian(const Eigen::VectorXd & x, int id) const
{
  auto angle = tools::limit_rad(x[6] + id * 2 * CV_PI / armor_num_);
  auto use_l_h = (armor_num_ == 4) && (id == 1 || id == 3);

  auto r = (use_l_h) ? x[8] + x[9] : x[8];
  auto dx_da = r * std::sin(angle);
  auto dy_da = -r * std::cos(angle);

  auto dx_dr = -std::cos(angle);
  auto dy_dr = -std::sin(angle);
  auto dx_dl = (use_l_h) ? -std::cos(angle) : 0.0;
  auto dy_dl = (use_l_h) ? -std::sin(angle) : 0.0;

  auto dz_dh = (use_l_h) ? 1.0 : 0.0;

  // clang-format off
  Eigen::MatrixXd H_armor_xyza{
    {1, 0, 0, 0, 0, 0, dx_da, 0, dx_dr, dx_dl,     0},
    {0, 0, 1, 0, 0, 0, dy_da, 0, dy_dr, dy_dl,     0},
    {0, 0, 0, 0, 1, 0,     0, 0,     0,     0, dz_dh},
    {0, 0, 0, 0, 0, 0,     1, 0,     0,     0,     0}
  };
  // clang-format on

  Eigen::VectorXd armor_xyz = h_armor_xyz(x, id);
  Eigen::MatrixXd H_armor_ypd = tools::xyz2ypd_jacobian(armor_xyz);
  // clang-format off
  Eigen::MatrixXd H_armor_ypda{
    {H_armor_ypd(0, 0), H_armor_ypd(0, 1), H_armor_ypd(0, 2), 0},
    {H_armor_ypd(1, 0), H_armor_ypd(1, 1), H_armor_ypd(1, 2), 0},
    {H_armor_ypd(2, 0), H_armor_ypd(2, 1), H_armor_ypd(2, 2), 0},
    {                0,                 0,                 0, 1}
  };
  // clang-format on

  return H_armor_ypda * H_armor_xyza;
}

bool Target::checkinit() { return isinit; }

}  // namespace auto_aim
