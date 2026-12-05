#ifndef AUTO_AIM__TARGET_HPP
#define AUTO_AIM__TARGET_HPP

#include <Eigen/Dense>
#include <array>
#include <chrono>
#include <optional>
#include <queue>
#include <string>
#include <vector>

#include "armor.hpp"
#include "outpost_height.hpp"
#include "tools/extended_kalman_filter.hpp"

namespace auto_aim
{
struct OutpostConfig
{
  OutpostHeightConfig height;
  double spin_speed = 0.8 * 3.14159265358979323846;
  int direction_min_samples = 3;
  double direction_min_span = 0.04;
  double yaw_noise = 0.035;
  double max_height_offset = 0.65;
  std::chrono::milliseconds observation_max_age{300};
};

class Target
{
public:
  static constexpr int OUTPOST_ARMOR_NUM = 3;

  ArmorName name = ArmorName::not_armor;
  ArmorType armor_type = ArmorType::small;
  ArmorPriority priority = ArmorPriority::fifth;
  bool jumped = false;
  int last_id = 0;  // debug only

  Target() = default;
  Target(
    const Armor & armor, std::chrono::steady_clock::time_point t, double radius, int armor_num,
    Eigen::VectorXd P0_dig, const OutpostConfig & outpost_config = {});
  Target(double x, double vyaw, double radius, double h);

  void predict(std::chrono::steady_clock::time_point t);
  void predict(double dt);
  bool update(const Armor & armor);

  Eigen::VectorXd ekf_x() const;
  const tools::ExtendedKalmanFilter & ekf() const;
  std::vector<Eigen::Vector4d> armor_xyza_list() const;

  bool diverged() const;
  bool convergened();

  bool isinit = false;
  bool checkinit();

  std::chrono::steady_clock::time_point timestamp() const { return t_; }
  bool outpost_observation_fresh(std::chrono::steady_clock::time_point decision_time) const;
  bool armor_height_known(int id) const;
  bool outpost_armor_usable(int id, bool require_facing = true) const;
  int outpost_aim_id(bool require_facing = true) const;

private:
  int armor_num_ = 0;
  int switch_count_ = 0;
  int update_count_ = 0;

  bool is_switch_ = false;
  bool is_converged_ = false;
  bool is_outpost_ = false;

  std::chrono::steady_clock::time_point outpost_observed_t_{};
  bool has_outpost_observation_ = false;
  OutpostConfig outpost_config_;
  OutpostHeight outpost_height_;
  double outpost_initial_z_ = 0.0;
  std::array<std::chrono::steady_clock::time_point, OUTPOST_ARMOR_NUM> outpost_planar_t_{};
  std::array<bool, OUTPOST_ARMOR_NUM> outpost_has_planar_{};

  bool outpost_dir_decided_ = false;
  int outpost_dir_n_ = 0;
  int outpost_dir_id0_ = 0;
  double outpost_dir_yaw0_ = 0.0;
  std::chrono::steady_clock::time_point outpost_dir_t0_{};
  std::chrono::steady_clock::time_point outpost_dir_last_t_{};
  std::array<double, 3> outpost_dir_sse_{0.0, 0.0, 0.0};
  std::array<double, 3> outpost_dir_sum_{0.0, 0.0, 0.0};
  void try_decide_outpost_direction(int id, double yaw, std::chrono::steady_clock::time_point t);

  tools::ExtendedKalmanFilter ekf_;
  std::chrono::steady_clock::time_point t_{};

  void update_ypda(const Armor & armor, int id);
  void update_outpost_planar(const Armor & armor, int id);
  void sync_outpost_height();

  Eigen::Vector3d h_armor_xyz(const Eigen::VectorXd & x, int id) const;
  Eigen::MatrixXd h_jacobian(const Eigen::VectorXd & x, int id) const;
};

}  // namespace auto_aim

#endif  // AUTO_AIM__TARGET_HPP
