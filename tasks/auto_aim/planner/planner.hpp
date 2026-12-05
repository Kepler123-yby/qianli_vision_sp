#ifndef AUTO_AIM__PLANNER_HPP
#define AUTO_AIM__PLANNER_HPP

#include <Eigen/Dense>
#include <list>
#include <optional>

#include "tasks/auto_aim/target.hpp"
#include "tinympc/tiny_api.hpp"

namespace auto_aim
{
constexpr double DT = 0.01;
constexpr int HALF_HORIZON = 50;
constexpr int HORIZON = HALF_HORIZON * 2;

using Trajectory = Eigen::Matrix<double, 4, HORIZON>;  // yaw, yaw_vel, pitch, pitch_vel

struct Plan
{
  bool control;
  bool fire;
  float target_yaw;
  float target_pitch;
  float yaw;
  float yaw_vel;
  float yaw_acc;
  float pitch;
  float pitch_vel;
  float pitch_acc;
};

class Planner
{
public:
  Eigen::Vector4d debug_xyza;
  Planner(const std::string & config_path);

  Plan plan(Target target, double bullet_speed);
  Plan plan(std::optional<Target> target, double bullet_speed);
  // Explicit decision clock for deterministic replay. Target overload receives
  // the launch state; optional overload also compensates processing/send delay.
  Plan plan(Target target, double bullet_speed, std::chrono::steady_clock::time_point decision_time);
  Plan plan(std::optional<Target> target, double bullet_speed,
            std::chrono::steady_clock::time_point decision_time);
  // Apply real gimbal feedback at outpost command send sites. The internal MPC
  // tracking residual alone does not prove that the physical gimbal is aligned.
  bool outpost_fire_aligned(const Plan & plan, double measured_yaw, double measured_pitch) const;

private:
  double yaw_offset_;
  double pitch_offset_;
  double fire_thresh_;
  bool outpost_auto_fire_ = false;
  double low_speed_delay_time_, high_speed_delay_time_, decision_speed_;

  TinySolver * yaw_solver_;
  TinySolver * pitch_solver_;

  void setup_yaw_solver(const std::string & config_path);
  void setup_pitch_solver(const std::string & config_path);

  Eigen::Matrix<double, 2, 1> aim(const Target & target, double bullet_speed, int outpost_id = -1);
  Trajectory get_trajectory(Target & target, double yaw0, double bullet_speed, int outpost_id = -1);
};

}  // namespace auto_aim

#endif  // AUTO_AIM__PLANNER_HPP