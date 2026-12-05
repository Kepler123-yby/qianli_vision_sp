#ifndef AUTO_AIM__OUTPOST_INTERCEPT_HPP
#define AUTO_AIM__OUTPOST_INTERCEPT_HPP

#include <cmath>
#include <limits>
#include <optional>

#include "target.hpp"
#include "tools/trajectory.hpp"

namespace auto_aim
{
struct OutpostIntercept
{
  Target target;
  int id;
  Eigen::Vector4d point;
  double flight;
  double pitch;
};

inline std::optional<OutpostIntercept> solve_outpost_intercept(
  const Target & launch, double bullet_speed)
{
  if (launch.name != ArmorName::outpost || !std::isfinite(bullet_speed) || bullet_speed <= 0)
    return std::nullopt;

  std::optional<OutpostIntercept> best;
  double best_distance = std::numeric_limits<double>::infinity();
  const auto seeds = launch.armor_xyza_list();
  for (int id = 0; id < static_cast<int>(seeds.size()); ++id) {
    if (!launch.armor_height_known(id) || !seeds[id].allFinite()) continue;
    tools::Trajectory initial(bullet_speed, seeds[id].head<2>().norm(), seeds[id][2]);
    if (initial.unsolvable || !std::isfinite(initial.fly_time) || initial.fly_time <= 0) continue;
    double flight = initial.fly_time;
    for (int iteration = 0; iteration < 12; ++iteration) {
      auto impact = launch;
      impact.predict(flight);
      const auto point = impact.armor_xyza_list()[id];
      if (!point.allFinite()) break;
      tools::Trajectory refined(bullet_speed, point.head<2>().norm(), point[2]);
      if (refined.unsolvable || !std::isfinite(refined.fly_time) ||
          !std::isfinite(refined.pitch) || refined.fly_time <= 0) break;
      if (std::abs(refined.fly_time - flight) < 1e-5) {
        const double distance = point.head<2>().squaredNorm();
        if (impact.outpost_armor_usable(id) && distance < best_distance) {
          best = OutpostIntercept{impact, id, point, refined.fly_time, refined.pitch};
          best_distance = distance;
        }
        break;
      }
      flight = refined.fly_time;
    }
  }
  return best;
}
}  // namespace auto_aim

#endif  // AUTO_AIM__OUTPOST_INTERCEPT_HPP
