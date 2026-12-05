#include "outpost_height.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace auto_aim
{
OutpostHeight::OutpostHeight(const OutpostHeightConfig & config) : config_(config) {}

void OutpostHeight::observe(int id, double z, Time t, double confidence)
{
  if (id < 0 || id >= 3 || !std::isfinite(z)) return;
  advance(t);
  auto & p = plates_[id];
  if (p.should_ignore(t)) return;
  p.observe(z, confidence, t);
}

void OutpostHeight::advance(Time t)
{
  bool committed = false;
  for (auto & p : plates_)
    if (p.ready_to_commit(t)) {
      p.commit(config_);
      committed = true;
    }
  if (committed) constrain_heights(t);
}

bool OutpostHeight::known(int id) const
{
  return initialized(id) && plates_[id].known() &&
         std::abs(plates_[id].estimate_height() - prior_height(id)) <= config_.gate;
}

bool OutpostHeight::initialized(int id) const
{
  return id >= 0 && id < 3 && levels_[id] != UNMAPPED;
}

double OutpostHeight::prior_height(int id) const
{
  if (!initialized(id)) return std::numeric_limits<double>::quiet_NaN();
  return base_height_ + levels_[id] * config_.height_step;
}

double OutpostHeight::variance(int id) const
{
  if (!initialized(id)) return std::numeric_limits<double>::infinity();
  return base_variance_;
}

double OutpostHeight::sigma(int id, Time t) const
{
  if (!initialized(id)) return std::numeric_limits<double>::infinity();
  const double age = std::max(0.0, std::chrono::duration<double>(t - base_t_).count());
  return std::max(
    plates_[id].sigma(t, config_.process_variance_per_second),
    std::sqrt(base_variance_ + config_.process_variance_per_second * age));
}

void OutpostHeight::constrain_heights(Time t)
{
  if (!has_base_) {
    for (int id = 0; id < 3; ++id) {
      if (!plates_[id].known()) continue;
      levels_[id] = 0;  // 相对参考层，不假定第一块板就是最高板或最低板。
      base_height_ = plates_[id].estimate_height();
      base_variance_ =
        std::pow(plates_[id].sigma(t, config_.process_variance_per_second), 2);
      base_t_ = t;
      has_base_ = true;
      break;
    }
  }
  if (!has_base_) return;

  update_base(t);
  for (int id = 0; id < 3; ++id) {
    if (initialized(id) || !plates_[id].known()) continue;
    for (int level = -2; level <= 2; ++level) {
      if (
        std::abs(plates_[id].estimate_height() - (base_height_ + level * config_.height_step)) >
        config_.gate)
        continue;
      int min_level = level, max_level = level;
      bool occupied = false;
      for (int other : levels_) {
        if (other == UNMAPPED) continue;
        occupied |= other == level;
        min_level = std::min(min_level, other);
        max_level = std::max(max_level, other);
      }
      if (occupied || max_level - min_level > 2) continue;
      levels_[id] = level;
      break;
    }
  }
  update_base(t);
}

void OutpostHeight::update_base(Time t)
{
  std::array<double, 3> bases{}, variances{};
  int eligible = 0;
  for (int id = 0; id < 3; ++id) {
    if (!initialized(id) || !plates_[id].known()) continue;
    const double sigma = plates_[id].sigma(t, config_.process_variance_per_second);
    if (sigma > 0.020) continue;
    bases[id] = plates_[id].estimate_height() - levels_[id] * config_.height_step;
    variances[id] = sigma * sigma;
    eligible |= 1 << id;  //第id块装甲板可用
  }

  //更新base_height
  int best_count = 0;
  double best_base = base_height_, best_variance = base_variance_;
  double best_distance = std::numeric_limits<double>::infinity();
  for (int mask = 1; mask < 8; ++mask) {
    if ((mask & eligible) != mask) continue;
    int count = 0;
    double low = std::numeric_limits<double>::infinity(), high = -low;
    for (int id = 0; id < 3; ++id) {
      if (!(mask & (1 << id))) continue;
      ++count;
      low = std::min(low, bases[id]);
      high = std::max(high, bases[id]);
    }
    if (high - low > config_.consistency) continue;
    double mean = 0, uncertainty = 0;
    for (int id = 0; id < 3; ++id)
      if (mask & (1 << id)) mean += bases[id] / count;
    const double distance = std::abs(mean - base_height_);
    // 单块板的持续异常不得拖动整组；整体跳变需至少两块已映射板互相佐证。
    if (distance > config_.gate && count < 2) continue;
    if (count < best_count || (count == best_count && distance >= best_distance)) continue;
    for (int id = 0; id < 3; ++id) {
      if (!(mask & (1 << id))) continue;
      const double residual = bases[id] - mean;
      uncertainty = std::max(uncertainty, variances[id] + residual * residual);
    }
    best_count = count;
    best_distance = distance;
    best_base = mean;
    best_variance = uncertainty;
  }
  if (!best_count) return;
  base_height_ = best_base;
  base_variance_ = best_variance;
  base_t_ = t;
}

bool OutpostHeight::Plate::should_ignore(Time t) const
{
  if (has_committed_ && t <= committed_t_) return true;
  return frame_ && t < frame_t_;
}

void OutpostHeight::Plate::observe(double z, double confidence, Time t)
{
  if (!frame_) {
    frame_ = true;
    frame_t_ = t;
    frame_height_min_ = frame_height_max_ = observation_ = z;
    confidence_ = std::isfinite(confidence) ? confidence : 0.0;
  } else {
    frame_height_min_ = std::min(frame_height_min_, z);
    frame_height_max_ = std::max(frame_height_max_, z);
    if (std::isfinite(confidence) && confidence > confidence_) {
      observation_ = z;
      confidence_ = confidence;
    }
  }
}

bool OutpostHeight::Plate::ready_to_commit(Time t) const { return frame_ && frame_t_ < t; }

void OutpostHeight::Plate::commit(const OutpostHeightConfig & config)
{
  if (has_committed_ && frame_t_ - committed_t_ > config.max_observation_gap) count_ = 0;
  if (frame_height_max_ - frame_height_min_ <= config.consistency) accept(config);
  committed_t_ = frame_t_;
  has_committed_ = true;
  frame_ = false;
}

bool OutpostHeight::Plate::known() const { return known_ && !blocked_; }

bool OutpostHeight::Plate::has_estimate() const { return known_; }

double OutpostHeight::Plate::estimate_height() const { return height_estimate_; }

double OutpostHeight::Plate::sigma(Time t, double process_variance_per_second) const
{
  if (!has_estimate()) return std::numeric_limits<double>::infinity();
  const double age = std::max(0.0, std::chrono::duration<double>(t - accepted_t_).count());
  return std::sqrt(variance_ + process_variance_per_second * age);
}

double OutpostHeight::Plate::median(const Plate & p)
{
  auto observations = p.observations_;
  std::sort(observations.begin(), observations.begin() + p.count_);
  return observations[p.count_ / 2];
}

void OutpostHeight::Plate::accept(const OutpostHeightConfig & config)
{
  if (known_ && std::abs(observation_ - height_estimate_) <= config.gate) {
    const double age =
      std::max(0.0, std::chrono::duration<double>(frame_t_ - accepted_t_).count());
    const double prior = variance_ + config.process_variance_per_second * age;
    const double gain = prior / (prior + config.measurement_variance);
    height_estimate_ += gain * (observation_ - height_estimate_);
    variance_ = (1.0 - gain) * prior;
    accepted_t_ = frame_t_;
    count_ = 0;
    if (++good_count_ >= CONFLICT_FRAMES) blocked_ = false;
    return;
  }

  good_count_ = 0;
  if (count_ && std::abs(observation_ - median(*this)) > config.consistency) count_ = 0;
  if (count_ >= static_cast<int>(observations_.size())) count_ = 0;
  observations_[count_++] = observation_;
  if (known_ && count_ >= CONFLICT_FRAMES) blocked_ = true;
  const int required = known_ ? config.remap_frames : config.initial_frames;
  if (count_ < required) return;
  height_estimate_ = median(*this);
  variance_ = config.measurement_variance / count_;
  accepted_t_ = frame_t_;
  known_ = true;
  blocked_ = false;
  count_ = 0;
}
}  // namespace auto_aim
