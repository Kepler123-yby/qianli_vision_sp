#ifndef AUTO_AIM__OUTPOST_HEIGHT_HPP
#define AUTO_AIM__OUTPOST_HEIGHT_HPP

#include <array>
#include <chrono>

namespace auto_aim
{
struct OutpostHeightConfig
{
  double height_step = 0.102;  // 相邻层相差 102 mm，最高与最低相差 204 mm
  double measurement_variance = 0.020 * 0.020;  //高度测量的噪声方差（按 ~20 mm PnP 高度噪声留裕量）
  double process_variance_per_second = 0.001 * 0.001;  //随时间而变大的随机方差
  int initial_frames = 3;
  int remap_frames = 5;

  double gate = 0.045;  //判断是否为同一高度
  double consistency = 0.055;  //避免同一帧里检测出多个装甲板
  std::chrono::milliseconds max_observation_gap{400};
};

class OutpostHeight
{
public:
  using Time = std::chrono::steady_clock::time_point;
  static constexpr int CONFLICT_FRAMES = 3;

  OutpostHeight() = default;
  explicit OutpostHeight(const OutpostHeightConfig & config);

  void observe(int id, double z, Time t, double confidence);
  void advance(Time t);

  bool known(int id) const;
  bool initialized(int id) const;
  double prior_height(int id) const;
  double variance(int id) const;
  double sigma(int id, Time t) const;

private:
  class Plate
  {
  public:
    bool should_ignore(Time t) const;
    void observe(double z, double confidence, Time t);
    bool ready_to_commit(Time t) const;
    void commit(const OutpostHeightConfig & config);

    bool known() const;
    bool has_estimate() const;
    double estimate_height() const;
    double sigma(Time t, double process_variance_per_second) const;

  private:
    static double median(const Plate & p);
    void accept(const OutpostHeightConfig & config);

    bool known_ = false, blocked_ = false, frame_ = false, has_committed_ = false;
    double height_estimate_ = 0, variance_ = 0.020 * 0.020;
    double observation_ = 0, frame_height_min_ = 0, frame_height_max_ = 0, confidence_ = 0;
    Time frame_t_{}, committed_t_{}, accepted_t_{};
    std::array<double, 7> observations_{};
    int count_ = 0, good_count_ = 0;
  };
  OutpostHeightConfig config_;
  std::array<Plate, 3> plates_{};
  // 原有逐帧确认之后才建立层级；同一次跟踪中固定板号与层级的对应关系。
  static constexpr int UNMAPPED = 3;
  std::array<int, 3> levels_{UNMAPPED, UNMAPPED, UNMAPPED};
  bool has_base_ = false;
  double base_height_ = 0, base_variance_ = 0.020 * 0.020;
  Time base_t_{};
  void constrain_heights(Time t);
  void update_base(Time t);
};
}  // namespace auto_aim

#endif
