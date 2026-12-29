#include "camera.hpp"

#include <stdexcept>

#include "hikrobot/hikrobot.hpp"
#include "mindvision/mindvision.hpp"
#include "tools/yaml.hpp"

namespace io
{
Camera::Camera(const std::string & config_path)
{
  auto yaml = tools::load(config_path);
  auto camera_name = tools::read<std::string>(yaml, "camera_name", "hikrobot");
  auto exposure_ms = tools::read<double>(yaml, "exposure_ms", 2.0);
  image_rotate_180_ = tools::read<bool>(yaml, "image_rotate_180", false);

  if (camera_name == "mindvision") {
    auto gamma = tools::read<double>(yaml, "gamma", 0.5);
    auto vid_pid = tools::read<std::string>(yaml, "vid_pid", "f622:d13a");
    camera_ = std::make_unique<MindVision>(exposure_ms, gamma, vid_pid);
  }

  else if (camera_name == "hikrobot") {
    auto gain = tools::read<double>(yaml, "gain", 16.0);
    auto vid_pid = tools::read<std::string>(yaml, "vid_pid", "2bdf:0001");
    auto width = tools::read<int>(yaml, "width", 0);
    auto height = tools::read<int>(yaml, "height", 0);
    auto fps = tools::read<float>(yaml, "fps", 250.0f);
    camera_ = std::make_unique<HikRobot>(exposure_ms, gain, vid_pid, width, height, fps);
  }

  else {
    throw std::runtime_error("Unknow camera_name: " + camera_name + "!");
  }
}

void Camera::read(cv::Mat & img, std::chrono::steady_clock::time_point & timestamp)
{
  camera_->read(img, timestamp);
  if (image_rotate_180_ && !img.empty()) {
    cv::rotate(img, img, cv::ROTATE_180);
  }
}

}  // namespace io
