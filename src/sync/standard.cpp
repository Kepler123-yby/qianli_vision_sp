#include <fmt/core.h>

#include <chrono>
#include <nlohmann/json.hpp>
#include <opencv2/opencv.hpp>

#include "io/camera.hpp"
#include "io/communication.hpp"
#include "src/async/armor_frame_reader.hpp"
#include "tasks/auto_aim/aimer.hpp"
#include "tasks/auto_aim/multithread/commandgener.hpp"
#include "tasks/auto_aim/shooter.hpp"
#include "tasks/auto_aim/solver.hpp"
#include "tasks/auto_aim/tracker.hpp"
#include "tasks/auto_aim/yolo.hpp"
#include "tools/exiter.hpp"
#include "tools/img_tools.hpp"
#include "tools/logger.hpp"
#include "tools/math_tools.hpp"
#include "tools/plotter.hpp"
#include "tools/recorder.hpp"

using namespace std::chrono;

const std::string keys =
  "{help h usage ? |      | 输出命令行参数说明}"
  "{@config-path   | configs/standard3.yaml | 位置参数，yaml配置文件路径 }";

int main(int argc, char * argv[])
{
  cv::CommandLineParser cli(argc, argv, keys);
  auto config_path = cli.get<std::string>(0);
  if (cli.has("help") || config_path.empty()) {
    cli.printMessage();
    return 0;
  }

  tools::Exiter exiter;
  tools::Plotter plotter;
  tools::Recorder recorder;

  io::Communication communication(config_path);
  io::Camera camera(config_path);

  auto_aim::YOLO detector(config_path, false);
  ArmorFrameReader frames(camera, detector);
  auto_aim::Solver solver(config_path);
  auto_aim::Tracker tracker(config_path, solver);
  auto_aim::Aimer aimer(config_path);
  auto_aim::Shooter shooter(config_path);

  cv::Mat img;
  Eigen::Quaterniond q;
  std::chrono::steady_clock::time_point t;

  auto mode = io::Mode::idle;
  auto last_mode = io::Mode::idle;

  while (!exiter.exit()) {
    frames.read(img, t);
    q = communication.imu_at(t - 1ms);
    mode = communication.mode();

    if (last_mode != mode) {
      tools::logger()->info("Switch to {}", io::MODES[mode]);
      last_mode = mode;
    }

    // recorder.record(img, q, t);

    solver.set_R_gimbal2world(q);

    Eigen::Vector3d ypr = tools::eulers(solver.R_gimbal2world(), 2, 1, 0);

    auto armors = frames.detect(img);

    auto targets = tracker.track(armors, t);

    auto command = aimer.aim(targets, t, communication.bullet_speed());

    // Preserve ordinary-target commands and enable the dedicated outpost fire gate.
    if (
      !targets.empty() && targets.front().name == auto_aim::ArmorName::outpost &&
      (mode == io::Mode::auto_aim || mode == io::Mode::outpost)) {
      command.shoot = shooter.shoot(command, aimer, targets, ypr);
    } else {
      // A reacquired outpost must establish command stability again.
      shooter.shoot({false, false, 0, 0}, aimer, {}, ypr);
    }

    communication.send(command);
  }

  return 0;
}
