# qianli_vision_sp

重庆大学千里战队 RoboMaster 视觉工程，基于 [TongjiSuperPower/sp_vision_25](https://github.com/TongjiSuperPower/sp_vision_25) 改造，集成 [千里 27 赛季推理后端](https://github.com/Kepler123-yby/qianli_infer_backend_27#readme)。工程包含装甲板检测与跟踪、能量机关识别、相机与云台通信、标定和离线回放。

**主部署平台为 Jetson Orin NX 8GB，推理使用 TensorRT。** 首次部署建议先用普通 OpenCV 跑通仓库自带的录像，再按需启用 OpenCV CUDA 预处理。两种方式都在 GPU 上执行 TensorRT 推理。

## 1. 准备 Jetson 环境

以 [NVIDIA JetPack 6.2](https://developer.nvidia.com/embedded/jetpack-sdk-62) 为配置示例，配套 Ubuntu 22.04、CUDA 12.6 和 TensorRT 10.3。这里的版本用于说明安装路径，尚未在目标板上验证。已安装 JetPack 的设备优先使用板载配套开发包。

| 组件 | 项目要求 |
| --- | --- |
| 平台 | Jetson 使用 Linux `aarch64`。工程也提供 `x86_64` 相机库 |
| 构建工具 | CMake ≥ 3.28，支持 C++20 的编译器。根工程默认 C++17，[backend](backend/CMakeLists.txt) 公开要求 C++20 |
| TensorRT | CUDA Toolkit、`NvInfer.h`、`libnvinfer` 和 `libnvonnxparser` |
| OpenCV | 需要图像处理及视频解码。CUDA 预处理另需 `cudawarping`、`cudaarithm` 和 CUDA 编译器 |
| 其他必需库 | fmt、Eigen3、spdlog、yaml-cpp、nlohmann_json、libusb、Ceres。根工程始终配置 `auto_buff`，仅编译自瞄也需要 Ceres |
| 可选组件 | OpenVINO、ROS 2。下文的 TensorRT 回放和步兵程序均无需安装这两项 |

### 检查板载开发包

```bash
uname -m
head -n 1 /etc/nv_tegra_release
dpkg-query -W nvidia-l4t-core libnvinfer-dev libnvonnxparsers-dev
/usr/local/cuda/bin/nvcc --version
```

若只安装了基础系统，在确认 Jetson Linux 版本和 NVIDIA 软件源匹配后，按 [JetPack 安装说明](https://developer.nvidia.com/embedded/jetpack-sdk-62) 补齐开发组件。使用配套软件源的 Jetson Linux 36.4 可执行 `sudo apt install nvidia-jetpack`。

### 安装通用依赖

```bash
sudo apt update
sudo apt install -y git build-essential cmake python3-venv \
  libopencv-dev libfmt-dev libeigen3-dev libspdlog-dev libyaml-cpp-dev \
  nlohmann-json3-dev libusb-1.0-0-dev libceres-dev
cmake --version
g++ --version
```

如果 CMake 低于 3.28，可在独立环境中安装。新终端需要重新执行 `source`。

```bash
python3 -m venv ~/.venvs/qianli-build
source ~/.venvs/qianli-build/bin/activate
python -m pip install 'cmake>=3.28,<4'
cmake --version
```

## 2. 编译并离线回放

已有源码可直接进入项目根目录。`backend/`、模型和示例录像均随仓库提供。**后续命令均在项目根目录执行**，程序从当前工作目录解析模型、回放和日志路径。

```bash
git clone https://github.com/Kepler123-yby/qianli_vision_sp.git
cd qianli_vision_sp
```

### 编译 TensorRT 版本

8GB 设备建议从 `-j2` 开始，内存紧张时用 `-j1`。先只构建两个回放程序。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DQIANLI_ENABLE_TENSORRT=ON \
  -DQIANLI_ENABLE_OPENVINO=OFF \
  -DQIANLI_ENABLE_OPENCV_CUDA=OFF
grep '^QIANLI_WITH_' build/CMakeCache.txt
cmake --build build --target auto_aim_test auto_aim_test_async -j2
```

确认输出含 `QIANLI_WITH_TENSORRT:INTERNAL=ON`。`QIANLI_ENABLE_*` 控制是否探测依赖，`QIANLI_WITH_*` 表示实际编入的功能。两个推理后端都未找到时，CMake 会终止配置。

### 回放前 30 帧

无需连接相机、云台或显示器。[demo.yaml](configs/demo.yaml) 默认请求 CUDA 预处理。上面的构建会自动回退到 CPU，以下命令生成一份显式使用 CPU 的配置，保留原文件。

```bash
sed 's/implementation: cuda/implementation: cpu/' configs/demo.yaml > build/demo-cpu.yaml
./build/auto_aim_test --config-path=build/demo-cpu.yaml --no-display=true --end-index=29 assets/demo/demo
./build/auto_aim_test_async --config-path=build/demo-cpu.yaml --no-display=true --end-index=29 assets/demo/demo
```

- 位置参数是文件前缀，程序会打开 `assets/demo/demo.avi` 和 `assets/demo/demo.txt`。文本每帧依次记录时间戳和四元数 `w x y z`。
- 首次运行会从 ONNX 构建 engine，等待构建完成后再启动第二个程序。确认日志中出现 engine 保存或读取成功、逐帧的 `capture`、`yolo`、`tracker`、`aimer` 耗时，并检查有无“推理后端未就绪”。日志保存在 `logs/`。
- 有桌面环境时可去掉 `--no-display=true`。用 `--start-index` 和 `--end-index` 指定帧区间，去掉 `--end-index=29` 可回放完整录像。

## 3. 启用 OpenCV CUDA 预处理

需要加速预处理时，参考后端的 [OpenCV CUDA 部署文档](https://github.com/Kepler123-yby/qianli_infer_backend_27/blob/main/docs/opencv-cuda.md) 准备带 CUDA 模块的 OpenCV。Jetson 上沿用 JetPack 的驱动和 Toolkit。将下方路径换成包含 `OpenCVConfig.cmake` 的目录。根工程会先查找 OpenCV，因此两个路径应指向同一份安装。

```bash
opencv_dir=/usr/local/lib/cmake/opencv4
cmake -S . -B build/cuda -DCMAKE_BUILD_TYPE=Release \
  -DOpenCV_DIR="$opencv_dir" -DQIANLI_OPENCV_CUDA_DIR="$opencv_dir" \
  -DQIANLI_ENABLE_TENSORRT=ON -DQIANLI_ENABLE_OPENVINO=OFF \
  -DQIANLI_ENABLE_OPENCV_CUDA=ON
grep '^QIANLI_WITH_' build/cuda/CMakeCache.txt
cmake --build build/cuda --target auto_aim_test auto_aim_test_async -j2
./build/cuda/auto_aim_test_async --no-display=true --end-index=29 assets/demo/demo
```

确认 `QIANLI_WITH_OPENCV_CUDA` 和 `QIANLI_WITH_TENSORRT` 都为 `ON`。运行时还需对应 YAML 的 `processing.preprocess.implementation` 为 `cuda`。后处理固定在 CPU 上执行。

## 4. 选择配置和模型

| 配置文件 | 用途 | 默认预处理 | 模型节点 |
| --- | --- | --- | --- |
| [demo.yaml](configs/demo.yaml) | 自瞄离线回放 | CUDA | `pipeline` |
| [standard3.yaml](configs/standard3.yaml) / [standard4.yaml](configs/standard4.yaml) | 步兵实机，`standard` 默认读取前者 | CPU | `pipeline`、`rune_pipeline` |
| [ascento.yaml](configs/ascento.yaml) | 轮腿配置 | CPU | `pipeline`、`rune_pipeline` |
| [sentry.yaml](configs/sentry.yaml) | 哨兵配置 | CPU | `pipeline` |
| [camera.yaml](configs/camera.yaml) / [calibration.yaml](configs/calibration.yaml) | 相机测试、标定 | — | — |

### 模型与解码器

以现有完整 YAML 为模板，在对应节点内一起修改 `inference.model_path` 和 `processing.postprocess.decoder`。

| 任务 | 节点 | TensorRT 模型 | 解码器 |
| --- | --- | --- | --- |
| 装甲板四点 v8 | `pipeline` | `assets/armor_v8n_fp16.onnx` | `yolo_v8` |
| 装甲板四点 v5 | `pipeline` | `assets/armor_v5n_fp16.onnx` | `yolo_v5` |
| 能量机关关键点 | `rune_pipeline` | `assets/rune_v8n_fp16.onnx` | `rune_v8` |

[能量机关检测器](tasks/auto_buff/yolo11_buff.cpp) 在缺少 `rune_pipeline` 时会读取 `pipeline`。运行能量机关程序时请显式选择含符文模型的配置，避免误用装甲板解码器。

- `inference.type: tensorrt` 选择 TensorRT，`inference.tensorrt.device_id: 0` 选择 GPU 0。
- `inference.worker` 控制工作线程数，每个线程持有独立执行上下文和 CUDA 流。`inference.capacity` 限制等待队列长度。两者均须为正，8GB 设备内存不足时可先降低 `worker`。
- 同步程序调用 `detect()`，异步程序调用 `submit()` 和 `collect()`。当前 [Detector](backend/detector.cpp) 在调用时显式指定执行方式，单改 `inference.mode` 无法把 `standard` 切换成 `standard_async`。
- `processing.postprocess.confidence_threshold` 是解码阈值，[装甲板模块](tasks/auto_aim/yolo.cpp) 还会按顶层 `min_confidence` 再筛选。

### TensorRT 缓存

推荐将 `model_path` 指向 ONNX。程序在模型目录生成同名 `.engine`，需要写权限。构建允许内部 FP16 计算和 FP32 回退。自定义模型需满足静态单输入、单输出，输入为 `[1, 3, H, W]`，输入输出均为 FP32 线性布局，并匹配解码器的类别和关键点顺序。

缓存只比较文件修改时间。迁移 GPU、更换 TensorRT 版本或反序列化失败时，先备份并移走旧 engine，保留 ONNX，在目标板重新运行回放。不要直接复用开发机生成的 engine。直接配置 `.engine` 时会跳过时间检查，读取或反序列化失败后会尝试以同名 ONNX 重建。详见 [本仓库 TensorRT 实现](backend/inference/tensorrt/tensorrt_backend.cpp)。

## 5. 接入实机

先检查相机，再连接控制系统。仓库在 `io/hikrobot/` 和 `io/mindvision/` 提供两套 SDK 的头文件及动态库，CMake 会按架构选择 `arm64` 或 `amd64`。按实际设备配置厂商运行环境和 USB 访问权限。

```bash
cmake --build build --target camera_test standard standard_async -j2
./build/camera_test --config-path=configs/standard3.yaml
```

相机测试默认打印帧率，有桌面时可附加 `--display`。实机配置需逐项核对。

| 项目 | YAML 字段 |
| --- | --- |
| 相机 | `camera_name` 设为 `hikrobot` 或 `mindvision`，检查 `vid_pid`、`exposure_ms`，海康另查 `gain`、`width`、`height`、`fps` |
| 标定 | 使用本机的 `camera_matrix`、`distort_coeffs`、`R_camera2gimbal`、`t_camera2gimbal` 和 `R_gimbal2imubody` |
| 串口 | 顶层 `mode: gimbal`，核对 `com_port` 和 `baudrate`。示例中的 `/dev/gimbal` 需在系统中存在 |
| CAN | 顶层 `mode: cboard`，核对 `can_interface`、`quaternion_canid`、`bullet_speed_canid` 和 `send_canid`。MPC 速度及加速度指令要求串口模式 |

**实机程序会发送控制指令，示例配置启用了 `auto_fire`。** 首次联调请断开发射机构，关闭自动发射并核对控制权限。确认设备和标定后，按需选择一个入口运行，配置路径为位置参数。

```bash
./build/standard configs/standard3.yaml
# 异步入口
./build/standard_async configs/standard3.yaml
```

### 其他构建目标

| 用途 | CMake 目标 |
| --- | --- |
| 标定与采集 | `capture`、`calibrate_camera`、`calibrate_handeye`、`calibrate_robotworld_handeye` |
| 步兵调试 | `standard_debug`、`standard_debug_async`、`mt_standard`、`standard_mpc` |
| 能量机关 | `auto_buff_test`、`auto_buff_debug`、`auto_buff_debug_mpc` |
| 哨兵与 ROS 2 | `sentry`、`sentry_bp`、`sentry_debug`、`sentry_multithread`、`publish_test`、`subscribe_test`、`topic_loop_test` |

哨兵和 ROS 2 测试目标需要在配置 CMake 前加载 ROS 2 及包含 `sp_msgs` 的工作空间。检测到 `ament_cmake`、`rclcpp`、`std_msgs`、`rosidl_typesupport_cpp` 和 `sp_msgs` 后才会生成这些目标。完整列表见 [CMakeLists.txt](CMakeLists.txt)。

## 6. 上电后用 screen 自动启动自瞄

**前提是 Jetson 已为运行自瞄的用户开启桌面自动登录。** 登录桌面后，系统读取 `~/.config/autostart/` 下的启动项，执行 [autostart.sh](autostart.sh)。脚本在名为 `qianli` 的后台 screen 会话中运行 `./build/mt_standard configs/standard3.yaml`。停留在登录界面或仅通过 SSH 登录时不会触发。

### 创建桌面自启动项

先按第 5 节检查实机，确认允许上电后发送控制指令并核对 `auto_fire`。用自动登录的普通用户在项目根目录执行以下命令。脚本中的 `program` 和 `config` 可按实际车型修改。

```bash
sudo apt install -y screen
cmake --build build --target mt_standard -j2
chmod +x autostart.sh
mkdir -p ~/.config/autostart
cat > ~/.config/autostart/qianli_vision.desktop <<EOF
[Desktop Entry]
Type=Application
Name=Qianli Vision
Exec="$PWD/autostart.sh"
Terminal=false
X-GNOME-Autostart-enabled=true
EOF
chmod +x ~/.config/autostart/qianli_vision.desktop
```

`$PWD` 会在创建文件时展开为项目绝对路径。移动项目后请更新 `Exec`。若已配置其他自启方式，请先停用旧启动项。

### 检查与管理

上电并自动登录桌面后，用同一用户执行 `screen -ls`，应看到 `数字.qianli`。如果没有会话，检查项目 `logs/` 下最新的 `.screenlog`，或在终端手动运行脚本查看报错。

| 操作 | 命令或快捷键 |
| --- | --- |
| 不重启，立即启动自瞄 | 在项目根目录执行 `./autostart.sh` |
| 查看实时输出 | `screen -r qianli` |
| 离开会话，保持自瞄运行 | 先按 `Ctrl+A`，松开后按 `D` |
| 停止本次自瞄 | 进入会话后按 `Ctrl+C` |
| 取消下次开机自启 | 将上述文件中的 `X-GNOME-Autostart-enabled` 改为 `false` |

## 7. 常见问题

| 现象 | 排查方法 |
| --- | --- |
| 找不到 TensorRT | 检查 Toolkit 和 TensorRT 开发包。非标准安装可给 CMake 传入 `-DCUDAToolkit_ROOT=/usr/local/cuda` 和 `-DTENSORRT_ROOT=<含 include 和 lib 的目录>` |
| 配置了 CUDA 却回退到 CPU | 检查 `QIANLI_WITH_OPENCV_CUDA`、OpenCV 模块和实际执行文件路径。第 3 节的程序位于 `build/cuda/` |
| 回放打不开文件 | 确认工作目录是项目根目录，输入前缀不带扩展名，并检查 OpenCV 视频解码支持 |
| 相机动态库加载失败 | 用 `ldd build/camera_test` 检查缺失依赖和库架构，再检查厂商 SDK 及设备权限 |
| 需要 OpenVINO | 单独配置构建目录，启用 `-DQIANLI_ENABLE_OPENVINO=ON`，必要时指定 `-DOPENVINO_DIR=<runtime/cmake 目录>`。配置中使用 `inference.type: openvino`、`inference.openvino.device: CPU`、CPU 预处理及同名 `.xml` 和 `.bin`，模型路径指向 XML |

## 致谢与许可

感谢同济大学 SuperPower 战队开源 [sp_vision_25](https://github.com/TongjiSuperPower/sp_vision_25)。推理接口与模型约定可查阅 [qianli_infer_backend_27](https://github.com/Kepler123-yby/qianli_infer_backend_27)。本项目沿用 [MIT 许可证](LICENSE)。
