# Field Robotics Stack · 移动机器人的感知、导航与作业

让移动机器人从“到达一个地图坐标”继续走到“对准工件并完成一次作业”。本项目把这段过程分成三个可单独使用的部分：在场地内定位与选路、用视觉标记估计近距离停车位姿、按设备反馈执行取放。轮式底盘搬运和两层桁架放置是随库提供的参考任务。

## 从哪个仓库开始

| 你要完成的工作 | 仓库与入口 | 主要输入 → 输出 |
|---|---|---|
| 建图、定位、规划，或巡检未知场地 | [Field Robot Navigation](https://github.com/XuYang-06/field-robot-navigation-public) · `navigation/` | 点云、IMU、场地边界或既有 PCD → 里程计、路径、速度请求、覆盖记录 |
| 给相机一个已知标记的目标，估计车辆应停在哪里 | [Fiducial Docking](https://github.com/XuYang-06/fiducial-docking) · `vision_alignment/` | 图像、CameraInfo、标记安装位姿及尺寸 → 检测结果、停车位姿和状态 |
| 调度底盘、视觉与执行机构完成作业 | **本仓库** · [移动作业应用](mobile_manipulation) | 取放区、工件 ID、机构反馈 → 导航与精调切换、夹持、提升和卸载 |

三个仓库分别维护。整机版本用 Git 子模块记录两个组件的精确提交。独立视觉包适合单独评估识别与停车几何；搬运示例内部已有自己的固定 ID 检测、精调控制和状态机。两种视觉入口的用途见下文。

## 第一次使用

从 GitHub 递归克隆公开源码。以下命令均从克隆出的主仓库根目录执行。

```bash
git clone --recurse-submodules https://github.com/XuYang-06/field-robotics-stack-public.git
cd field-robotics-stack-public
git submodule status
```

已有普通克隆时，运行 `git submodule update --init --recursive` 即可取回被当前提交固定的组件。只做导航或单独使用视觉时可直接克隆上表对应仓库。

**先在电脑上跑一轮完整的作业顺序。** 推荐使用 Python 3.11 或 3.12 的虚拟环境，以下演示无需 ROS、串口、机械臂或相机。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r mobile_manipulation/requirements.txt
python mobile_manipulation/run_integration.py --simulate --trips 2
```

输出 JSON 中 `completed_trips` 应为 `2`。`events` 给出导航、找码、停稳和机构动作的先后次序，`synthetic_mapping_and_vision` 表明本次建图和视觉观测由模拟器提供。要专门检查视觉包的几何与标定处理，可在同一终端运行 `bash vision_alignment/scripts/test_offline.sh`。

## 一次作业怎样完成

1. **建立空间参考。** 既有地图导航在 PCD 中匹配当前车体位置，实时里程计负责连续跟踪。自主测绘可以从场地边界与初始位姿生成回字形勘察路线，记录已观测地面、凸起、下陷及覆盖率。集成搬运流程当前使用遥控建图、记录取放区和保存地图的交接方式；自主测绘有独立入口。[导航源码与运行说明](https://github.com/XuYang-06/field-robot-navigation-public)
2. **从全局路线切入局部作业。** 底盘先驶到取件区接近点。集成视觉按固定 ArUco ID 查询工件和标记安装位姿，计算相对工件的停车误差，驱动车辆精调并确认停稳。若单独使用视觉仓库，则由其发布 `target_pose` 供上层控制器消费。[固定标记映射](mobile_manipulation/config/fixed_marker_map.json)
3. **执行机构动作。** 作业状态机根据反馈协调夹爪、提升机构和机械臂，完成取件、带载转运和放置。参考任务中首次卸件以导航停稳为准，第二次以已放置的第一件为视觉参考进行对准和分段下降。[作业状态机](mobile_manipulation/integration_core/workflow.py) · [机构协调器](mobile_manipulation/gripper_cell/coordinator.py)

另有**基于场地标记和里程计的区域导航**，适用于能人工确认通道畅通的场地。遥控采集区域停车位后，用出发区标记恢复地图参考，再通过里程计行驶。该模式没有点云障碍检测，中途新出现的物体不会参与规划。[区域导航手册](mobile_manipulation/README.md)

## 移植到另一台车

复制 [config/migration](mobile_manipulation/config/migration) 为该车的配置目录，先确定要使用的组件，再填写对应实测值。

| 需要核对的量 | 配置文件或代码 |
|---|---|
| 底盘协议、串口/CAN、ROS 域、雷达网卡 | [robot.yaml](mobile_manipulation/config/migration/robot.yaml)。配置检查器识别 `stm32_a6` 和 `bunker_can`。其他协议需要实现适配器 |
| 车身外廓、雷达安装点、相机内参和外参、标定板尺寸 | [迁移配置目录](mobile_manipulation/config/migration) 中的 `chassis.yaml`、`lidar_imu.yaml`、`calibration/`、`extrinsics.yaml` |
| 场地范围、起点、回字间距及地形阈值 | [survey.yaml](mobile_manipulation/config/migration/survey.yaml) |
| 场地码与工件码的 ID、边长、安装位姿及中心间距 | [场地码](mobile_manipulation/config/migration/field_markers.yaml) 与 [工件码](mobile_manipulation/config/migration/workpiece_markers.yaml) |
| 取放顺序、载荷外廓、夹爪/提升机构、机械臂与工具参数 | [任务配置](mobile_manipulation/config/migration/integration.yaml)、[机构接口](mobile_manipulation/gripper_cell/interfaces.py) |

`base_from_camera_xyzrpy` 把相机 optical 坐标转换到底盘坐标。底盘轴为前、左、上，相机 optical 轴为右、下、前；默认长度和角度单位为米、弧度，协议中标有 `_mm`、`_cm` 的字段按其后缀填写。场地的标称尺寸、示例车的限速和相机内参均需与当前实物核对。[标定指南](mobile_manipulation/config/migration/README.md)

从仓库根目录检查配置；`--component` 可选 `navigation`、`survey`、`calibration` 或 `integration`。未填模板会列出缺项并返回退出码 2。填好后用 `--export-dir` 指定一个新目录，即可生成模块配置和 `environment.sh`。

```bash
python mobile_manipulation/scripts/prepare_robot.py \
  --config mobile_manipulation/config/migration/robot.yaml --component navigation
```

## ROS 与硬件入口

导航整机构建脚本面向 Ubuntu 20.04 / ROS 2 Foxy 的 Jetson 环境。独立视觉包另有 Humble / ARM64 的构建和合成图像验证记录。进入相应目录按各自依赖构建，整机与视觉工作区含同名消息包，不宜在总目录直接运行裸 `colcon build`。

| 入口 | 用途 |
|---|---|
| `bash mobile_manipulation/scripts/build_integration.sh` | 按顺序构建整机依赖的导航基础工作区、Hybrid、二维 A* 和巡检覆盖层 |
| `python mobile_manipulation/run_integration.py --check` | 离线检查完整任务配置、工位和机构参数，会报告尚缺的实测项 |
| `bash mobile_manipulation/scripts/start_integration.sh --ros-preview` | 接入 ROS 传感器和导航，机构使用模拟实现 |
| `bash mobile_manipulation/scripts/start_integration.sh --run` | 按配置连接底盘与机构，执行真实搬运；需现场标定与协议匹配 |
| `python mobile_manipulation/run_marker_navigation.py check` | 检查场地标记区域导航配置 |

详细设备步骤、服务调用、RM 串口帧、Z1 反馈和故障后的持载行为见[搬运手册](mobile_manipulation/README.md)与[通信协议](mobile_manipulation/integration_core/usb.py)。

## 验证与复现

```bash
(cd mobile_manipulation && python -m unittest discover -s tests)
bash vision_alignment/scripts/test_offline.sh
(cd navigation && PYTHONPATH=src/navigation/wheeled_nav python -m unittest discover \
  -s src/navigation/wheeled_survey/test -p test_survey_core.py)
```

子模块提交可由 `git submodule status` 核对。几何测试、合成图像和两层流程模拟分别覆盖不同环节。完整真机精度仍取决于该车的相机外参、里程计、执行机构反馈及现场联合验收。[独立视觉验证记录](https://github.com/XuYang-06/fiducial-docking/blob/main/VALIDATION.md)
