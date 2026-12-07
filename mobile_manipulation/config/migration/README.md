# 配置一台新车

复制整个配置目录，为该车保留一份独立的 `robot.yaml`。文件引用从配置文件所在目录解析。依次填写底盘接口及限速（`chassis.yaml`）、设备网络（`lidar.yaml`）、雷达与 IMU 关系（`lidar_imu.yaml`）、相机内参（`calibration/camera.yaml`）及安装外参（`extrinsics.yaml`）。未测量的参数保留为空。相机内参应与实际采集分辨率对应。

`base_from_camera_xyzrpy` 将相机 optical 坐标转换为车体坐标，平移用米，欧拉角用弧度。`survey.yaml` 配置场地边界、初始位姿、环间距与地形条件。`field_markers.yaml` 保存现场标记位姿，`workpiece_markers.yaml` 保存工件标记位姿，`spacing_checks` 记录码中心间的三维距离。`integration.yaml` 配置作业和机构时序。

从应用目录执行 `python scripts/prepare_robot.py --config config/migration/robot.yaml --component navigation`。可选组件还包括 `survey`、`calibration`、`integration`。配置完整后加 `--export-dir /新的目录` 生成部署参数和 `environment.sh`，移动部署目录后重新导出。
