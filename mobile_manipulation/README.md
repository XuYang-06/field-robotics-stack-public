# 移动作业应用

`run_integration.py` 调度驶向接近点、视觉找码、底盘精调、停稳、夹取和卸载。`integration_core/workflow.py` 管理任务阶段，`integration_core/ros_runtime.py` 连接 ROS，`gripper_cell/coordinator.py` 处理机构反馈和超时。单独使用导航时可进入 `navigation/` 子模块。

```sh
python run_integration.py --simulate --trips 2
python run_integration.py --check
```

模拟返回 `completed_trips`、最终机构状态及阶段事件。`--check` 会报告当前模板缺少的设备参数。参考应用用 `config/fixed_marker_map.json` 映射工件 ID、物理边长及安装位姿。标记相对工件的变换与相机相对底盘的变换共同决定停车目标。`integration_core/motion.py` 负责精调及停稳判断。

`run_marker_navigation.py check` 检查独立的区域导航配置。该入口通过场地标记建立参考系，以里程计驱动到用户记录的区域停车点，适用于通道已确认畅通的场地。发布配置内的场地尺寸和标记分组仅为示例。实机使用前按自己的布设配置 ID、尺寸以及相机外参。

[迁移参数](config/migration/README.md) · [系统说明](../README.md)
