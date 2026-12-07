#!/usr/bin/env python3
"""为用户指定的官方 z1_sdk 源码添加通信状态绑定，随后需在 Jetson 重新编译。

不下载 SDK、不安装、不连接设备。支持当前官方 arm_python_interface.cpp。
用法：python tools/patch_z1_sdk.py /absolute/path/to/z1_sdk
"""
from pathlib import Path
import argparse

ANCHOR = '        .def("sendRecv", &ArmInterface::sendRecv)'
REPLACEMENT = '''        .def("sendRecv", &ArmInterface::sendRecv, py::call_guard<py::gil_scoped_release>())
        .def("communication_ok", [](ArmInterface &self) {
            return !self._ctrlComp->udp->isDisConnect;
        })'''

def patch_binding(root: Path) -> bool:
    source = root / "examples_py" / "arm_python_interface.cpp"
    text = source.read_text(encoding="utf-8")
    if '.def("communication_ok"' in text:
        return False
    if text.count(ANCHOR) != 1:
        raise ValueError("SDK 源码版本不匹配，未修改；请核对绑定文件")
    source.write_text(text.replace(ANCHOR, REPLACEMENT), encoding="utf-8")
    return True

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sdk_root", type=Path)
    args = parser.parse_args()
    print("已添加绑定，请重新编译 SDK" if patch_binding(args.sdk_root) else "绑定已经存在，未重复修改")
