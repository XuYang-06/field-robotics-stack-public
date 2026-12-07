"""Load the preserved upstream encoders/controllers without ROS side effects."""
import importlib.util
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
NAV = ROOT / 'navigation'


def load(name, relative):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, NAV / relative)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(name, None)
        raise
    return module


def wheel_protocol():
    return load('_integration_original_rostoc', 'integrations/ros2_bridge/rostoc.py')


def collision_model():
    return load('_integration_original_follower',
                'src/navigation/wheeled_hybrid_nav/scripts/follower_core.py')
