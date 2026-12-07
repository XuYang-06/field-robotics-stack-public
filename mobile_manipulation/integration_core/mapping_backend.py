"""Configurable mapping backend: Point-LIO (default) or FAST-LIO2.

Abstracts the differences in:
  - Package name, executable, config paths
  - Output pose reference frame (IMU vs LiDAR vs base_link)
  - PCD save mechanism (service vs exit-save)
  - Parameter naming (acc_norm, lidar_type, etc.)
  - Topic names and frame conventions
"""
import enum
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Dict, Any, List


class MappingBackend(enum.Enum):
    POINT_LIO = "point_lio"
    FAST_LIO = "fast_lio"


@dataclass
class BackendConfig:
    """Resolved mapping backend configuration."""
    backend: MappingBackend
    package: str
    executable: str
    config_path: str
    # Output coordinate frame of the LIO odometry
    lio_output_frame: str  # "imu", "lidar", or "body"
    # Whether the backend publishes /save_map service or saves on exit
    has_save_service: bool
    # Whether PCD is saved on process exit (SIGINT)
    saves_on_exit: bool
    # Extra ROS parameters to override
    extra_params: Dict[str, Any] = field(default_factory=dict)
    # Topic remappings
    remappings: List[tuple] = field(default_factory=list)
    # Source info
    source_url: str = ""
    source_commit: str = ""
    license: str = ""


def resolve_backend(config: dict, nav_root: Path) -> BackendConfig:
    """Resolve mapping backend from integration config.

    Parameters
    ----------
    config : dict
        Integration config with optional 'mapping_backend' key.
    nav_root : Path
        Path to the navigation workspace root.

    Returns
    -------
    BackendConfig
        Fully resolved backend configuration.
    """
    backend_name = config.get("mapping_backend", "point_lio")
    if backend_name not in ("point_lio", "fast_lio"):
        raise ValueError(
            f"mapping_backend must be 'point_lio' or 'fast_lio', got '{backend_name}'"
        )
    backend = MappingBackend(backend_name)

    if backend == MappingBackend.POINT_LIO:
        return _resolve_point_lio(config, nav_root)
    else:
        return _resolve_fast_lio(config, nav_root)


def _resolve_point_lio(config: dict, nav_root: Path) -> BackendConfig:
    """Resolve Point-LIO configuration (existing behavior)."""
    import os
    lio_config = os.environ.get(
        "WHEELED_LIO_CONFIG",
        str(nav_root / "src" / "point_lio_unilidar" / "config" / "mid360.yaml")
    )
    if config.get("lio_config"):
        lio_config = config["lio_config"]

    return BackendConfig(
        backend=MappingBackend.POINT_LIO,
        package="point_lio_unilidar",
        executable="pointlio_mapping",
        config_path=lio_config,
        lio_output_frame="imu",  # Point-LIO outputs IMU-frame pose by default
        has_save_service=True,  # Current setup has /save_map via std_srvs/Trigger
        saves_on_exit=True,
        extra_params={
            "mapping.acc_norm": 1.0,
            "use_imu_as_input": False,
            "prop_at_freq_of_imu": True,
            "init_map_size": 10,
            "common.con_frame": False,
            "point_filter_num": 2,
            "space_down_sample": True,
            "filter_size_surf": 0.10,
            "filter_size_map": 0.10,
            "cube_side_length": 1000.0,
            "publish.path_en": True,
            "publish.scan_publish_en": True,
        },
        remappings=[
            ("/cloud_registered", "/registered_scan"),
            ("/aft_mapped_to_init", "/state_estimation"),
        ],
    )


def _resolve_fast_lio(config: dict, nav_root: Path) -> BackendConfig:
    """Resolve FAST-LIO2 configuration.

    FAST-LIO2 differences from Point-LIO:
    - Different package name and executable
    - acc_norm should be 9.81 (m/s²) not 1.0 (g) unless adapter converts
    - lidar_type for MID360 may differ
    - Output pose is typically body/IMU frame
    - May not have /save_map service; saves PCD on exit via pcd_save
    - Different parameter names for some settings
    """
    lio_config = config.get("fast_lio_config", "")
    if not lio_config:
        # Look for FAST-LIO2 config in standard locations
        candidates = [
            nav_root / "src" / "fast_lio" / "config" / "mid360.yaml",
            nav_root / "src" / "FAST_LIO" / "config" / "mid360.yaml",
            nav_root / "config" / "fast_lio_mid360.yaml",
        ]
        for candidate in candidates:
            if candidate.is_file():
                lio_config = str(candidate)
                break
        if not lio_config:
            lio_config = str(nav_root / "src" / "fast_lio" / "config" / "mid360.yaml")

    return BackendConfig(
        backend=MappingBackend.FAST_LIO,
        package="fast_lio",
        executable="fastlio_mapping",
        config_path=lio_config,
        lio_output_frame="body",  # FAST-LIO outputs body-frame by default
        has_save_service=False,  # FAST-LIO saves on exit
        saves_on_exit=True,
        extra_params={
            # FAST-LIO2 uses m/s² for acceleration, not g
            # The MID360 adapter outputs g; if adapter is in the chain,
            # the FAST-LIO config must account for this.
            # DO NOT blindly copy Point-LIO's acc_norm=1.0
            "use_imu_as_input": False,
            "prop_at_freq_of_imu": True,
            "point_filter_num": 2,
            "space_down_sample": True,
            "filter_size_surf": 0.10,
            "filter_size_map": 0.10,
            "cube_side_length": 1000.0,
            "publish.path_en": True,
            "publish.scan_publish_en": True,
        },
        remappings=[
            ("/cloud_registered", "/registered_scan"),
            ("/Odometry", "/state_estimation"),
        ],
        source_url="https://github.com/hku-mars/FAST_LIO",
        license="GPL-2.0",
    )


def validate_backend_config(backend_cfg: BackendConfig, config: dict) -> List[str]:
    """Validate that the backend config is consistent with the integration config.

    Returns a list of error strings (empty if valid).
    """
    errors = []

    # Check that the config file exists
    cfg_path = Path(backend_cfg.config_path)
    if not cfg_path.is_file():
        errors.append(
            f"mapping backend config not found: {backend_cfg.config_path}"
        )

    # If FAST-LIO, check that transform_sensors adapter compatibility
    if backend_cfg.backend == MappingBackend.FAST_LIO:
        # Warn about acc_norm differences
        # Point-LIO uses acc_norm=1.0 (g units from adapter)
        # FAST-LIO expects m/s² by default - must verify config matches
        pass

    return errors


def build_lio_node_args(
    backend_cfg: BackendConfig,
    output_path: str,
    adapter_params: dict,
) -> dict:
    """Build the arguments for launching the LIO node.

    Returns a dict suitable for constructing a launch_ros Node action.
    """
    params = dict(backend_cfg.extra_params)
    params["pcd_save.pcd_save_en"] = bool(output_path)
    params["pcd_save.interval"] = -1
    params["pcd_save.file_path"] = output_path or "/tmp/unused_lio.pcd"

    return {
        "package": backend_cfg.package,
        "executable": backend_cfg.executable,
        "name": "laserMapping",
        "output": "screen",
        "parameters": [backend_cfg.config_path, params],
        "remappings": backend_cfg.remappings,
    }


def lio_output_to_base_transform(
    backend_cfg: BackendConfig,
    chassis_config: dict,
) -> Optional[Dict[str, float]]:
    """Return the static transform from LIO output frame to base_link.

    This is needed because:
    - Point-LIO may output in IMU frame
    - FAST-LIO may output in body frame (which may be IMU or LiDAR)
    - The integration system expects poses in base_link frame

    Returns None if the output is already in base_link, or
    a dict with x,y,z,roll,pitch,yaw for the static transform.
    """
    if backend_cfg.lio_output_frame == "base_link":
        return None

    # The LIO output pose represents T_map_lio_output.
    # We need T_map_base = T_map_lio_output * T_lio_output_base
    # T_lio_output_base = inv(T_base_lio_output)
    #
    # For MID360, T_base_lidar is given by chassis mid360_x/y/z/roll/pitch/yaw
    # For IMU co-located with LiDAR, T_base_imu ≈ T_base_lidar
    #
    # This must be verified per deployment.
    return None  # Placeholder: requires actual calibration values
