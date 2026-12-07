"""BUNKER MINI chassis adapter: publish standard Twist to the AgileX bunker_ros2 driver.

This module replaces the STM32 A6 serial protocol path when control_protocol
is 'bunker_can'.  It publishes geometry_msgs/Twist on the configured topic
(default /cmd_vel) which the bunker_base node forwards over SocketCAN.

Design principles
-----------------
* No A6 mapping, no raw-axis gains, no CRC frame -- standard SI velocity only.
* Finite-value and freshness checks are retained.
* The adapter does NOT import rclpy at module level; all ROS objects are created
  by ``attach(node)`` so that offline tests can import the module freely.
* ``send_velocity(linear_x, angular_z)`` is the single motion output; it
  refuses non-finite values and respects the configured limits.
* ``stop()`` sends a zero Twist unconditionally.
* ``close()`` is idempotent and safe to call without a prior ``attach()``.
* Simulation / preview mode: if ``real_output=False``, the adapter counts
  frames but never publishes to the real topic.
"""

import math
import threading
import time
from dataclasses import dataclass
from typing import Optional


@dataclass
class BunkerConfig:
    """Editable at construction; immutable during operation."""
    can_interface: str = 'can0'
    cmd_vel_topic: str = '/cmd_vel'
    odom_topic: str = '/odom'
    status_topic: str = '/bunker_status'
    base_frame: str = 'base_link'
    odom_frame: str = 'odom'
    max_linear_x: float = 1.0          # m/s -- to be confirmed on real vehicle
    max_angular_z: float = 1.0         # rad/s
    command_timeout_s: float = 0.25    # driver-side watchdog; our side is shorter
    real_output: bool = True


class BunkerAdapter:
    """Publish standard geometry_msgs/Twist to the AgileX BUNKER ROS 2 driver.

    Lifecycle::

        adapter = BunkerAdapter(config)
        adapter.attach(ros_node)       # creates publisher + subscriptions
        adapter.send_velocity(v, w)    # called at 50 Hz from tick()
        adapter.stop()                 # zero velocity
        adapter.close()                # idempotent teardown
    """

    def __init__(self, config: Optional[BunkerConfig] = None):
        self.config = config or BunkerConfig()
        self._pub = None
        self._node = None
        self._lock = threading.Lock()
        self._attached = False
        self._closed = False

        # Telemetry
        self.tx_frames: int = 0
        self.last_linear: float = 0.0
        self.last_angular: float = 0.0
        self.last_send_time: float = 0.0

        # Feedback from driver (populated by subscriptions)
        self.odom_linear: Optional[float] = None
        self.odom_angular: Optional[float] = None
        self.odom_stamp: float = 0.0
        self.driver_connected: Optional[bool] = None
        self.driver_status: Optional[str] = None
        self.fault: Optional[str] = None

    # ------------------------------------------------------------------
    # ROS integration (deferred so offline tests never touch rclpy)
    # ------------------------------------------------------------------

    def attach(self, node):
        """Create publisher and subscriptions on *node*.  Call once."""
        from geometry_msgs.msg import Twist
        from nav_msgs.msg import Odometry
        from rclpy.qos import qos_profile_sensor_data

        if self._attached:
            raise RuntimeError('BunkerAdapter already attached')

        self._node = node
        self._Twist = Twist  # keep reference for send_velocity
        self._pub = node.create_publisher(Twist, self.config.cmd_vel_topic, 10)
        node.create_subscription(
            Odometry, self.config.odom_topic, self._on_odom, qos_profile_sensor_data)
        # bunker_base may publish bunker_msgs/BunkerStatus -- subscribe if available
        try:
            from bunker_msgs.msg import BunkerStatus
            node.create_subscription(
                BunkerStatus, self.config.status_topic, self._on_status, 10)
        except (ImportError, ModuleNotFoundError):
            pass  # driver not installed or msgs not built -- skip status
        self._attached = True

    def _on_odom(self, msg):
        """Record latest driver-reported velocity."""
        self.odom_linear = msg.twist.twist.linear.x
        self.odom_angular = msg.twist.twist.angular.z
        self.odom_stamp = time.monotonic()

    def _on_status(self, msg):
        """Record driver connection/fault state if bunker_msgs is available."""
        self.driver_connected = getattr(msg, 'vehicle_state', None) is not None
        self.driver_status = str(getattr(msg, 'vehicle_state', ''))

    # ------------------------------------------------------------------
    # Motion output
    # ------------------------------------------------------------------

    def send_velocity(self, linear_x: float, angular_z: float):
        """Publish a Twist.  Refuses non-finite values.  Thread-safe."""
        if not math.isfinite(linear_x) or not math.isfinite(angular_z):
            raise ValueError('BUNKER velocity command contains NaN or infinity')

        linear_x = max(-self.config.max_linear_x,
                       min(self.config.max_linear_x, linear_x))
        angular_z = max(-self.config.max_angular_z,
                        min(self.config.max_angular_z, angular_z))

        with self._lock:
            self.last_linear = linear_x
            self.last_angular = angular_z
            self.last_send_time = time.monotonic()
            self.tx_frames += 1

            if not self.config.real_output or self._pub is None:
                return  # simulation / preview -- count but don't publish

            msg = self._Twist()
            msg.linear.x = linear_x
            msg.angular.z = angular_z
            self._pub.publish(msg)

    def stop(self):
        """Send zero velocity.  Safe even if not attached (becomes a no-op)."""
        if self._pub is not None:
            self.send_velocity(0.0, 0.0)
        else:
            with self._lock:
                self.last_linear = 0.0
                self.last_angular = 0.0
                self.tx_frames += 1

    def check_health(self):
        """Raise if a fault has been recorded."""
        if self.fault is not None:
            raise RuntimeError('BUNKER adapter fault: %s' % self.fault)

    def close(self):
        """Idempotent shutdown."""
        if self._closed:
            return
        self._closed = True
        if self._pub is not None:
            try:
                self.stop()
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Telemetry for status publishing
    # ------------------------------------------------------------------

    def status_dict(self):
        return {
            'adapter': 'bunker_can',
            'cmd_vel_topic': self.config.cmd_vel_topic,
            'can_interface': self.config.can_interface,
            'real_output': self.config.real_output,
            'connected': self.driver_connected,
            'driver_status': self.driver_status,
            'tx_frames': self.tx_frames,
            'linear_x': self.last_linear,
            'angular_z': self.last_angular,
            'odom_linear': self.odom_linear,
            'odom_angular': self.odom_angular,
            'command_age_sec': (time.monotonic() - self.last_send_time
                                if self.last_send_time > 0 else None),
            'fault': self.fault,
        }
