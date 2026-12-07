"""Remember pickup-specific marker IDs; image side is evidence, never identity."""
from dataclasses import dataclass
import math
import threading
import numpy as np


@dataclass(frozen=True)
class MarkerSighting:
    marker_id: int
    center_px: tuple
    image_side: str
    corners_px: tuple
    image_stamp_ns: int
    optical_frame: str
    image_size: tuple
    target_center_x_px: float


class WorkpieceIdentityRegistry:
    """One two-workpiece batch, learned from explicitly selected target markers.

    The caller must select the target workpiece first: passing every marker in
    an image would silently include background workpieces. Registration stays
    pending until the pickup operation has actually succeeded. No hardware or
    persistent auto-resume is performed here.
    """
    def __init__(self, *, optical_frame, max_observation_age_s):
        if not isinstance(optical_frame, str) or not optical_frame:
            raise ValueError('相机光学坐标系待提供')
        if (isinstance(max_observation_age_s, bool) or
                not isinstance(max_observation_age_s, (int, float)) or
                not math.isfinite(max_observation_age_s) or max_observation_age_s <= 0):
            raise ValueError('ID登记图像有效期需明确配置')
        self.optical_frame = optical_frame
        self.dictionary = 'DICT_4X4_50'
        self.max_age_s = max_observation_age_s
        self._lock = threading.RLock()
        self._owners = {}
        self._records = {}
        self._pending_index = None
        self._pending = {}
        self._last_stamp = -1

    @staticmethod
    def _id(value):
        if type(value) is not int or not 0 <= value <= 31:
            raise ValueError('工件ID必须为0～31的整数')
        return value

    def begin_pickup(self, index):
        with self._lock:
            if type(index) is not int or index not in (1, 2):
                raise ValueError('当前只登记第一、第二个桁架，不自动开始第三层')
            if self._pending_index is not None:
                raise ValueError('已有待确认的取件登记')
            if index != len(self._records) + 1:
                raise ValueError('必须按第一、第二个桁架顺序登记，不能覆盖已确认归属')
            self._pending_index = index
            self._pending = {}
            self._last_stamp = -1

    def observe_target(self, observations, *, image_stamp_ns, image_now_ns,
                       optical_frame, image_width, image_height, target_center_x_px):
        """Add fresh, target-selected observations; reject conflicts atomically."""
        with self._lock:
            if self._pending_index is None:
                raise ValueError('尚未开始本次取件ID登记')
            if (type(image_stamp_ns) is not int or type(image_now_ns) is not int or
                    image_stamp_ns < 0 or image_stamp_ns <= self._last_stamp or
                    not 0 <= image_now_ns-image_stamp_ns <= self.max_age_s*1e9):
                raise ValueError('登记图像过期、重复、倒退或时间无效')
            if optical_frame != self.optical_frame:
                raise ValueError('登记相机坐标系不匹配')
            if (type(image_width) is not int or type(image_height) is not int or
                    min(image_width, image_height) <= 0 or isinstance(target_center_x_px, bool) or
                    not isinstance(target_center_x_px, (int, float)) or
                    not math.isfinite(target_center_x_px) or not 0 <= target_center_x_px < image_width):
                raise ValueError('目标工件图像参考位置/图像尺寸无效')
            if not isinstance(observations, (list, tuple)) or not observations:
                raise ValueError('没有已确认属于目标桁架的标记')
            additions = {}
            for observation in observations:
                if not isinstance(observation, dict) or observation.get('aruco_dictionary') != self.dictionary:
                    raise ValueError('登记只接受工件DICT_4X4_50，不混入场地码')
                marker_id = self._id(observation.get('marker_id'))
                if marker_id in additions:
                    raise ValueError('同一帧重复出现同ID，不能决定归属')
                if marker_id in self._owners:
                    raise ValueError('ID已属于另一个已取桁架，不能重新分配')
                corners = np.asarray(observation.get('corners'), dtype=float)
                if (corners.shape != (4, 2) or not np.all(np.isfinite(corners)) or
                        np.any(corners < 0) or np.any(corners[:, 0] >= image_width) or
                        np.any(corners[:, 1] >= image_height) or
                        abs(float(np.dot(corners[:, 0], np.roll(corners[:, 1], -1))-
                                  np.dot(corners[:, 1], np.roll(corners[:, 0], -1)))) < 1e-12):
                    raise ValueError('标记角点无效、越界或退化')
                center = tuple(float(v) for v in corners.mean(axis=0))
                side = 'left' if center[0] < target_center_x_px else 'right' if center[0] > target_center_x_px else 'center'
                additions[marker_id] = MarkerSighting(marker_id, center, side,
                    tuple(tuple(float(v) for v in row) for row in corners), image_stamp_ns,
                    optical_frame, (image_width, image_height), float(target_center_x_px))
            self._pending.update(additions)
            self._last_stamp = image_stamp_ns
            return tuple(self._pending[key] for key in sorted(self._pending))

    def confirm_pickup(self):
        """Caller invokes only after successful cell.pick(), including RM0x08."""
        with self._lock:
            if self._pending_index is None or not self._pending:
                raise ValueError('本次取件尚无可确认的ID记录')
            index = self._pending_index
            self._records[index] = dict(self._pending)
            self._owners.update({marker_id: index for marker_id in self._pending})
            self._pending_index, self._pending = None, {}
            return index

    def discard_pending(self):
        """Explicitly discard an unconfirmed registration; never reassign old IDs."""
        with self._lock:
            self._pending_index, self._pending = None, {}

    def owner(self, marker_id, *, aruco_dictionary='DICT_4X4_50'):
        with self._lock:
            if aruco_dictionary != self.dictionary:
                return None
            return self._owners.get(self._id(marker_id))

    def records(self, index):
        with self._lock:
            values = self._records.get(index, {})
            return tuple(values[key] for key in sorted(values))

    def partition_visible(self, observations):
        """Return observed IDs by pickup number; unlearned IDs remain unknown."""
        with self._lock:
            groups = {1: [], 2: []}
            unknown, ignored, seen = [], [], set()
            for observation in observations:
                if observation.get('aruco_dictionary') != self.dictionary:
                    ignored.append(observation)
                    continue
                marker_id = self._id(observation.get('marker_id'))
                if marker_id in seen:
                    raise ValueError('同一帧同ID重复，拒绝归属分类')
                seen.add(marker_id)
                index = self._owners.get(marker_id)
                if index is None:
                    unknown.append(observation)
                else:
                    groups[index].append(observation)
            return dict(by_workpiece=groups, unknown=unknown, ignored=ignored)
