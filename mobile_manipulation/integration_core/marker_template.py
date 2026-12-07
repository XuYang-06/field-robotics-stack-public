"""Physical slot definitions and workpiece-only image ROI, without guessing IDs."""
import copy
import json
import math
from pathlib import Path

import numpy as np


SLOT_LAYOUT = {
    0: ('front_upper_left', 'toward_vehicle'),
    1: ('front_lower_left', 'toward_vehicle'),
    2: ('front_upper_right', 'toward_vehicle'),
    3: ('front_upper_right', 'up'),
}


def checked_ignore_top_rows(value, image_height):
    if type(image_height) is not int or image_height <= 0:
        raise ValueError('工件识别图像高度必须为正整数')
    if type(value) is not int or not 0 <= value < image_height:
        raise ValueError('image_filter.ignore_top_rows待设置：整数，0关闭顶部过滤，且必须小于图像高度')
    return value


def read_template(path):
    template = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    if not isinstance(template, dict) or template.get('format_version') != 1:
        raise ValueError('工件固定位置模板格式无效')
    if (template.get('aruco_dictionary') != 'DICT_4X4_50' or
            template.get('allowed_marker_id_range') != [0, 31] or
            template.get('black_edge_m') != .033 or template.get('white_margin_m') != .006):
        raise ValueError('工件固定位置模板必须使用已确认的字典、ID范围和标记尺寸')
    slots = template.get('slots')
    if not isinstance(slots, list) or len(slots) != 4:
        raise ValueError('工件模板需包含已确认的0～3四个固定位置')
    seen = set()
    for slot in slots:
        if not isinstance(slot, dict):
            raise ValueError('固定位置必须为对象')
        slot_id = slot.get('slot_id')
        if type(slot_id) is not int or slot_id not in SLOT_LAYOUT or slot_id in seen:
            raise ValueError('固定位置编码必须为互不重复的0～3')
        if (slot.get('connection'), slot.get('face')) != SLOT_LAYOUT[slot_id]:
            raise ValueError('固定位置的连接位置/安装面与用户定义不一致')
        if 'marker_id' in slot:
            raise ValueError('历史几何槽位模板不保存实际ID；当前固定ID请配置fixed_marker_map.json')
        if any(not isinstance(slot.get(key), str) or not slot[key] for key in ('name', 'role')):
            raise ValueError('固定位置名称/角色未设置')
        pose = slot.get('model_from_code_xyzrpy')
        if pose is not None and (not isinstance(pose, (list, tuple)) or len(pose) != 6 or
                any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in pose)):
            raise ValueError('固定位置的三维坐标/方向必须为null待定或6个有限数，单位m/rad')
        for key in ('center_xyz_m','normal_xyz'):
            value=slot.get(key)
            if value is not None and (not isinstance(value,list) or len(value)!=3 or any(
                    isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) for v in value)):
                raise ValueError('固定位置的'+key+'必须为3个有限数')
        if slot.get('normal_xyz') is not None and not np.isclose(np.linalg.norm(slot['normal_xyz']),1,atol=1e-7):
            raise ValueError('固定位置码面法向必须为单位向量')
        seen.add(slot_id)
    image_filter = template.get('image_filter')
    if not isinstance(image_filter, dict) or 'ignore_top_rows' not in image_filter:
        raise ValueError('工件模板缺少image_filter.ignore_top_rows')
    rows = image_filter['ignore_top_rows']
    if rows is not None and (type(rows) is not int or rows < 0):
        raise ValueError('image_filter.ignore_top_rows必须为null待定或非负整数')
    return template


def apply_slots(model, template):
    """Populate slot geometry; runtime marker_id bindings stay independent."""
    slots = {slot['slot_id']: slot for slot in template['slots']}
    codes = model.get('codes', [])
    if not isinstance(codes, list):
        return
    for code in codes:
        if not isinstance(code, dict):
            continue  # Config validation reports malformed bindings.
        slot_id = code.get('slot_id')
        if type(slot_id) is not int or slot_id not in slots:
            continue
        slot = slots[slot_id]
        code.update(role=slot['role'], edge_m=template['black_edge_m'],
                    white_margin_m=template['white_margin_m'],
                    model_from_code_xyzrpy=copy.deepcopy(slot['model_from_code_xyzrpy']),
                    center_xyz_m=copy.deepcopy(slot.get('center_xyz_m')),
                    normal_xyz=copy.deepcopy(slot.get('normal_xyz')))


def detect_workpiece_observations(detector, gray, ignore_top_rows):
    """Crop before detection, then restore original pixels for unchanged K/PnP."""
    if not isinstance(gray, np.ndarray) or gray.ndim != 2 or min(gray.shape) <= 0:
        raise ValueError('工件ROI识别需要非空二维灰度图')
    rows = checked_ignore_top_rows(ignore_top_rows, gray.shape[0])
    observations = []
    for item in detector.detect(gray[rows:, :]):
        points = np.asarray(item['corners'], dtype=float)
        if (points.shape != (4, 2) or not np.all(np.isfinite(points)) or
                np.any(points < 0) or np.any(points[:, 0] >= gray.shape[1]) or
                np.any(points[:, 1] >= gray.shape[0] - rows)):
            raise ValueError('工件ROI检测返回无效角点')
        points = points.copy()
        points[:, 1] += rows
        observations.append(dict(item, corners=points))
    return observations
