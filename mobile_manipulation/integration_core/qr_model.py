"""Pose from visible ArUco markers in a rigid slot model; legacy filename."""
import math
import numpy as np
from .motion import xyzrpy_matrix


def square_points(edge):
    half=edge/2
    return np.array([[-half,half,0],[half,half,0],[half,-half,0],[-half,-half,0]],dtype=float)


def model_points(code):
    transform=xyzrpy_matrix(code['model_from_code_xyzrpy'])
    points=square_points(code['edge_m'])
    return (transform@np.column_stack((points,np.ones(4))).T).T[:,:3]


def docking_goal(camera_from_model,base_from_camera,settings):
    """Vehicle stop in front of the truss at distance S, not a gripper grasp pose."""
    front=xyzrpy_matrix(settings['front_reference_xyzrpy'])
    offset=np.eye(4)
    offset[0,3]=-settings['stop_distance_cm']/100
    target=base_from_camera@camera_from_model@front@offset
    if not np.all(np.isfinite(target)):
        raise ValueError('二维码模型目标包含无效数值')
    return float(target[0,3]),float(target[1,3]),math.atan2(target[1,0],target[0,0])


def select_observations(observations,settings):
    selected=[]
    for code in settings['codes']:
        matches=[item for item in observations
                 if item['aruco_dictionary']==settings['aruco_dictionary'] and item['marker_id']==code['marker_id']]
        if len(matches)>1:
            raise ValueError('同字典同ID的ArUco重复可见，不能自动决定属于哪个工件')
        if matches:
            selected.append((code,matches[0]))
    if len(selected)<settings['required_visible_codes']:
        raise ValueError('当前可见二维码数量不足')
    return selected


def choose_pose(candidates,dock):
    if not candidates:
        raise ValueError('没有有效的二维码模型位姿')
    candidates=sorted(candidates,key=lambda item:item[0])
    best=candidates[0]
    for other in candidates[1:]:
        if other[0]-best[0]>dock['pose_ambiguity_margin_px']:
            continue
        translation=math.hypot(other[2][0]-best[2][0],other[2][1]-best[2][1])
        yaw=abs(math.atan2(math.sin(other[2][2]-best[2][2]),math.cos(other[2][2]-best[2][2])))
        if translation>dock['position_tolerance_m'] or yaw>dock['yaw_tolerance_rad']:
            raise ValueError('单码/少码位姿存在歧义，等待新的可区分观测')
    return best


def solve_model(observations,settings,camera_matrix,distortion,base_from_camera,dock,cv):
    """Multi-start IPPE + joint PnP with model-space corners on separate planes.

    A single square can have two close planar solutions. Distinct docking
    targets with near-equal image error are rejected; no silent pose choice.
    """
    selected=select_observations(observations,settings)
    objects=np.concatenate([model_points(code) for code,_ in selected])
    images=np.concatenate([item['corners'] for _,item in selected]).astype(float)
    starts=[]
    for code,item in selected:
        success,rotations,translations,*_=cv.solvePnPGeneric(square_points(code['edge_m']),
            item['corners'],camera_matrix,distortion,flags=cv.SOLVEPNP_IPPE_SQUARE)
        if not success:
            continue
        model_from_code=xyzrpy_matrix(code['model_from_code_xyzrpy'])
        for rotation,translation in zip(rotations,translations):
            camera_from_code=np.eye(4)
            camera_from_code[:3,:3]=cv.Rodrigues(rotation)[0]
            camera_from_code[:3,3]=np.asarray(translation).reshape(3)
            starts.append(camera_from_code@np.linalg.inv(model_from_code))
    candidates=[]
    for initial in starts:
        rotation=cv.Rodrigues(initial[:3,:3])[0]
        translation=initial[:3,3].reshape(3,1).copy()
        success,rotation,translation=cv.solvePnP(objects,images,camera_matrix,distortion,
            rotation,translation,True,flags=cv.SOLVEPNP_ITERATIVE)
        if not success:
            continue
        transform=np.eye(4)
        transform[:3,:3]=cv.Rodrigues(rotation)[0]
        transform[:3,3]=np.asarray(translation).reshape(3)
        if not np.all(np.isfinite(transform)):
            continue
        camera_points=(transform@np.column_stack((objects,np.ones(len(objects)))).T).T[:,:3]
        if np.any(camera_points[:,2]<=0):
            continue
        # An ArUco's calibrated +z is the outward printed-face normal. Its back
        # cannot be treated as a visible front face when selecting PnP poses.
        front=True
        for code,_ in selected:
            pose=transform@xyzrpy_matrix(code['model_from_code_xyzrpy'])
            if float(np.dot(pose[:3,2],pose[:3,3]))>=0:
                front=False
                break
        if not front:
            continue
        projected,_=cv.projectPoints(objects,rotation,translation,camera_matrix,distortion)
        error=float(np.sqrt(np.mean(np.sum((projected.reshape(-1,2)-images)**2,axis=1))))
        if not math.isfinite(error) or error>dock['max_reprojection_error_px']:
            continue
        goal=docking_goal(transform,base_from_camera,settings)
        candidates.append((error,transform,goal))
    best=choose_pose(candidates,dock)
    rotation=cv.Rodrigues(best[1][:3,:3])[0]
    front=xyzrpy_matrix(settings['front_reference_xyzrpy'])[:3,3].reshape(1,3)
    center=cv.projectPoints(front,rotation,best[1][:3,3],camera_matrix,distortion)[0].reshape(2)
    return {'camera_from_model':best[1].tolist(),'reprojection_error':best[0],
            'aruco_dictionary':settings['aruco_dictionary'],
            'visible_codes':[code['marker_id'] for code,_ in selected],
            'front_center_px':center.tolist(),
            'source_markers':[dict(aruco_dictionary=item['aruco_dictionary'],marker_id=item['marker_id'],
                                   corners=np.asarray(item['corners']).tolist()) for _,item in selected]}
