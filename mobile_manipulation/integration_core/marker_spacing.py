"""Check measured 3D centre spacing without assuming markers are coplanar."""
import math


def spacing_errors(entries, checks, name_key, pose_key):
    errors=[]
    if not isinstance(checks,list):
        return ['spacing_checks必须为列表']
    positions={entry[name_key]:entry.get(pose_key) for entry in entries if isinstance(entry.get(name_key),str)}
    for index,check in enumerate(checks):
        label='spacing_checks[%d]' % index
        if not isinstance(check,dict):
            errors.append(label+'必须为配置对象');continue
        distance=check.get('center_distance_m')
        if distance is None:
            continue  # Optional redundant measurement; the full poses remain authoritative.
        pair=check.get('positions'); tolerance=check.get('tolerance_m',.005)
        if (not isinstance(pair,list) or len(pair)!=2 or any(not isinstance(p,str) for p in pair)
                or pair[0]==pair[1]):
            errors.append(label+'.positions需为两个不同的标记位置名');continue
        if any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or v<=0
               for v in (distance,tolerance)):
            errors.append(label+'的间距/容差必须为正有限数');continue
        poses=[positions.get(name) for name in pair]
        if any(not isinstance(p,(list,tuple)) or len(p)!=6 or any(
                isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) for v in p) for p in poses):
            errors.append(label+'对应标记的6D位姿尚未填写');continue
        actual=math.sqrt(sum((a-b)**2 for a,b in zip(poses[0][:3],poses[1][:3])))
        if abs(actual-distance)>tolerance:
            errors.append(label+'间距与位姿不一致：填写%.4f m，坐标算得%.4f m' % (distance,actual))
    return errors
