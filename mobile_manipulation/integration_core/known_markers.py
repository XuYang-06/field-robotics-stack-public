"""Fixed ArUco ID-to-installation mappings; one observed known ID is enough."""
import copy
import hashlib
import json
import math
from pathlib import Path
from .config_files import read_document
from .aruco_detection import dictionary_size, marker_id_bounds


def model_token(model):
    payload=json.dumps(model,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')
    return hashlib.sha256(payload).hexdigest()


def read_fixed_marker_map(path):
    data=read_document(path)
    return checked_fixed_marker_map(data)


def checked_fixed_marker_map(data):
    if not isinstance(data,dict) or data.get('format_version')!=2:
        raise ValueError('固定ID位置映射格式无效，需format_version=2')
    if not isinstance(data.get('workpieces'),dict) or set(data['workpieces'])!={'first','second'}:
        raise ValueError('需分别配置first和second两个桁架的固定ID位置映射')
    if not isinstance(data.get('image_filter'),dict) or 'ignore_top_rows' not in data['image_filter']:
        raise ValueError('固定ID位置映射缺少image_filter.ignore_top_rows')
    return data


def model_errors(model,label):
    errors=[]
    def need(condition,message):
        if not condition:errors.append(label+'.'+message)
    def vector(value,n):
        return isinstance(value,(list,tuple)) and len(value)==n and all(
            not isinstance(v,bool) and isinstance(v,(int,float)) and math.isfinite(v) for v in value)
    if not isinstance(model,dict):return [label+'必须为模型对象']
    try:
        count=dictionary_size(model.get('aruco_dictionary'))
    except ValueError:
        errors.append(label+'.ArUco字典必须是OpenCV支持的字典名称')
        count=50
    try:
        low,high=marker_id_bounds(model,count)
    except ValueError:
        errors.append(label+'.允许ID范围必须为所选字典内的有效区间')
        low,high=0,count-1
    need(model.get('geometry_confirmed') is True,'固定ID对应的安装位姿尚未确认')
    need(type(model.get('required_visible_codes')) is int and model['required_visible_codes']==1,
         '识别一个已配置固定ID即可定位，required_visible_codes必须为1')
    distance=model.get('stop_distance_cm')
    need(not isinstance(distance,bool) and isinstance(distance,(int,float)) and math.isfinite(distance) and distance>0,
         '停车距离S待提供')
    need(vector(model.get('front_reference_xyzrpy'),6),'车辆正前方停车参考待填，单位m/rad')
    codes=model.get('codes')
    if not isinstance(codes,list) or not codes:
        errors.append(label+'至少配置一个固定ID与安装位置的对应项');return errors
    ids=[]
    for i,code in enumerate(codes):
        if not isinstance(code,dict):errors.append(label+f'.codes[{i}]必须为对象');continue
        value=code.get('marker_id')
        need(type(value) is int and low<=value<=high,f'codes[{i}].固定ArUco ID待填或超出允许范围')
        if type(value) is int:ids.append(value)
        for key,positive in (('edge_m',True),('white_margin_m',False)):
            number=code.get(key)
            need(not isinstance(number,bool) and isinstance(number,(int,float)) and math.isfinite(number)
                 and (number>0 if positive else number>=0),f'codes[{i}].{key}需填写实际米制尺寸')
        need(vector(code.get('model_from_code_xyzrpy'),6),f'codes[{i}].相对桁架的固定位置/印刷朝向待填，单位m/rad')
    need(len(set(ids))==len(ids),'固定ArUco ID必须互不相同，一码只能对应一个安装位置')
    from .marker_spacing import spacing_errors
    errors.extend(label+'.'+e for e in spacing_errors(
        [c for c in codes if isinstance(c,dict)],model.get('spacing_checks',[]),
        'position_name','model_from_code_xyzrpy'))
    return errors


class FixedMarkerRegistry:
    """Resolve a decoded ID to its owning truss and immutable installation pose."""
    def __init__(self,workpieces):
        self._locations={}
        for workpiece,model in workpieces.items():
            dictionary=model['aruco_dictionary']
            low,high=marker_id_bounds(model,dictionary_size(dictionary))
            for code in model['codes']:
                marker_id=code.get('marker_id')
                pose=code.get('model_from_code_xyzrpy')
                if type(marker_id) is not int or not low<=marker_id<=high:
                    raise ValueError('固定ID位置表存在未填写或越界ID')
                if (not isinstance(pose,(list,tuple)) or len(pose)!=6 or any(isinstance(v,bool) or
                        not isinstance(v,(int,float)) or not math.isfinite(v) for v in pose)):
                    raise ValueError('固定ID对应的安装位置/朝向待填')
                key=(dictionary,marker_id)
                if key in self._locations:
                    raise ValueError('同字典固定ID重复，不能唯一确定桁架和安装位置')
                self._locations[key]=dict(workpiece=workpiece,aruco_dictionary=dictionary,
                    marker_id=marker_id,position_name=code.get('position_name'),
                    model_from_code_xyzrpy=copy.deepcopy(pose))

    def lookup(self,marker_id,aruco_dictionary='DICT_4X4_50'):
        if type(marker_id) is not int:return None
        return copy.deepcopy(self._locations.get((aruco_dictionary,marker_id)))


def docking_station(config,name,completed):
    station=copy.deepcopy(config['stations'][name])
    if station.get('docking_method')=='navigation_only':
        return station,name
    if completed not in (0,1):raise ValueError('两层之后的任务待定')
    if name=='dropoff' and completed==0:
        station['docking_method']='navigation_only'
        return station,name
    key='first' if name=='dropoff' or completed==0 else 'second'
    model=copy.deepcopy(config['_known_markers']['workpieces'][key])
    problems=model_errors(model,key)
    if problems:raise ValueError('；'.join(problems))
    station.update(docking_method='qr_model',qr_model=model,model_token=model_token(model))
    return station,key
