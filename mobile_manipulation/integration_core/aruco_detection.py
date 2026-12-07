"""Explicit ArUco dictionaries/IDs; OpenCV 4.5 and 4.7+ detection APIs."""
import re
import numpy as np


def dictionary_size(name):
    if isinstance(name,str):
        match=re.fullmatch(r'DICT_[4567]X[4567]_(50|100|250|1000)',name)
        if match and name[5]==name[7]:
            return int(match.group(1))
        if name=='DICT_ARUCO_ORIGINAL':
            return 1024
    raise ValueError('ArUco字典待提供，需为OpenCV标准ArUco字典名称')


def marker_id_bounds(model,count):
    limits=model.get('allowed_marker_id_range',[0,count-1])
    if (not isinstance(limits,(list,tuple)) or len(limits)!=2 or
            any(type(value) is not int for value in limits) or
            not 0<=limits[0]<=limits[1]<count):
        raise ValueError('ArUco允许ID范围无效或超出字典范围')
    return limits


class ArucoObservations:
    def __init__(self,cv,models):
        if not hasattr(cv,'aruco'):
            raise RuntimeError('需要带aruco模块的opencv-contrib-python-headless')
        self.cv=cv
        self.detectors={}
        self.known={}
        for model in models:
            name=model.get('aruco_dictionary')
            count=dictionary_size(name)
            low,high=marker_id_bounds(model,count)
            ids=[]
            for code in model['codes']:
                marker_id=code.get('marker_id')
                if type(marker_id) is not int or not low<=marker_id<=high:
                    raise ValueError('ArUco ID待提供或超出所选字典/允许ID范围')
                ids.append(marker_id)
            if len(set(ids))!=len(ids):
                raise ValueError('同一模型的ArUco ID必须互不相同')
            self.known.setdefault(name,set()).update(ids)
            if name in self.detectors:
                continue
            constant=getattr(cv.aruco,name,None)
            if constant is None:
                raise ValueError('当前OpenCV不支持所配置的ArUco字典：'+name)
            dictionary=cv.aruco.getPredefinedDictionary(constant)
            parameters=(cv.aruco.DetectorParameters() if hasattr(cv.aruco,'DetectorParameters')
                        else cv.aruco.DetectorParameters_create())
            if hasattr(cv.aruco,'ArucoDetector'):
                detector=cv.aruco.ArucoDetector(dictionary,parameters)
                self.detectors[name]=detector.detectMarkers
            else:
                self.detectors[name]=(lambda image,d=dictionary,p=parameters:
                    cv.aruco.detectMarkers(image,d,parameters=p))

    def detect(self,gray):
        observations=[]
        for name,detect in self.detectors.items():
            corners,ids,_=detect(gray)
            if ids is None:
                continue
            for quad,marker_id in zip(corners,np.asarray(ids).reshape(-1)):
                marker_id=int(marker_id)
                if marker_id not in self.known[name]:
                    continue
                # OpenCV returns decoded marker TL/TR/BR/BL, including rotation.
                # Preserve this order: sorting corners by image x/y loses marker axes.
                points=np.asarray(quad,dtype=float).reshape(4,2)
                if np.all(np.isfinite(points)):
                    observations.append({'aruco_dictionary':name,'marker_id':marker_id,'corners':points})
        return observations
