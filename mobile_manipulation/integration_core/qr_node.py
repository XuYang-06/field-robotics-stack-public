"""Standard ROS image/CameraInfo frontend for a user-provided Hikvision driver."""
import argparse
import json
import math
import numpy as np
from .config import read
from .motion import xyzrpy_matrix
from .qr_model import solve_model
from .aruco_detection import ArucoObservations
from .known_markers import model_token,FixedMarkerRegistry
from .marker_template import checked_ignore_top_rows,detect_workpiece_observations


def run(config_path):
    import cv2
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image, CameraInfo
    from std_msgs.msg import String
    config=read(config_path)
    camera=config['camera']
    markers=config['_known_markers']
    models=markers['workpieces']
    registry=FixedMarkerRegistry(models)
    ignore_top_rows=checked_ignore_top_rows(markers['image_filter']['ignore_top_rows'],camera['image_height'])
    detector=ArucoObservations(cv2,list(models.values()))

    class QrNode(Node):
        def __init__(self):
            super().__init__('integration_aruco')
            self.matrix=self.distortion=None
            self.calibration_frame=None
            self.calibration_size=None
            self.detector=detector
            self.pub=self.create_publisher(String,'/integration/qr_observations',10)
            self.create_subscription(CameraInfo,camera['camera_info_topic'],self.info,qos_profile_sensor_data)
            self.create_subscription(Image,camera['image_topic'],self.image,qos_profile_sensor_data)

        def info(self,message):
            self.matrix=self.distortion=None
            matrix=np.asarray(message.k,dtype=float).reshape(3,3)
            distortion=np.asarray(message.d,dtype=float)
            if (message.distortion_model not in ('plumb_bob','rational_polynomial') or
                    not np.all(np.isfinite(matrix)) or not np.all(np.isfinite(distortion)) or
                    matrix[0,0]<=0 or matrix[1,1]<=0 or message.header.frame_id!=camera['optical_frame']):
                return
            if (camera.get('image_width') is not None and message.width!=camera['image_width'] or
                    camera.get('image_height') is not None and message.height!=camera['image_height']):
                return
            self.matrix,self.distortion=matrix,distortion
            self.calibration_frame=message.header.frame_id
            self.calibration_size=(message.width,message.height)

        def image(self,message):
            payload={'stamp_sec':message.header.stamp.sec,'stamp_nanosec':message.header.stamp.nanosec,
                     'frame':message.header.frame_id,'models':{}}
            try:
                if (self.matrix is None or message.header.frame_id!=self.calibration_frame or
                        (message.width,message.height)!=self.calibration_size):
                    raise ValueError('相机内参/图像尺寸或坐标系尚未匹配')
                rows=np.frombuffer(message.data,dtype=np.uint8).reshape(message.height,message.step)
                if message.encoding.lower() in ('mono8','8uc1'):
                    image=rows[:,:message.width].copy()
                elif message.encoding.lower() in ('rgb8','bgr8'):
                    image=rows[:,:message.width*3].reshape(message.height,message.width,3).copy()
                    if message.encoding.lower()=='rgb8':
                        image=cv2.cvtColor(image,cv2.COLOR_RGB2BGR)
                else:
                    raise ValueError('海康驱动需发布mono8、rgb8或bgr8的ROS图像')
                gray=image if image.ndim==2 else cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
                observations=detect_workpiece_observations(self.detector,gray,ignore_top_rows)
                payload['marker_locations']=[registry.lookup(item['marker_id'],item['aruco_dictionary'])
                                             for item in observations]
                for name,model in models.items():
                    try:
                        result=solve_model(observations,model,self.matrix,
                            self.distortion,xyzrpy_matrix(camera['base_from_camera_xyzrpy']),config['docking'],cv2)
                        result['image_stamp_ns']=message.header.stamp.sec*1000000000+message.header.stamp.nanosec
                        result['optical_frame']=message.header.frame_id
                        result['model_token']=model_token(model)
                        payload['models'][name]=result
                    except (ValueError,cv2.error) as exc:
                        payload['models'][name]={'reason':str(exc)}
            except (ValueError,cv2.error) as exc:
                payload['reason']=str(exc)
            # Empty/invalid observations explicitly clear the controller's last model pose.
            self.pub.publish(String(data=json.dumps(payload)))

    rclpy.init()
    node=None
    try:
        node=QrNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',required=True)
    run(parser.parse_args().config)
