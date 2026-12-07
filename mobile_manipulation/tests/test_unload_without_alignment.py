"""Navigation/standstill unloading without relative workpiece alignment."""
import math
from types import SimpleNamespace
import unittest
from unittest.mock import Mock
from integration_core.workflow import AlternatingWorkflow
from integration_core.motion import Mode
from tests.test_ros_handover_contract import port_method


class TestUnloadWithoutAlignment(unittest.TestCase):
    def workflow(self,trips=None):
        events=[]
        cell=Mock()
        cell.initialize.return_value=SimpleNamespace(ok=True)
        cell.pick.return_value=SimpleNamespace(ok=True)
        for name in ('place','place_stacked'):
            def place(*,vehicle_stationary,label=name):
                self.assertTrue(vehicle_stationary)
                events.append(label)
                return SimpleNamespace(ok=True,next_pick_requested=True)
            getattr(cell,name).side_effect=place
        port=Mock()
        port.cancelled.return_value=False
        port.navigate_and_dock.side_effect=lambda station,check: events.append('navigate_'+station)
        port.notify_unload_arrival.side_effect=lambda:events.append('0x24')
        workflow=AlternatingWorkflow(cell,port,trips=trips)
        return workflow,cell,port,events

    def test_first_normal_second_split_descent_and_stop_after_two(self):
        workflow,cell,port,events=self.workflow()
        self.assertEqual(workflow.run(),2)
        self.assertEqual(events,['navigate_pickup','navigate_dropoff','0x24','place',
                                 'navigate_pickup','navigate_dropoff','0x24','place_stacked'])
        port.remember_first_workpiece.assert_not_called()
        self.assertEqual(cell.pick.call_count,2)
        cell.place_stacked.assert_called_once_with(vehicle_stationary=True)

    def test_requested_first_trip_does_not_start_second(self):
        workflow,cell,port,events=self.workflow(1)
        self.assertEqual(workflow.run(),1)
        cell.place_stacked.assert_not_called()

    def test_trip_limit_cannot_implicitly_start_third_layer(self):
        workflow,cell,port,events=self.workflow(5)
        self.assertEqual(workflow.run(),2)
        self.assertEqual(cell.pick.call_count,2)

    def test_actual_dropoff_navigation_waits_for_stop_without_marker_observations(self):
        def point():
            return SimpleNamespace(header=SimpleNamespace(frame_id='',stamp=SimpleNamespace(sec=1,nanosec=0)),
                                   point=SimpleNamespace(x=0.,y=0.))
        callback=port_method('navigate_and_dock')
        callback.__globals__.update(math=math,PointStamped=point)
        clock=Mock();clock.monotonic.return_value=100.
        callback.__globals__['time']=clock
        node=SimpleNamespace(config={'stations':{'dropoff':dict(docking_method='navigation_only',
            approach_map_xyyaw=[1.,2.,0.])}},tracking='',planner_arrived_token=None,
            pose=(1.,2.,0.),ready=True,odom_received=100.,set_stage=Mock(),guard=Mock(),
            processes=Mock(),goal_pub=Mock(),wait_stationary=Mock(),
            get_clock=lambda:SimpleNamespace(now=lambda:SimpleNamespace(to_msg=lambda:SimpleNamespace(sec=1,nanosec=0))))
        node.goal_pub.publish.side_effect=lambda _:setattr(node,'planner_arrived_token',1000000000)
        check=Mock()
        callback(node,'dropoff',check)
        node.wait_stationary.assert_called_once_with(check)
        self.assertNotIn(Mode.DOCKING,[call.args[1] for call in node.set_stage.call_args_list])
        self.assertEqual(node.set_stage.call_args.args,('SETTLED_DROPOFF',Mode.HOLD))

    def test_actual_marker_callback_ignores_navigation_only_station(self):
        node=SimpleNamespace(station={'docking_method':'navigation_only'})
        port_method('on_markers')(node,SimpleNamespace(data='not a marker observation'))


if __name__=='__main__':
    unittest.main(verbosity=2)
