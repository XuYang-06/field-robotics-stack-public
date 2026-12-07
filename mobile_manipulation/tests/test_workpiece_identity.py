"""Pickup-time identity memory using synthetic target-selected detections."""
import unittest
from integration_core.workpiece_identity import WorkpieceIdentityRegistry


def marker(marker_id, x=50, y=50, dictionary='DICT_4X4_50'):
    return dict(marker_id=marker_id, aruco_dictionary=dictionary,
                corners=[[x-5,y-5],[x+5,y-5],[x+5,y+5],[x-5,y+5]])


class TestWorkpieceIdentity(unittest.TestCase):
    def registry(self):
        return WorkpieceIdentityRegistry(optical_frame='TEST_CAMERA',max_observation_age_s=.25)

    def observe(self, registry, markers, stamp=1000000000, **changes):
        values=dict(image_stamp_ns=stamp,image_now_ns=stamp+10000000,
            optical_frame='TEST_CAMERA',image_width=540,image_height=720,target_center_x_px=100.)
        values.update(changes)
        return registry.observe_target(markers,**values)

    def confirmed_pair(self):
        registry=self.registry()
        registry.begin_pickup(1)
        self.observe(registry,[marker(0,40),marker(5,150),marker(12,60)])
        registry.confirm_pickup()
        registry.begin_pickup(2)
        self.observe(registry,[marker(7,40),marker(23,150),marker(31,60)],stamp=2000000000)
        registry.confirm_pickup()
        return registry

    def test_pickup_order_and_confirmed_ids_are_not_preassigned(self):
        registry=self.confirmed_pair()
        self.assertEqual([record.marker_id for record in registry.records(1)],[0,5,12])
        self.assertEqual([record.marker_id for record in registry.records(2)],[7,23,31])
        self.assertEqual(registry.owner(0),1)
        self.assertEqual(registry.owner(31),2)

    def test_id_memory_not_published_as_success_before_actual_pickup_confirmation(self):
        registry=self.registry()
        registry.begin_pickup(1)
        self.observe(registry,[marker(3)])
        self.assertIsNone(registry.owner(3))
        self.assertEqual(registry.records(1),())
        registry.discard_pending()
        self.assertIsNone(registry.owner(3))
        with self.assertRaises(ValueError):registry.confirm_pickup()

    def test_record_image_side_relative_to_target_not_image_middle(self):
        registry=self.registry();registry.begin_pickup(1)
        records=self.observe(registry,[marker(1,50),marker(2,150),marker(3,100)])
        self.assertEqual([item.image_side for item in records],['left','right','center'])
        registry.confirm_pickup()
        self.assertEqual(registry.records(1)[1].target_center_x_px,100.)

    def test_partial_views_accumulate_many_ids_for_same_target(self):
        registry=self.registry();registry.begin_pickup(1)
        self.observe(registry,[marker(1)])
        records=self.observe(registry,[marker(2),marker(3),marker(4)],stamp=1100000000)
        self.assertEqual(len(records),4)
        registry.confirm_pickup()
        self.assertEqual(registry.owner(4),1)

    def test_image_side_can_change_without_changing_stored_ownership(self):
        registry=self.confirmed_pair()
        # First object's marker moves to the right in the new camera view.
        result=registry.partition_visible([marker(0,450),marker(31,30)])
        self.assertEqual(result['by_workpiece'][1][0]['marker_id'],0)
        self.assertEqual(result['by_workpiece'][2][0]['marker_id'],31)
        self.assertEqual(registry.records(1)[0].image_side,'left')

    def test_unknown_ids_and_field_dictionary_are_not_invented_as_owners(self):
        registry=self.confirmed_pair()
        result=registry.partition_visible([marker(0),marker(9),marker(7,dictionary='DICT_5X5_250')])
        self.assertEqual([value['marker_id'] for value in result['unknown']],[9])
        self.assertEqual(len(result['ignored']),1)
        self.assertIsNone(registry.owner(7,aruco_dictionary='DICT_5X5_250'))

    def test_other_object_id_conflict_rejects_entire_frame_atomically(self):
        registry=self.registry();registry.begin_pickup(1)
        self.observe(registry,[marker(1)]);registry.confirm_pickup()
        registry.begin_pickup(2)
        with self.assertRaisesRegex(ValueError,'另一个'):
            self.observe(registry,[marker(8),marker(1)])
        with self.assertRaisesRegex(ValueError,'尚无'):registry.confirm_pickup()
        self.observe(registry,[marker(9)])
        registry.confirm_pickup()
        self.assertIsNone(registry.owner(8))
        self.assertEqual(registry.owner(9),2)

    def test_duplicates_invalid_ids_and_field_codes_rejected_on_learning(self):
        for markers in ([marker(1),marker(1)],[marker(-1)],[marker(32)],
                        [marker(True)],[marker(4,dictionary='DICT_5X5_250')]):
            registry=self.registry();registry.begin_pickup(1)
            with self.assertRaises(ValueError):self.observe(registry,markers)
            with self.assertRaises(ValueError):registry.confirm_pickup()

    def test_stale_future_wrong_frame_and_bad_corners_do_not_register(self):
        for changes in (dict(image_now_ns=2000000000),dict(image_now_ns=900000000),
                        dict(optical_frame='OTHER'),dict(target_center_x_px=float('nan'))):
            registry=self.registry();registry.begin_pickup(1)
            with self.assertRaises(ValueError):self.observe(registry,[marker(3)],**changes)
        registry=self.registry();registry.begin_pickup(1)
        for corners in ([[0,0]]*4,[[float('nan'),0]]*4,[[600,1],[610,1],[610,10],[600,10]]):
            with self.assertRaises(ValueError):self.observe(registry,[dict(marker(3),corners=corners)])

    def test_duplicate_frame_cannot_expand_identity_memory(self):
        registry=self.registry();registry.begin_pickup(1)
        self.observe(registry,[marker(1)])
        with self.assertRaisesRegex(ValueError,'重复'):self.observe(registry,[marker(2)])
        registry.confirm_pickup()
        self.assertIsNone(registry.owner(2))

    def test_cannot_overwrite_first_object_or_automatically_start_third(self):
        registry=self.confirmed_pair()
        for index in (1,2,3,True):
            with self.assertRaises(ValueError):registry.begin_pickup(index)




if __name__=='__main__':
    unittest.main(verbosity=2)
