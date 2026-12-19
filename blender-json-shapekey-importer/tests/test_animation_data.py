"""Tests for JSON shape-key animation preparation."""

import unittest
from pathlib import Path
import sys

sys.path.insert(
    0,
    str(
        Path(__file__).resolve().parents[1]
        / 'gnm_json_shapekey_importer'
    ),
)
import animation_data


class PrepareShapeKeyAnimationTest(unittest.TestCase):

  def test_matches_pascal_and_snake_case_and_uses_timestamps(self) -> None:
    payload = {
        'format': 'gnm_openxr_animation',
        'format_version': 1,
        'fps': 30.0,
        'frames': [
            {
                'frame_index': 0,
                'timestamp_seconds': 0.0,
                'tracked': True,
                'openxr_weights': {
                    'nose_wrinkler_r': 0.25,
                    'JawDrop': 0.5,
                    'not_in_rig': 0.9,
                },
            },
            {
                'frame_index': 1,
                'timestamp_seconds': 1 / 30,
                'tracked': True,
                'openxr_weights': {
                    'NoseWrinklerR': 0.75,
                    'JawDrop': 0.1,
                    'not_in_rig': 0.0,
                },
            },
        ],
    }

    keyframes, unmatched, last_frame = (
        animation_data.prepare_shape_key_animation(
            payload,
            ('Basis', 'NoseWrinklerR', 'JawDrop'),
            start_frame=1,
            timeline_fps=30.0,
        )
    )

    self.assertEqual(
        keyframes,
        {
            'NoseWrinklerR': [(1.0, 0.25), (2.0, 0.75)],
            'JawDrop': [(1.0, 0.5), (2.0, 0.1)],
        },
    )
    self.assertEqual(unmatched, ('not_in_rig',))
    self.assertEqual(last_frame, 2.0)

  def test_untracked_frames_skipped_and_missing_weights_zero(self) -> None:
    payload = {
        'format': 'gnm_openxr_animation',
        'format_version': 1,
        'fps': 25.0,
        'frames': [
            {
                'frame_index': 0,
                'tracked': True,
                'openxr_weights': {'JawDrop': 0.4},
            },
            {
                'frame_index': 1,
                'tracked': False,
                'openxr_weights': None,
            },
            {
                'frame_index': 2,
                'tracked': True,
                'openxr_weights': {},
            },
        ],
    }

    keyframes, _, _ = animation_data.prepare_shape_key_animation(
        payload,
        ('JawDrop',),
        start_frame=3,
        timeline_fps=25.0,
    )

    self.assertEqual(keyframes['JawDrop'], [(3.0, 0.4), (5.0, 0.0)])

  def test_rejects_out_of_range_weights(self) -> None:
    payload = {
        'format': 'gnm_openxr_animation',
        'format_version': 1,
        'fps': 30.0,
        'frames': [
            {'tracked': True, 'openxr_weights': {'JawDrop': 1.1}},
        ],
    }

    with self.assertRaisesRegex(ValueError, r'\[0, 1\]'):
      animation_data.prepare_shape_key_animation(
          payload,
          ('JawDrop',),
          start_frame=1,
          timeline_fps=30.0,
      )

  def test_rejects_ambiguous_shape_key_names(self) -> None:
    payload = {
        'format': 'gnm_openxr_animation',
        'format_version': 1,
        'fps': 30.0,
        'frames': [
            {'tracked': True, 'openxr_weights': {'jaw_drop': 0.5}},
        ],
    }

    with self.assertRaisesRegex(ValueError, 'multiple selected shape keys'):
      animation_data.prepare_shape_key_animation(
          payload,
          ('JawDrop', 'jaw_drop'),
          start_frame=1,
          timeline_fps=30.0,
      )

  def test_maps_gnm_joint_rotations_to_bones(self) -> None:
    payload = {
        'format': 'gnm_openxr_animation',
        'format_version': 1,
        'gnm_version': 'v4',
        'fps': 30.0,
        'joint_names': ['neck', 'head', 'left_eye', 'right_eye'],
        'frames': [
            {
                'frame_index': 0,
                'timestamp_seconds': 0.0,
                'tracked': True,
                'joint_rotations_axis_angle_radians': [
                    [0.1, 0.2, 0.3],
                    [0.4, 0.5, 0.6],
                    [0.7, 0.8, 0.9],
                    [1.0, 1.1, 1.2],
                ],
            },
            {
                'frame_index': 1,
                'tracked': False,
                'joint_rotations_axis_angle_radians': None,
            },
            {
                'frame_index': 2,
                'timestamp_seconds': 2 / 30,
                'tracked': True,
                'joint_rotations_axis_angle_radians': [
                    [0.2, 0.3, 0.4],
                    [0.5, 0.6, 0.7],
                    [0.8, 0.9, 1.0],
                    [1.1, 1.2, 1.3],
                ],
            },
        ],
    }

    keyframes, unmatched, last_frame = (
        animation_data.prepare_joint_rotation_animation(
            payload,
            ('Neck', 'Head', 'LeftEye', 'right_eye'),
            start_frame=1,
            timeline_fps=30.0,
        )
    )

    self.assertEqual(
        keyframes['Neck'],
        [(1.0, (0.1, 0.2, 0.3)), (3.0, (0.2, 0.3, 0.4))],
    )
    self.assertEqual(keyframes['LeftEye'][0], (1.0, (0.7, 0.8, 0.9)))
    self.assertEqual(unmatched, ())
    self.assertEqual(last_frame, 3.0)

  def test_maps_gnm_joint_names_to_openxr_avatar_bones(self) -> None:
    payload = {
        'format': 'gnm_openxr_animation',
        'format_version': 1,
        'gnm_version': 'v4',
        'fps': 30.0,
        'joint_names': ['neck', 'head', 'left_eye', 'right_eye'],
        'frames': [
            {
                'tracked': True,
                'joint_rotations_axis_angle_radians': [
                    [0.1, 0.0, 0.0],
                    [0.2, 0.0, 0.0],
                    [0.3, 0.0, 0.0],
                    [0.4, 0.0, 0.0],
                ],
            },
        ],
    }

    keyframes, unmatched, _ = (
        animation_data.prepare_joint_rotation_animation(
            payload,
            (
                'cn_neckBase_jnt',
                'cn_neckMid_jnt',
                'cn_head_jnt',
                'lf_eye_jnt',
                'rt_eye_jnt',
                'avatar_root',
            ),
            start_frame=1,
            timeline_fps=30.0,
        )
    )

    self.assertEqual(
        set(keyframes),
        {'cn_neckMid_jnt', 'cn_head_jnt', 'lf_eye_jnt', 'rt_eye_jnt'},
    )
    self.assertEqual(keyframes['cn_neckMid_jnt'], [(1.0, (0.1, 0.0, 0.0))])
    self.assertEqual(unmatched, ())

  def test_rejects_non_bone_aligned_joint_rotations(self) -> None:
    payload = {
        'format': 'gnm_openxr_animation',
        'format_version': 1,
        'fps': 30.0,
        'joint_rotation_frame': 'world_aligned',
        'joint_names': ['head'],
        'frames': [],
    }

    with self.assertRaisesRegex(ValueError, 'bone-aligned'):
      animation_data.prepare_joint_rotation_animation(
          payload,
          ('head',),
          start_frame=1,
          timeline_fps=30.0,
      )

  def test_rejects_joint_rotation_count_mismatch(self) -> None:
    payload = {
        'format': 'gnm_openxr_animation',
        'format_version': 1,
        'gnm_version': 'v4',
        'fps': 30.0,
        'joint_names': ['head', 'left_eye'],
        'frames': [
            {
                'tracked': True,
                'joint_rotations_axis_angle_radians': [[0.0, 0.0, 0.0]],
            },
        ],
    }

    with self.assertRaisesRegex(ValueError, 'one axis-angle vector'):
      animation_data.prepare_joint_rotation_animation(
          payload,
          ('head', 'left_eye'),
          start_frame=1,
          timeline_fps=30.0,
      )

  def test_one_euro_reduces_scalar_and_vector_jitter(self) -> None:
    channels = {
        'weight': [
            (1.0, 0.0),
            (2.0, 1.0),
            (3.0, 0.0),
        ],
        'rotation': [
            (1.0, (0.0, 0.0, 0.0)),
            (2.0, (0.0, 0.0, 3.0)),
            (3.0, (0.0, 0.0, 0.0)),
        ],
    }
    smoothed = animation_data.smooth_keyframe_channels(
        channels,
        algorithm='ONE_EURO',
        strength=0.15,
        source_fps=30.0,
        timeline_fps=30.0,
    )
    stronger_smoothing = animation_data.smooth_keyframe_channels(
        channels,
        algorithm='ONE_EURO',
        strength=0.8,
        source_fps=30.0,
        timeline_fps=30.0,
    )

    self.assertEqual(smoothed['weight'][0], channels['weight'][0])
    self.assertGreater(smoothed['weight'][1][1], 0.0)
    self.assertLess(smoothed['weight'][1][1], 1.0)
    self.assertLess(
        stronger_smoothing['weight'][1][1], smoothed['weight'][1][1]
    )
    self.assertGreater(smoothed['rotation'][1][1][2], 0.0)
    self.assertLess(smoothed['rotation'][1][1][2], 3.0)

  def test_savitzky_golay_preserves_frames_and_reduces_peak(self) -> None:
    source = {
        'weight': [
            (1.0, 0.0),
            (2.0, 0.0),
            (3.0, 1.0),
            (4.0, 0.0),
            (5.0, 0.0),
        ],
        'rotation': [
            (1.0, (0.0, 0.0, 0.0)),
            (2.0, (0.0, 0.0, 0.0)),
            (3.0, (0.0, 0.0, 3.0)),
            (4.0, (0.0, 0.0, 0.0)),
            (5.0, (0.0, 0.0, 0.0)),
        ],
    }
    smoothed = animation_data.smooth_keyframe_channels(
        source,
        algorithm='SAVITZKY_GOLAY',
        strength=1.0,
        source_fps=30.0,
        timeline_fps=30.0,
    )

    self.assertEqual(
        [frame for frame, _ in smoothed['weight']],
        [frame for frame, _ in source['weight']],
    )
    self.assertGreater(smoothed['weight'][2][1], 0.0)
    self.assertLess(smoothed['weight'][2][1], 1.0)
    self.assertTrue(
        all(0.0 <= value <= 1.0 for _, value in smoothed['weight'])
    )
    self.assertLess(smoothed['rotation'][2][1][2], 3.0)

  def test_none_smoothing_preserves_input_channels(self) -> None:
    channels = {'weight': [(1.0, 0.2), (2.0, 0.8)]}
    self.assertEqual(
        animation_data.smooth_keyframe_channels(
            channels,
            algorithm='NONE',
            strength=0.5,
            source_fps=30.0,
            timeline_fps=30.0,
        ),
        channels,
    )

  def test_savitzky_golay_does_not_smooth_across_tracking_gaps(self) -> None:
    channels = {
        'weight': [
            *((float(frame), 0.0) for frame in range(5)),
            *((float(frame), 1.0) for frame in range(10, 15)),
        ],
    }

    smoothed = animation_data.smooth_keyframe_channels(
        channels,
        algorithm='SAVITZKY_GOLAY',
        strength=1.0,
        source_fps=30.0,
        timeline_fps=30.0,
    )

    self.assertEqual(
        [value for _, value in smoothed['weight']],
        [0.0] * 5 + [1.0] * 5,
    )

  def test_maps_root_translation_to_blender_axes(self) -> None:
    payload = {
        'format': 'gnm_openxr_animation',
        'format_version': 1,
        'fps': 30.0,
        'frames': [
            {
                'frame_index': 0,
                'timestamp_seconds': 0.0,
                'tracked': True,
                'translation': [0.1, 0.2, 0.3],
            },
            {
                'frame_index': 1,
                'tracked': False,
                'translation': None,
            },
        ],
    }

    keyframes, last_frame = animation_data.prepare_root_translation_animation(
        payload,
        start_frame=2,
        timeline_fps=30.0,
    )

    self.assertEqual(keyframes, [(2.0, (0.1, -0.3, 0.2))])
    self.assertEqual(last_frame, 2.0)


if __name__ == '__main__':
  unittest.main()
