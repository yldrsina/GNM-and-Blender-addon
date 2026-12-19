"""Tests for the native GLB writer."""

import json
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

import generate_gnm_head_glb


class GlbWriterTest(unittest.TestCase):

  def test_identity_predictions_use_median(self):
    predictions = np.asarray([
        [0.0, 2.0],
        [0.2, 3.0],
        [99.0, 4.0],
    ], dtype=np.float32)

    identity = generate_gnm_head_glb._aggregate_identity_predictions(
        predictions
    )

    np.testing.assert_allclose(identity, [0.2, 3.0])

  def test_writes_morph_target_and_skinned_armature(self):
    vertices = np.asarray([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ], dtype=np.float32)
    target_vertices = vertices.copy()
    target_vertices[2, 2] = 0.5

    with tempfile.TemporaryDirectory() as temporary_dir:
      output_path = Path(temporary_dir) / 'test.glb'
      generate_gnm_head_glb._write_glb(
          output_path,
          vertices=vertices,
          triangles=np.asarray([[0, 1, 2]], dtype=np.int32),
          shape_key_names=('jaw_drop',),
          shape_key_vertices=target_vertices[None],
          joint_positions=np.asarray([
              [0.0, 0.0, 0.0],
              [0.0, 0.5, 0.0],
          ], dtype=np.float32),
          joint_parent_indices=np.asarray([-1, 0], dtype=np.int32),
          joint_names=('root', 'head'),
          skinning_weights=np.asarray([
              [1.0, 0.5, 0.0],
              [0.0, 0.5, 1.0],
          ], dtype=np.float32),
      )

      data = output_path.read_bytes()

    magic, version, total_length = struct.unpack_from('<4sII', data)
    self.assertEqual(magic, b'glTF')
    self.assertEqual(version, 2)
    self.assertEqual(total_length, len(data))

    json_length, json_type = struct.unpack_from('<II', data, 12)
    self.assertEqual(json_type, generate_gnm_head_glb._GLB_JSON_CHUNK)
    document = json.loads(data[20 : 20 + json_length].decode('utf-8'))
    primitive = document['meshes'][0]['primitives'][0]
    self.assertEqual(document['meshes'][0]['extras']['targetNames'], [
        'jaw_drop',
    ])
    self.assertEqual(len(primitive['targets']), 1)
    self.assertIn('JOINTS_0', primitive['attributes'])
    self.assertIn('WEIGHTS_0', primitive['attributes'])
    self.assertEqual(len(document['skins'][0]['joints']), 2)
    for accessor in document['accessors']:
      if 'min' in accessor:
        self.assertIsInstance(accessor['min'], list)
      if 'max' in accessor:
        self.assertIsInstance(accessor['max'], list)

    binary_header_offset = 20 + json_length
    binary_length, binary_type = struct.unpack_from(
        '<II', data, binary_header_offset
    )
    self.assertEqual(binary_type, generate_gnm_head_glb._GLB_BIN_CHUNK)
    binary_start = binary_header_offset + 8
    self.assertGreater(binary_length, 0)

    target_accessor = primitive['targets'][0]['POSITION']
    target_view = document['bufferViews'][
        document['accessors'][target_accessor]['bufferView']
    ]
    target_start = binary_start + target_view.get('byteOffset', 0)
    target_delta = np.frombuffer(
        data,
        dtype='<f4',
        count=9,
        offset=target_start,
    ).reshape(3, 3)
    np.testing.assert_allclose(target_delta[2], [0.0, 0.0, 0.5])

  def test_rejects_joint_hierarchy_without_root(self):
    vertices = np.asarray([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ], dtype=np.float32)
    with self.assertRaisesRegex(ValueError, 'exactly one root'):
      generate_gnm_head_glb._write_glb(
          Path('unused.glb'),
          vertices=vertices,
          triangles=np.asarray([[0, 1, 2]], dtype=np.int32),
          shape_key_names=('jaw_drop',),
          shape_key_vertices=vertices[None],
          joint_positions=np.zeros((2, 3), dtype=np.float32),
          joint_parent_indices=np.asarray([1, 0], dtype=np.int32),
          joint_names=('joint_a', 'joint_b'),
          skinning_weights=np.full((2, 3), 0.5, dtype=np.float32),
      )


if __name__ == '__main__':
  unittest.main()
