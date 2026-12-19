"""Generate a random GNM head with OpenXR shape keys and write a GLB."""

import argparse
import json
from pathlib import Path
import struct

import numpy as np


_ETHNICITIES = (
    'middle_eastern',
    'asian',
    'white',
    'black',
)
_ARRAY_BUFFER = 34962
_ELEMENT_ARRAY_BUFFER = 34963
_GLB_JSON_CHUNK = 0x4E4F534A
_GLB_BIN_CHUNK = 0x004E4942


def _compute_vertex_normals(
    vertices: np.ndarray,
    triangles: np.ndarray,
) -> np.ndarray:
  face_vertices = vertices[triangles]
  face_normals = np.cross(
      face_vertices[:, 1] - face_vertices[:, 0],
      face_vertices[:, 2] - face_vertices[:, 0],
  )
  normals = np.zeros_like(vertices, dtype=np.float32)
  np.add.at(normals, triangles[:, 0], face_normals)
  np.add.at(normals, triangles[:, 1], face_normals)
  np.add.at(normals, triangles[:, 2], face_normals)
  lengths = np.linalg.norm(normals, axis=1, keepdims=True)
  np.divide(normals, lengths, out=normals, where=lengths > 1e-12)
  return normals


def _validate_mesh_data(
    vertices: np.ndarray,
    triangles: np.ndarray,
    shape_key_names: tuple[str, ...],
    shape_key_vertices: np.ndarray,
    joint_positions: np.ndarray,
    joint_parent_indices: np.ndarray,
    joint_names: tuple[str, ...],
    skinning_weights: np.ndarray,
) -> None:
  vertex_count = len(vertices)
  joint_count = len(joint_names)
  if vertices.shape != (vertex_count, 3) or vertex_count == 0:
    raise ValueError('vertices must be a non-empty array with shape (V, 3).')
  if triangles.ndim != 2 or triangles.shape[1] != 3 or len(triangles) == 0:
    raise ValueError('triangles must be a non-empty array with shape (T, 3).')
  if np.any(triangles < 0) or np.any(triangles >= vertex_count):
    raise ValueError('Triangle indices are outside the vertex array.')
  if shape_key_vertices.shape != (len(shape_key_names), vertex_count, 3):
    raise ValueError('Shape-key vertices must have shape (K, V, 3).')
  if not shape_key_names or any(not name for name in shape_key_names):
    raise ValueError('Shape-key names must be non-empty.')
  if len(set(shape_key_names)) != len(shape_key_names):
    raise ValueError('Shape-key names must be unique.')
  if joint_positions.shape != (joint_count, 3) or joint_count == 0:
    raise ValueError('Joint positions must have shape (J, 3).')
  if joint_parent_indices.shape != (joint_count,):
    raise ValueError('Joint parent indices must have shape (J,).')
  if len(set(joint_names)) != joint_count or any(
      not name for name in joint_names
  ):
    raise ValueError('Joint names must be non-empty and unique.')
  if skinning_weights.shape != (joint_count, vertex_count):
    raise ValueError('Skinning weights must have shape (J, V).')
  if joint_count > 65536:
    raise ValueError('GLB skin joint indices support at most 65536 joints.')
  if not all(
      np.isfinite(array).all()
      for array in (
          vertices,
          shape_key_vertices,
          joint_positions,
          skinning_weights,
      )
  ):
    raise ValueError('Mesh data must contain only finite numbers.')
  if np.any(skinning_weights < 0):
    raise ValueError('Skinning weights cannot be negative.')
  if np.any(np.sum(skinning_weights, axis=0) <= 0):
    raise ValueError('Every mesh vertex must have at least one joint weight.')

  roots = np.flatnonzero(joint_parent_indices == -1)
  if len(roots) != 1:
    raise ValueError('The armature must have exactly one root joint.')
  for index, parent_index in enumerate(joint_parent_indices):
    if parent_index < -1 or parent_index >= joint_count or parent_index == index:
      raise ValueError(f'Invalid parent joint index {parent_index}.')

  for index in range(joint_count):
    visited = set()
    current = index
    while joint_parent_indices[current] != -1:
      if current in visited:
        raise ValueError('The armature joint hierarchy contains a cycle.')
      visited.add(current)
      current = int(joint_parent_indices[current])


def _add_accessor(
    binary: bytearray,
    buffer_views: list[dict],
    accessors: list[dict],
    values: np.ndarray,
    *,
    component_type: int,
    accessor_type: str,
    target: int | None = None,
    include_bounds: bool = False,
) -> int:
  while len(binary) % 4:
    binary.append(0)
  array = np.ascontiguousarray(values)
  offset = len(binary)
  data = array.tobytes()
  binary.extend(data)

  buffer_view = {
      'buffer': 0,
      'byteOffset': offset,
      'byteLength': len(data),
  }
  if target is not None:
    buffer_view['target'] = target
  buffer_views.append(buffer_view)

  accessor = {
      'bufferView': len(buffer_views) - 1,
      'componentType': component_type,
      'count': len(array),
      'type': accessor_type,
  }
  if include_bounds:
    accessor['min'] = np.asarray(np.min(array, axis=0)).reshape(-1).tolist()
    accessor['max'] = np.asarray(np.max(array, axis=0)).reshape(-1).tolist()
  accessors.append(accessor)
  return len(accessors) - 1


def _joint_influences(
    skinning_weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
  per_vertex = skinning_weights.T
  order = np.argsort(per_vertex, axis=1)[:, ::-1]
  ordered_weights = np.take_along_axis(per_vertex, order, axis=1)
  ordered_weights[ordered_weights < 1e-8] = 0.0
  totals = ordered_weights.sum(axis=1, keepdims=True)
  if np.any(totals <= 0):
    raise ValueError('Every vertex needs at least one positive skinning weight.')
  ordered_weights /= totals

  influence_width = max(
      4,
      ((int(np.max(np.count_nonzero(ordered_weights, axis=1))) + 3) // 4) * 4,
  )
  if influence_width > ordered_weights.shape[1]:
    padding = influence_width - ordered_weights.shape[1]
    order = np.pad(order, ((0, 0), (0, padding)))
    ordered_weights = np.pad(ordered_weights, ((0, 0), (0, padding)))
  return order, ordered_weights


def _write_glb(
    output_path: Path,
    *,
    vertices: np.ndarray,
    triangles: np.ndarray,
    shape_key_names: tuple[str, ...],
    shape_key_vertices: np.ndarray,
    joint_positions: np.ndarray,
    joint_parent_indices: np.ndarray,
    joint_names: tuple[str, ...],
    skinning_weights: np.ndarray,
) -> None:
  vertices = np.asarray(vertices, dtype=np.float32)
  triangles = np.asarray(triangles, dtype=np.int64)
  shape_key_vertices = np.asarray(shape_key_vertices, dtype=np.float32)
  joint_positions = np.asarray(joint_positions, dtype=np.float32)
  joint_parent_indices = np.asarray(joint_parent_indices, dtype=np.int64)
  skinning_weights = np.asarray(skinning_weights, dtype=np.float32)
  _validate_mesh_data(
      vertices,
      triangles,
      shape_key_names,
      shape_key_vertices,
      joint_positions,
      joint_parent_indices,
      joint_names,
      skinning_weights,
  )

  binary = bytearray()
  buffer_views: list[dict] = []
  accessors: list[dict] = []

  positions_accessor = _add_accessor(
      binary,
      buffer_views,
      accessors,
      vertices,
      component_type=5126,
      accessor_type='VEC3',
      target=_ARRAY_BUFFER,
      include_bounds=True,
  )
  normals_accessor = _add_accessor(
      binary,
      buffer_views,
      accessors,
      _compute_vertex_normals(vertices, triangles),
      component_type=5126,
      accessor_type='VEC3',
      target=_ARRAY_BUFFER,
  )
  indices_accessor = _add_accessor(
      binary,
      buffer_views,
      accessors,
      triangles.reshape(-1).astype('<u4'),
      component_type=5125,
      accessor_type='SCALAR',
      target=_ELEMENT_ARRAY_BUFFER,
      include_bounds=True,
  )

  attributes = {
      'POSITION': positions_accessor,
      'NORMAL': normals_accessor,
  }
  joint_indices, joint_weights = _joint_influences(skinning_weights)
  joint_dtype = '<u1' if len(joint_names) <= 256 else '<u2'
  joint_component_type = 5121 if len(joint_names) <= 256 else 5123
  for set_index in range(joint_indices.shape[1] // 4):
    start = set_index * 4
    end = start + 4
    attributes[f'JOINTS_{set_index}'] = _add_accessor(
        binary,
        buffer_views,
        accessors,
        joint_indices[:, start:end].astype(joint_dtype),
        component_type=joint_component_type,
        accessor_type='VEC4',
        target=_ARRAY_BUFFER,
  )
    attributes[f'WEIGHTS_{set_index}'] = _add_accessor(
        binary,
        buffer_views,
        accessors,
        joint_weights[:, start:end].astype('<f4'),
        component_type=5126,
        accessor_type='VEC4',
        target=_ARRAY_BUFFER,
    )

  morph_targets = []
  for target_vertices in shape_key_vertices:
    delta = target_vertices - vertices
    morph_targets.append({
        'POSITION': _add_accessor(
            binary,
            buffer_views,
            accessors,
            delta,
            component_type=5126,
            accessor_type='VEC3',
            target=_ARRAY_BUFFER,
            include_bounds=True,
        )
    })

  inverse_bind_matrices = np.tile(np.eye(4, dtype=np.float32), (
      len(joint_names),
      1,
      1,
  ))
  inverse_bind_matrices[:, :3, 3] = -joint_positions
  inverse_bind_matrices = inverse_bind_matrices.transpose(0, 2, 1).reshape(
      len(joint_names), 16
  )
  inverse_bind_accessor = _add_accessor(
      binary,
      buffer_views,
      accessors,
      inverse_bind_matrices.astype('<f4'),
      component_type=5126,
      accessor_type='MAT4',
  )

  bone_node_indices = [index + 1 for index in range(len(joint_names))]
  child_indices = [[] for _ in joint_names]
  for joint_index, parent_index in enumerate(joint_parent_indices):
    if parent_index >= 0:
      child_indices[int(parent_index)].append(bone_node_indices[joint_index])

  nodes = [{
      'name': 'GNMHead',
      'mesh': 0,
      'skin': 0,
  }]
  for index, name in enumerate(joint_names):
    parent_index = int(joint_parent_indices[index])
    local_position = (
        joint_positions[index]
        if parent_index == -1
        else joint_positions[index] - joint_positions[parent_index]
    )
    node = {
        'name': name,
        'translation': local_position.tolist(),
  }
    if child_indices[index]:
      node['children'] = child_indices[index]
    nodes.append(node)

  root_index = int(np.flatnonzero(joint_parent_indices == -1)[0])
  material_index = 0
  document = {
      'asset': {'version': '2.0', 'generator': 'GNM Head GLB exporter'},
      'scene': 0,
      'scenes': [{
          'nodes': [0, bone_node_indices[root_index]],
      }],
      'nodes': nodes,
      'meshes': [{
          'name': 'GNMHeadMesh',
          'weights': [0.0] * len(shape_key_names),
          'extras': {'targetNames': list(shape_key_names)},
          'primitives': [{
              'attributes': attributes,
              'indices': indices_accessor,
              'material': material_index,
              'mode': 4,
              'targets': morph_targets,
          }],
      }],
      'skins': [{
          'inverseBindMatrices': inverse_bind_accessor,
          'joints': bone_node_indices,
          'skeleton': bone_node_indices[root_index],
      }],
      'materials': [{
          'name': 'GNM neutral',
          'pbrMetallicRoughness': {
              'baseColorFactor': [0.72, 0.56, 0.48, 1.0],
              'metallicFactor': 0.0,
              'roughnessFactor': 0.8,
          },
      }],
      'accessors': accessors,
      'bufferViews': buffer_views,
      'buffers': [{'byteLength': len(binary)}],
  }

  json_chunk = json.dumps(
      document,
      separators=(',', ':'),
      ensure_ascii=False,
      allow_nan=False,
  ).encode('utf-8')
  json_chunk += b' ' * ((-len(json_chunk)) % 4)
  binary_chunk = bytes(binary)
  binary_chunk += b'\x00' * ((-len(binary_chunk)) % 4)
  total_length = 12 + 8 + len(json_chunk) + 8 + len(binary_chunk)

  output_path.parent.mkdir(parents=True, exist_ok=True)
  with output_path.open('wb') as output_file:
    output_file.write(struct.pack('<4sII', b'glTF', 2, total_length))
    output_file.write(struct.pack('<II', len(json_chunk), _GLB_JSON_CHUNK))
    output_file.write(json_chunk)
    output_file.write(struct.pack('<II', len(binary_chunk), _GLB_BIN_CHUNK))
    output_file.write(binary_chunk)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
  parser = argparse.ArgumentParser(
      description=(
          'Generate a random GNM Head with 68 OpenXR-named shape keys, a '
          'skinned armature, and export it as a GLB without Blender.'
      )
  )
  parser.add_argument(
      '--output',
      type=Path,
      default=Path('gnm_random_head.glb'),
      help='Output GLB path (default: gnm_random_head.glb).',
  )
  parser.add_argument(
      '--gender',
      choices=('female', 'male'),
      default='female',
      help='Identity sampler gender class (default: female).',
  )
  parser.add_argument(
      '--ethnicity',
      choices=_ETHNICITIES,
      default='white',
      help='Identity sampler ethnicity class (default: white).',
  )
  parser.add_argument(
      '--seed',
      type=int,
      help='Optional random seed for a reproducible identity.',
  )
  return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
  args = _parse_args(argv)
  if args.output.suffix.lower() != '.glb':
    raise ValueError(f'Output path must end in .glb: {args.output}')

  from gnm import gnm_specs
  from gnm.shape import gnm_numpy
  from gnm.shape import semantic_sampler
  from gnm.shape.conversion.openxr import openxr_conversion

  version = gnm_specs.GNMMajorVersion.V4
  print('Loading GNM Head v4 and OpenXR Head models...')
  head = gnm_numpy.GNM.from_remote(
      version=version,
      variant=gnm_numpy.GNMVariant.HEAD,
  )
  openxr_head = gnm_numpy.GNM.from_remote(
      version=version,
      variant=gnm_numpy.GNMVariant.OPENXR_HEAD,
  )
  if openxr_head.expression_dim != 68:
    raise ValueError(
        'Expected the GNM OpenXR Head model to have 68 expression channels, '
        f'got {openxr_head.expression_dim}.'
    )

  shape_key_names = tuple(openxr_head.expression_names)
  if len(set(shape_key_names)) != len(shape_key_names):
    raise ValueError('OpenXR expression names must be unique.')

  rng = np.random.default_rng(args.seed)
  identity = semantic_sampler.IdentitySampler().sample_identity(
      semantic_sampler.Gender[args.gender.upper()],
      semantic_sampler.Ethnicity[args.ethnicity.upper()],
      rng=rng,
  )[0]
  if identity.shape != (head.identity_dim,):
    raise ValueError(
        'The semantic identity sampler output does not match the GNM Head '
        f'identity dimension: expected {head.identity_dim}, got '
        f'{identity.shape}.'
    )

  print('Mapping OpenXR channels to GNM Head expressions...')
  conversion = openxr_conversion.OpenXRConversion.from_remote(
      version=version,
      pca_gnm=head,
      openxr_gnm=openxr_head,
  )
  head_expressions = conversion.openxr_to_pca(
      np.eye(openxr_head.expression_dim, dtype=np.float32)
  )
  identities = np.repeat(identity[None, :], len(shape_key_names), axis=0)

  vertices = np.asarray(head(identity=identity), dtype=np.float32)
  shape_key_vertices = np.asarray(
      head(identity=identities, expression=head_expressions),
      dtype=np.float32,
  )
  joint_positions = np.asarray(
      head.joint_positions_bind_pose(identity[None, :])[0],
      dtype=np.float32,
  )
  output_path = args.output.resolve()
  _write_glb(
      output_path,
      vertices=vertices,
      triangles=np.asarray(head.triangles),
      shape_key_names=shape_key_names,
      shape_key_vertices=shape_key_vertices,
      joint_positions=joint_positions,
      joint_parent_indices=np.asarray(head.joint_parent_indices),
      joint_names=tuple(head.joint_names),
      skinning_weights=np.asarray(head.skinning_weights),
  )
  print(
      f'Saved GLB with {len(vertices)} vertices, {len(shape_key_names)} '
      f'shape keys, and {len(joint_positions)} joints: {output_path}'
  )


if __name__ == '__main__':
  main()
