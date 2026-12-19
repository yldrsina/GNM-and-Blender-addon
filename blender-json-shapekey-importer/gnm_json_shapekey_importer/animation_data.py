"""JSON validation and shape-key channel matching for the Blender add-on."""

from collections.abc import Mapping, Sequence
import json
import math
from pathlib import Path
from typing import Any


_JOINT_BONE_ALIASES: dict[str, tuple[str, ...]] = {
    'neck': ('cnneckmidjnt', 'neckmid', 'neck02'),
    'head': ('cnheadjnt', 'mhead'),
    'lefteye': (
        'lfeyejnt',
        'leye',
        'eyel',
        'eyeballl',
        'leyeball',
    ),
    'righteye': (
        'rteyejnt',
        'reye',
        'eyer',
        'eyeballr',
        'reyeball',
    ),
}


def load_animation_json(filepath: str) -> dict[str, Any]:
  """Loads a supported GNM animation JSON file."""
  with Path(filepath).open(encoding='utf-8') as input_file:
    payload = json.load(input_file)
  if not isinstance(payload, Mapping):
    raise ValueError('Animation JSON root must be an object.')
  if payload.get('format') != 'gnm_openxr_animation':
    raise ValueError('JSON file is not a supported GNM OpenXR animation.')
  version = payload.get('format_version')
  if isinstance(version, bool) or version != 1:
    raise ValueError(f'Unsupported animation JSON format_version: {version!r}.')
  return dict(payload)


def normalize_shape_key_name(name: str) -> str:
  """Normalizes snake_case and PascalCase blendshape names for matching."""
  return ''.join(
      character for character in name.casefold() if character.isalnum()
  )


def _positive_finite_number(value: Any, field: str) -> float:
  if isinstance(value, bool) or not isinstance(value, (int, float)):
    raise ValueError(f'{field} must be a positive finite number.')
  number = float(value)
  if not math.isfinite(number) or number <= 0.0:
    raise ValueError(f'{field} must be a positive finite number.')
  return number


def animation_fps(payload: Mapping[str, Any]) -> float:
  """Returns the validated source frame rate from an animation JSON object."""
  if not isinstance(payload, Mapping):
    raise ValueError('Animation JSON root must be an object.')
  return _positive_finite_number(payload.get('fps'), 'fps')


def smooth_keyframe_channels(
    channels: Mapping[str, Sequence[tuple[float, Any]]],
    *,
    algorithm: str,
    strength: float,
    source_fps: float,
    timeline_fps: float,
) -> dict[str, list[tuple[float, Any]]]:
  """Smooths scalar or vector channels with a selected offline filter."""
  if algorithm not in ('NONE', 'ONE_EURO', 'SAVITZKY_GOLAY'):
    raise ValueError(f'Unsupported smoothing algorithm: {algorithm!r}.')
  if (
      isinstance(strength, bool)
      or not isinstance(strength, (int, float))
      or not math.isfinite(strength)
      or not 0.0 <= strength <= 1.0
  ):
    raise ValueError('smoothing strength must be finite and within [0, 1].')
  source_fps = _positive_finite_number(source_fps, 'source_fps')
  timeline_fps = _positive_finite_number(timeline_fps, 'timeline_fps')

  smoothed_channels = {}
  for channel_name, keyframes in channels.items():
    if not keyframes:
      smoothed_channels[channel_name] = []
      continue

    original_values = [value for _, value in keyframes]
    is_vector = isinstance(original_values[0], (tuple, list))
    vectors: list[tuple[float, ...]] = []
    for value in original_values:
      components = value if isinstance(value, (tuple, list)) else (value,)
      if is_vector != isinstance(value, (tuple, list)):
        raise ValueError(
            f'Channel {channel_name!r} cannot mix scalar and vector values.'
        )
      if not components:
        raise ValueError(f'Channel {channel_name!r} contains an empty value.')
      normalized_components = []
      for component in components:
        if isinstance(component, bool) or not isinstance(
            component, (int, float)
        ):
          raise ValueError(
              f'Channel {channel_name!r} must contain numeric values.'
          )
        component = float(component)
        if not math.isfinite(component):
          raise ValueError(
              f'Channel {channel_name!r} must contain finite values.'
          )
        normalized_components.append(component)
      vectors.append(tuple(normalized_components))

    component_count = len(vectors[0])
    if any(len(value) != component_count for value in vectors):
      raise ValueError(
          f'Channel {channel_name!r} contains inconsistent vector sizes.'
      )

    frames = [frame for frame, _ in keyframes]
    if algorithm == 'NONE' or strength == 0.0:
      channel_output = list(keyframes)
    elif algorithm == 'ONE_EURO':
      min_cutoff = 1.5 - strength
      beta = 0.007
      output_values = _one_euro_filter(
          frames,
          vectors,
          source_fps=source_fps,
          timeline_fps=timeline_fps,
          min_cutoff=min_cutoff,
          beta=beta,
      )
      channel_output = [
          (frame, _restore_channel_value(value, is_vector))
          for frame, value in zip(frames, output_values, strict=True)
      ]
    else:
      window_size = 3 + 2 * round(strength * 6)
      output_values = _savitzky_golay_filter(
          frames,
          vectors,
          source_fps=source_fps,
          timeline_fps=timeline_fps,
          window_size=window_size,
      )
      channel_output = [
          (frame, _restore_channel_value(value, is_vector))
          for frame, value in zip(frames, output_values, strict=True)
      ]
    smoothed_channels[channel_name] = channel_output
  return smoothed_channels


def _restore_channel_value(
    components: tuple[float, ...], is_vector: bool
) -> float | tuple[float, ...]:
  if is_vector:
    return components
  return min(1.0, max(0.0, components[0]))


def _filter_alpha(cutoff: float, delta_time: float) -> float:
  tau = 1.0 / (2.0 * math.pi * cutoff)
  return 1.0 / (1.0 + tau / delta_time)


def _one_euro_filter(
    frames: Sequence[float],
    values: Sequence[tuple[float, ...]],
    *,
    source_fps: float,
    timeline_fps: float,
    min_cutoff: float,
    beta: float,
) -> list[tuple[float, ...]]:
  """Filters a vector channel, resetting across dropped-frame gaps."""
  output = [values[0]]
  previous_raw = values[0]
  previous_filtered = values[0]
  previous_derivative = (0.0,) * len(values[0])
  max_contiguous_gap = 1.5 / source_fps

  for index in range(1, len(values)):
    delta_time = (frames[index] - frames[index - 1]) / timeline_fps
    if delta_time <= 0.0:
      raise ValueError('Smoothing frames must be strictly increasing.')
    if delta_time > max_contiguous_gap:
      output.append(values[index])
      previous_raw = values[index]
      previous_filtered = values[index]
      previous_derivative = (0.0,) * len(values[index])
      continue

    derivative_alpha = _filter_alpha(1.0, delta_time)
    filtered_components = []
    derivative_components = []
    for raw, previous, filtered, old_derivative in zip(
        values[index],
        previous_raw,
        previous_filtered,
        previous_derivative,
        strict=True,
    ):
      derivative = (raw - previous) / delta_time
      filtered_derivative = old_derivative + derivative_alpha * (
          derivative - old_derivative
      )
      cutoff = min_cutoff + beta * abs(filtered_derivative)
      alpha = _filter_alpha(cutoff, delta_time)
      filtered_components.append(filtered + alpha * (raw - filtered))
      derivative_components.append(filtered_derivative)

    previous_raw = values[index]
    previous_filtered = tuple(filtered_components)
    previous_derivative = tuple(derivative_components)
    output.append(previous_filtered)
  return output


def _solve_linear_system(
    matrix: list[list[float]], vector: list[float]
) -> list[float]:
  size = len(vector)
  augmented = [
      [*matrix[row], vector[row]]
      for row in range(size)
  ]
  for column in range(size):
    pivot_row = max(
        range(column, size),
        key=lambda row: abs(augmented[row][column]),
    )
    if abs(augmented[pivot_row][column]) < 1e-12:
      raise ValueError('Savitzky-Golay fit is numerically singular.')
    augmented[column], augmented[pivot_row] = (
        augmented[pivot_row],
        augmented[column],
    )
    pivot = augmented[column][column]
    augmented[column] = [value / pivot for value in augmented[column]]
    for row in range(size):
      if row == column:
        continue
      factor = augmented[row][column]
      augmented[row] = [
          current - factor * pivot_value
          for current, pivot_value in zip(
              augmented[row], augmented[column], strict=True
          )
      ]
  return [augmented[row][-1] for row in range(size)]


def _savitzky_golay_filter(
    frames: Sequence[float],
    values: Sequence[tuple[float, ...]],
    *,
    source_fps: float,
    timeline_fps: float,
    window_size: int,
) -> list[tuple[float, ...]]:
  """Filters contiguous runs independently so dropped frames are not bridged."""
  output = []
  segment_start = 0
  max_contiguous_gap = 1.5 / source_fps
  for index in range(1, len(values)):
    delta_time = (frames[index] - frames[index - 1]) / timeline_fps
    if delta_time <= 0.0:
      raise ValueError('Smoothing frames must be strictly increasing.')
    if delta_time > max_contiguous_gap:
      output.extend(
          _savitzky_golay_segment(
              frames[segment_start:index],
              values[segment_start:index],
              source_fps=source_fps,
              timeline_fps=timeline_fps,
              window_size=window_size,
          )
      )
      segment_start = index
  output.extend(
      _savitzky_golay_segment(
          frames[segment_start:],
          values[segment_start:],
          source_fps=source_fps,
          timeline_fps=timeline_fps,
          window_size=window_size,
      )
  )
  return output


def _savitzky_golay_segment(
    frames: Sequence[float],
    values: Sequence[tuple[float, ...]],
    *,
    source_fps: float,
    timeline_fps: float,
    window_size: int,
) -> list[tuple[float, ...]]:
  """Fits local quadratic curves and evaluates each fit at its center."""
  window_size = min(window_size, len(values))
  if window_size % 2 == 0:
    window_size -= 1
  if window_size < 3:
    return list(values)

  radius = window_size // 2
  output = []
  for index in range(len(values)):
    start = max(0, min(index - radius, len(values) - window_size))
    indices = range(start, start + window_size)
    offsets = [
        (frames[sample] - frames[index]) * source_fps / timeline_fps
        for sample in indices
    ]
    moments = [
        sum(offset**power for offset in offsets)
        for power in range(5)
    ]
    normal_matrix = [
        [moments[0], moments[1], moments[2]],
        [moments[1], moments[2], moments[3]],
        [moments[2], moments[3], moments[4]],
    ]
    fitted_components = []
    for component_index in range(len(values[index])):
      target = [
          sum(
              (offset**power) * values[sample][component_index]
              for offset, sample in zip(offsets, indices, strict=True)
          )
          for power in range(3)
      ]
      fitted_components.append(
          _solve_linear_system(normal_matrix, target)[0]
      )
    output.append(tuple(fitted_components))
  return output


def _frame_timestamp(
    frame: Mapping[str, Any], frame_number: int, source_fps: float
) -> float:
  if 'timestamp_seconds' in frame:
    timestamp = frame['timestamp_seconds']
    if isinstance(timestamp, bool) or not isinstance(timestamp, (int, float)):
      raise ValueError(
          f'Frame {frame_number} timestamp_seconds must be finite and'
          ' non-negative.'
      )
    timestamp = float(timestamp)
    if not math.isfinite(timestamp) or timestamp < 0.0:
      raise ValueError(
          f'Frame {frame_number} timestamp_seconds must be finite and'
          ' non-negative.'
      )
    return timestamp

  index = frame.get('frame_index', frame_number)
  if isinstance(index, bool) or not isinstance(index, int) or index < 0:
    raise ValueError(
        f'Frame {frame_number} frame_index must be a non-negative integer.'
    )
  return index / source_fps


def prepare_shape_key_animation(
    payload: Mapping[str, Any],
    shape_key_names: Sequence[str],
    *,
    start_frame: int,
    timeline_fps: float,
) -> tuple[dict[str, list[tuple[float, float]]], tuple[str, ...], float]:
  """Validates animation data and maps tracked weights to existing shape keys.

  Untracked frames are skipped. A matched channel missing from a tracked frame
  is assigned zero for that frame.
  """
  if not isinstance(payload, Mapping):
    raise ValueError('Animation JSON root must be an object.')

  source_fps = animation_fps(payload)
  target_fps = _positive_finite_number(timeline_fps, 'timeline_fps')
  if isinstance(start_frame, bool) or not isinstance(start_frame, int):
    raise ValueError('start_frame must be an integer.')

  frames = payload.get('frames')
  if isinstance(frames, (str, bytes)) or not isinstance(frames, Sequence):
    raise ValueError('Animation JSON must contain a frames array.')

  targets_by_normalized_name: dict[str, list[str]] = {}
  for name in shape_key_names:
    if not isinstance(name, str) or not name:
      raise ValueError('All target shape-key names must be non-empty strings.')
    normalized_name = normalize_shape_key_name(name)
    targets_by_normalized_name.setdefault(normalized_name, []).append(name)

  tracked_frames: list[tuple[float, dict[str, float]]] = []
  matched_source_names: dict[str, str] = {}
  unmatched_source_names: set[str] = set()
  previous_timestamp: float | None = None

  for frame_number, frame in enumerate(frames):
    if not isinstance(frame, Mapping):
      raise ValueError(f'Frame {frame_number} must be an object.')

    tracked = frame.get('tracked', True)
    if not isinstance(tracked, bool):
      raise ValueError(f'Frame {frame_number} tracked must be a boolean.')
    if not tracked:
      continue

    weights = frame.get('openxr_weights')
    if not isinstance(weights, Mapping):
      raise ValueError(
          f'Tracked frame {frame_number} must contain an openxr_weights object.'
      )

    timestamp = _frame_timestamp(frame, frame_number, source_fps)
    if previous_timestamp is not None and timestamp <= previous_timestamp:
      raise ValueError('Tracked frame timestamps must be strictly increasing.')
    previous_timestamp = timestamp

    normalized_weights: dict[str, float] = {}
    for source_name, raw_value in weights.items():
      if not isinstance(source_name, str) or not source_name:
        raise ValueError(
            f'Frame {frame_number} has an invalid blendshape name.'
        )
      normalized_name = normalize_shape_key_name(source_name)
      if not normalized_name or normalized_name in normalized_weights:
        raise ValueError(
            f'Frame {frame_number} has duplicate or invalid blendshape names.'
        )
      if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float)):
        raise ValueError(
            f'Weight {source_name!r} in frame {frame_number} must be numeric.'
        )
      value = float(raw_value)
      if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(
            f'Weight {source_name!r} in frame {frame_number} must be finite'
            ' and within [0, 1].'
        )

      matching_targets = targets_by_normalized_name.get(normalized_name, [])
      if len(matching_targets) > 1:
        raise ValueError(
            f'Blendshape {source_name!r} matches multiple selected shape keys:'
            f' {matching_targets}.'
        )
      if matching_targets:
        matched_source_names[normalized_name] = matching_targets[0]
      else:
        unmatched_source_names.add(source_name)
      normalized_weights[normalized_name] = value

    tracked_frames.append((timestamp, normalized_weights))

  if not tracked_frames:
    raise ValueError('The animation JSON contains no tracked frames.')
  if not matched_source_names:
    raise ValueError(
        'None of the JSON blendshape names match the selected mesh shape keys.'
    )

  keyframes: dict[str, list[tuple[float, float]]] = {
      target_name: [] for target_name in matched_source_names.values()
  }
  for timestamp, weights in tracked_frames:
    blender_frame = start_frame + timestamp * target_fps
    if not math.isfinite(blender_frame):
      raise ValueError('Computed Blender frame must be finite.')
    for normalized_name, target_name in matched_source_names.items():
      keyframes[target_name].append(
          (blender_frame, weights.get(normalized_name, 0.0))
      )

  unmatched_names = tuple(sorted(unmatched_source_names))
  last_frame = max(
      frame
      for channel_frames in keyframes.values()
      for frame, _ in channel_frames
  )
  return keyframes, unmatched_names, last_frame


def prepare_joint_rotation_animation(
    payload: Mapping[str, Any],
    bone_names: Sequence[str],
    *,
    start_frame: int,
    timeline_fps: float,
) -> tuple[
    dict[str, list[tuple[float, tuple[float, float, float]]]],
    tuple[str, ...],
    float,
]:
  """Maps tracked GNM axis-angle joint rotations to matching armature bones."""
  if not isinstance(payload, Mapping):
    raise ValueError('Animation JSON root must be an object.')

  source_fps = animation_fps(payload)
  target_fps = _positive_finite_number(timeline_fps, 'timeline_fps')
  if isinstance(start_frame, bool) or not isinstance(start_frame, int):
    raise ValueError('start_frame must be an integer.')
  rotation_frame = payload.get('joint_rotation_frame')
  if rotation_frame is None and payload.get('gnm_version') == 'v4':
    rotation_frame = 'bone_aligned'
  if rotation_frame != 'bone_aligned':
    raise ValueError(
        'Joint import requires GNM bone-aligned rotations; got '
        f'{rotation_frame!r}.'
    )

  joint_names = payload.get('joint_names')
  if (
      isinstance(joint_names, (str, bytes))
      or not isinstance(joint_names, Sequence)
      or not joint_names
  ):
    raise ValueError('Animation JSON must contain a joint_names array.')
  if any(not isinstance(name, str) or not name for name in joint_names):
    raise ValueError('All JSON joint names must be non-empty strings.')

  normalized_joint_names = [
      normalize_shape_key_name(name) for name in joint_names
  ]
  if (
      any(not name for name in normalized_joint_names)
      or len(set(normalized_joint_names)) != len(normalized_joint_names)
  ):
    raise ValueError('JSON joint names must be unique after normalization.')

  frames = payload.get('frames')
  if isinstance(frames, (str, bytes)) or not isinstance(frames, Sequence):
    raise ValueError('Animation JSON must contain a frames array.')

  bones_by_normalized_name: dict[str, list[str]] = {}
  for name in bone_names:
    if not isinstance(name, str) or not name:
      raise ValueError('All target bone names must be non-empty strings.')
    bones_by_normalized_name.setdefault(
        normalize_shape_key_name(name), []
    ).append(name)

  matched_joint_names: dict[int, str] = {}
  unmatched_joint_names: set[str] = set()
  for joint_index, (joint_name, normalized_name) in enumerate(
      zip(joint_names, normalized_joint_names, strict=True)
  ):
    candidates = (
        normalized_name,
        *_JOINT_BONE_ALIASES.get(normalized_name, ()),
    )
    for candidate in candidates:
      matching_bones = bones_by_normalized_name.get(candidate, [])
      if len(matching_bones) > 1:
        raise ValueError(
            f'Joint {joint_name!r} matches multiple armature bones:'
            f' {matching_bones}.'
        )
      if matching_bones:
        matched_joint_names[joint_index] = matching_bones[0]
        break
    else:
      unmatched_joint_names.add(joint_name)

  if not matched_joint_names:
    raise ValueError(
        'None of the JSON joint names match bones on the selected armature.'
    )

  keyframes: dict[
      str, list[tuple[float, tuple[float, float, float]]]
  ] = {bone_name: [] for bone_name in matched_joint_names.values()}
  previous_timestamp: float | None = None
  tracked_frame_count = 0

  for frame_number, frame in enumerate(frames):
    if not isinstance(frame, Mapping):
      raise ValueError(f'Frame {frame_number} must be an object.')

    tracked = frame.get('tracked', True)
    if not isinstance(tracked, bool):
      raise ValueError(f'Frame {frame_number} tracked must be a boolean.')
    if not tracked:
      continue

    rotations = frame.get('joint_rotations_axis_angle_radians')
    if (
        isinstance(rotations, (str, bytes))
        or not isinstance(rotations, Sequence)
        or len(rotations) != len(joint_names)
    ):
      raise ValueError(
          f'Tracked frame {frame_number} must contain one axis-angle vector'
          f' for each of the {len(joint_names)} JSON joints.'
      )

    timestamp = _frame_timestamp(frame, frame_number, source_fps)
    if previous_timestamp is not None and timestamp <= previous_timestamp:
      raise ValueError('Tracked frame timestamps must be strictly increasing.')
    previous_timestamp = timestamp
    tracked_frame_count += 1

    blender_frame = start_frame + timestamp * target_fps
    if not math.isfinite(blender_frame):
      raise ValueError('Computed Blender frame must be finite.')

    for joint_index, bone_name in matched_joint_names.items():
      raw_rotation = rotations[joint_index]
      if (
          isinstance(raw_rotation, (str, bytes))
          or not isinstance(raw_rotation, Sequence)
          or len(raw_rotation) != 3
      ):
        raise ValueError(
            f'Joint rotation {joint_names[joint_index]!r} in frame'
            f' {frame_number} must contain three axis-angle values.'
        )
      values: list[float] = []
      for value in raw_rotation:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
          raise ValueError(
              f'Joint rotation {joint_names[joint_index]!r} in frame'
              f' {frame_number} must contain numeric values.'
          )
        value = float(value)
        if not math.isfinite(value):
          raise ValueError(
              f'Joint rotation {joint_names[joint_index]!r} in frame'
              f' {frame_number} must contain finite values.'
          )
        values.append(value)
      if not math.isfinite(math.hypot(*values)):
        raise ValueError(
            f'Joint rotation {joint_names[joint_index]!r} in frame'
            f' {frame_number} has an invalid magnitude.'
        )
      keyframes[bone_name].append((blender_frame, tuple(values)))

  if not tracked_frame_count:
    raise ValueError('The animation JSON contains no tracked frames.')

  last_frame = max(
      frame
      for channel_frames in keyframes.values()
      for frame, _ in channel_frames
  )
  return keyframes, tuple(sorted(unmatched_joint_names)), last_frame


def prepare_root_translation_animation(
    payload: Mapping[str, Any],
    *,
    start_frame: int,
    timeline_fps: float,
) -> tuple[list[tuple[float, tuple[float, float, float]]], float]:
  """Maps GNM root translations from Y-up coordinates to Blender Z-up."""
  if not isinstance(payload, Mapping):
    raise ValueError('Animation JSON root must be an object.')

  source_fps = animation_fps(payload)
  target_fps = _positive_finite_number(timeline_fps, 'timeline_fps')
  if isinstance(start_frame, bool) or not isinstance(start_frame, int):
    raise ValueError('start_frame must be an integer.')

  frames = payload.get('frames')
  if isinstance(frames, (str, bytes)) or not isinstance(frames, Sequence):
    raise ValueError('Animation JSON must contain a frames array.')

  translations = []
  previous_timestamp: float | None = None
  for frame_number, frame in enumerate(frames):
    if not isinstance(frame, Mapping):
      raise ValueError(f'Frame {frame_number} must be an object.')
    tracked = frame.get('tracked', True)
    if not isinstance(tracked, bool):
      raise ValueError(f'Frame {frame_number} tracked must be a boolean.')
    if not tracked:
      continue

    raw_translation = frame.get('translation')
    if (
        isinstance(raw_translation, (str, bytes))
        or not isinstance(raw_translation, Sequence)
        or len(raw_translation) != 3
    ):
      raise ValueError(
          f'Tracked frame {frame_number} must contain a 3D root translation.'
      )
    coordinates = []
    for value in raw_translation:
      if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f'Root translation in frame {frame_number} must be numeric.'
        )
      value = float(value)
      if not math.isfinite(value):
        raise ValueError(
            f'Root translation in frame {frame_number} must be finite.'
        )
      coordinates.append(value)

    timestamp = _frame_timestamp(frame, frame_number, source_fps)
    if previous_timestamp is not None and timestamp <= previous_timestamp:
      raise ValueError('Tracked frame timestamps must be strictly increasing.')
    previous_timestamp = timestamp
    blender_frame = start_frame + timestamp * target_fps
    if not math.isfinite(blender_frame):
      raise ValueError('Computed Blender frame must be finite.')

    x, y, z = coordinates
    translations.append((blender_frame, (x, -z, y)))

  if not translations:
    raise ValueError('The animation JSON contains no tracked translations.')
  return translations, translations[-1][0]
