"""Export an MP4 as OpenXR blendshape and joint animation JSON.

Run from the repository root in the GNM Python environment:
  python export_gnm_openxr.py --input 'C:\\path\\to\\video.mp4'
"""

import argparse
import ctypes
import json
import math
import os
from pathlib import Path


def _register_windows_dxc_directory(
) -> tuple[Path | None, tuple[object, ...] | None]:
  if os.name != 'nt':
    return None, None

  path_directories = [
      Path(entry.strip().strip('"'))
      for entry in os.environ.get('PATH', '').split(os.pathsep)
      if entry.strip().strip('"')
  ]
  sdk_bin = (
      Path(os.environ.get('ProgramFiles(x86)', r'C:\Program Files (x86)'))
      / 'Windows Kits'
      / '10'
      / 'bin'
  )
  sdk_directories = list(sdk_bin.glob('*/x64'))
  sdk_directories.sort(
      key=lambda directory: tuple(
          int(part) for part in directory.parent.name.split('.')
      ),
      reverse=True,
  )

  for directory in path_directories + sdk_directories:
    if (directory / 'dxcompiler.dll').is_file() and (
        directory / 'dxil.dll'
    ).is_file():
      os.environ['PATH'] = (
          str(directory) + os.pathsep + os.environ.get('PATH', '')
      )
      directory_handle = os.add_dll_directory(str(directory))
      dxil_library = ctypes.WinDLL(str(directory / 'dxil.dll'))
      dxcompiler_library = ctypes.WinDLL(str(directory / 'dxcompiler.dll'))
      return directory, (
          directory_handle,
          dxil_library,
          dxcompiler_library,
      )
  return None, None


# Keep the handles alive so LiteRT can load DXC's Direct3D shader compiler.
_DXC_DLL_DIRECTORY, _DXC_DLL_HANDLES = (
    _register_windows_dxc_directory()
)

from gnm import gnm_specs
from gnm.prediction.fitter import sample_data_loader
from gnm.prediction.fitter.scenarios import scenario
from gnm.prediction.models import catalog
from gnm.prediction.predictors import gmr
from gnm.prediction.predictors import landmarks
from gnm.prediction.predictors.core import camera
from gnm.prediction.predictors.detectors import sliding_window_detector
from gnm.prediction.predictors.trackers import landmark_tracker
from gnm.shape import gnm_numpy
from gnm.shape.conversion.openxr import openxr_conversion
from gnm.shape.conversion.openxr.pca_to_openxr.postprocessing import (
    animation_signal_postprocessor,
)
import numpy as np


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(
      description=(
          'Track a face in an MP4 and export OpenXR blendshape weights '
          'and joint animation as JSON.'
      )
  )
  parser.add_argument('--input', required=True, help='Input MP4 video.')
  parser.add_argument(
      '--output',
      help='Output JSON path (default: input filename with .gnm_openxr.json).',
  )
  parser.add_argument(
      '--fps',
      type=float,
      default=25.0,
      help='Frame rate used to timestamp the output (default: 25).',
  )
  parser.add_argument(
      '--max-frames',
      type=int,
      help='Optional limit on the number of input frames to process.',
  )
  parser.add_argument(
      '--landmark-preset',
      choices=[preset.value for preset in catalog.LandmarkModelPreset],
      default=catalog.LandmarkModelPreset.VIT_LARGE.value,
  )
  parser.add_argument(
      '--gmr-preset',
      choices=[preset.value for preset in catalog.GMRModelPreset],
      default=catalog.GMRModelPreset.VIT_LARGE.value,
  )
  parser.add_argument(
      '--accelerator',
      choices=('gpu', 'cpu'),
      default='gpu',
      help='LiteRT accelerator for landmark and GMR inference (default: gpu).',
  )
  parser.add_argument(
      '--blendshape-name-format',
      choices=('openxr', 'glb'),
      default='openxr',
      help=(
          'Blendshape weight key naming: OpenXR snake_case or GNM GLB '
          'PascalCase (default: openxr).'
      ),
  )
  return parser.parse_args()


def _format_blendshape_name(name: str, name_format: str) -> str:
  if name_format == 'openxr':
    return name
  if name_format != 'glb':
    raise ValueError(f'Unsupported blendshape name format: {name_format}.')

  acronym_suffixes = {'lb', 'lt', 'rb', 'rt'}
  return ''.join(
      part.upper() if part in acronym_suffixes else part.capitalize()
      for part in name.split('_')
  )


def main() -> None:
  args = parse_args()
  input_path = Path(args.input)
  if not input_path.is_file():
    raise FileNotFoundError(f'Input video does not exist: {input_path}')
  if input_path.suffix.lower() != '.mp4':
    raise ValueError(f'Input must be an MP4 file: {input_path}')
  if not math.isfinite(args.fps) or args.fps <= 0:
    raise ValueError(f'--fps must be finite and positive, got {args.fps}.')
  if args.max_frames is not None and args.max_frames <= 0:
    raise ValueError(
        f'--max-frames must be positive, got {args.max_frames}.'
    )
  if args.accelerator == 'gpu' and os.name == 'nt':
    if _DXC_DLL_DIRECTORY is None:
      raise RuntimeError(
          'GPU inference on Windows requires x64 dxcompiler.dll and dxil.dll.'
          ' Install the Windows SDK or DirectX Shader Compiler, then rerun.'
      )
    print(f'Using DXC runtime from {_DXC_DLL_DIRECTORY}')

  output_path = (
      Path(args.output)
      if args.output
      else input_path.with_suffix('.gnm_openxr.json')
  )
  if output_path.resolve() == input_path.resolve():
    raise ValueError('Output JSON path must be different from the input video.')

  sample = sample_data_loader.load_sample(
      str(input_path), max_frames=args.max_frames
  )
  if sample.scenario != scenario.Scenario.SINGLE_PERSON_VIDEO:
    raise ValueError(f'Expected an MP4 video, got {input_path}.')
  frames = np.asarray(sample.images, dtype=np.uint8)
  num_frames, height, width = frames.shape[:3]
  print(f'Loaded {num_frames} frames ({width}x{height}).')

  print(
      'Loading GNM landmark and GMR models with '
      f'{args.accelerator.upper()} inference...'
  )
  landmark_model = landmarks.LandmarkModel.from_remote(
      version=gnm_numpy.GNMMajorVersion.V4,
      variant=gnm_numpy.GNMVariant.HEAD,
      preset=catalog.LandmarkModelPreset(args.landmark_preset),
      accelerator=args.accelerator,
  )
  gmr_model = gmr.GMRModel.from_remote(
      version=gnm_numpy.GNMMajorVersion.V4,
      variant=gnm_numpy.GNMVariant.HEAD,
      preset=catalog.GMRModelPreset(args.gmr_preset),
      signature='inference_with_camera_to_image',
      accelerator=args.accelerator,
  )
  print('Loading GNM Head geometry model...')
  gnm_model = gnm_numpy.GNM.from_remote(
      version=gnm_numpy.GNMMajorVersion.V4,
      variant=gnm_numpy.GNMVariant.HEAD,
  )

  detector = sliding_window_detector.SlidingWindowDetector(
      model=landmark_model
  )
  tracker = landmark_tracker.LandmarkTracker(
      model=landmark_model,
      detector=detector,
      verbose=True,
  )
  tubes = tracker.track_in_video(frames)
  if not tubes or not any(box is not None for box in tubes[0].boxes):
    raise ValueError('No face was tracked in the input video.')
  if len(tubes) > 1:
    print(f'Tracked {len(tubes)} faces; exporting the primary face.')

  tracked = [
      (frame_index, box)
      for frame_index, box in enumerate(tubes[0].boxes)
      if box is not None
  ]
  tracked_indices = [frame_index for frame_index, _ in tracked]
  tracked_frames = [frames[frame_index] for frame_index in tracked_indices]
  rois = [gmr_model.roi_from_box(box) for _, box in tracked]
  intrinsics = camera.PinholeIntrinsics.from_image_sizes(
      [(width, height)] * len(tracked_frames)
  )

  print(f'Predicting GNM parameters for {len(tracked_indices)} frames...')
  prediction = gmr_model.predict_from_rois(
      tracked_frames,
      rois,
      camera_to_image=intrinsics.crop(rois),
  )

  print('Mapping expressions to OpenXR blendshapes...')
  conversion = openxr_conversion.OpenXRConversion.from_remote(
      gnm_specs.GNMMajorVersion.V4
  )
  names = conversion.output_expression_names
  if names is None:
    raise ValueError('The OpenXR mapper did not provide blendshape names.')
  shape_key_names = tuple(
      _format_blendshape_name(name, args.blendshape_name_format)
      for name in names
  )
  try:
    left_eye_index = gnm_model.joint_names.index('left_eye')
    right_eye_index = gnm_model.joint_names.index('right_eye')
  except ValueError as error:
    raise ValueError('GNM Head model is missing the eye joints.') from error

  weights = conversion.pca_to_openxr(
      prediction.expression,
      left_eye_rotation=prediction.rotations[:, left_eye_index, :],
      right_eye_rotation=prediction.rotations[:, right_eye_index, :],
  )
  postprocessors = (
      animation_signal_postprocessor.SelectiveSmoothingPostprocessor(),
      animation_signal_postprocessor.TonguePostprocessor(),
      animation_signal_postprocessor.EyeWinkPostprocessor(),
  )
  processed_weights = []
  for frame_weights in weights:
    for postprocessor in postprocessors:
      frame_weights = postprocessor.postprocess(frame_weights)
    processed_weights.append(frame_weights)
  weights = np.asarray(processed_weights, dtype=np.float32)

  output_frames = [
      {
          'frame_index': frame_index,
          'timestamp_seconds': frame_index / args.fps,
          'tracked': False,
          'openxr_weights': None,
          'joint_rotations_axis_angle_radians': None,
          'translation': None,
      }
      for frame_index in range(num_frames)
  ]
  for prediction_index, frame_index in enumerate(tracked_indices):
    output_frames[frame_index] = {
        'frame_index': frame_index,
        'timestamp_seconds': frame_index / args.fps,
        'tracked': True,
        'openxr_weights': {
            name: float(value)
            for name, value in zip(
                shape_key_names, weights[prediction_index], strict=True
            )
        },
        'joint_rotations_axis_angle_radians': (
            prediction.rotations[prediction_index].tolist()
        ),
        'translation': prediction.translation[prediction_index].tolist(),
    }

  result = {
      'format': 'gnm_openxr_animation',
      'format_version': 1,
      'source_video': str(input_path.resolve()),
      'fps': args.fps,
      'frame_count': num_frames,
      'gnm_version': 'v4',
      'gnm_variant': 'head',
      'joint_rotation_frame': gnm_model.rotation_frame.value,
      'coordinate_space': (
          'GNM Head model coordinates; translation units follow the GNM model.'
      ),
      'joint_names': list(gnm_model.joint_names),
      'openxr_blendshape_names': list(names),
      'shape_key_names': list(shape_key_names),
      'blendshape_name_format': args.blendshape_name_format,
      'frames': output_frames,
  }

  output_path.parent.mkdir(parents=True, exist_ok=True)
  with output_path.open('w', encoding='utf-8') as output_file:
    json.dump(
        result,
        output_file,
        allow_nan=False,
        separators=(',', ':'),
    )
  print(f'Saved OpenXR animation JSON to {output_path.resolve()}')


if __name__ == "__main__":
  main()
