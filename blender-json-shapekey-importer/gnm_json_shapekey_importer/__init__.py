"""Blender add-on for importing GNM JSON shape-key and joint animation."""

bl_info = {
    'name': 'GNM JSON Shape Key Animation Importer',
    'author': 'Google GNM contributors',
    'version': (1, 4, 0),
    'blender': (5, 2, 1),
    'location': 'View3D > Sidebar > GNM',
    'description': 'Import GNM shape-key and joint animation from JSON',
    'category': 'Animation',
}

import math

import bpy
from bpy.props import (
    BoolProperty,
    EnumProperty,
    FloatProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)
from bpy_extras.io_utils import ImportHelper

from . import animation_data


def _set_imported_curves_linear(
    animated_id: bpy.types.ID,
    imported_paths: set[str],
) -> None:
  animation = animated_id.animation_data
  if animation is None or animation.action is None:
    return

  action = animation.action
  fcurves = getattr(action, 'fcurves', None)
  if fcurves is not None:
    curve_collections = (fcurves,)
  else:
    slot = getattr(animation, 'action_slot', None)
    if slot is None:
      return
    channelbags = []
    for layer in action.layers:
      for strip in layer.strips:
        channelbag = strip.channelbag(slot)
        if channelbag is not None:
          channelbags.append(channelbag)
    curve_collections = tuple(channelbag.fcurves for channelbag in channelbags)

  for curves in curve_collections:
    for curve in curves:
      if curve.data_path in imported_paths:
        for point in curve.keyframe_points:
          point.interpolation = 'LINEAR'


def _armature_for_mesh(mesh: bpy.types.Object) -> bpy.types.Object:
  armatures = {}
  if mesh.parent is not None and mesh.parent.type == 'ARMATURE':
    armatures[mesh.parent.as_pointer()] = mesh.parent
  for modifier in mesh.modifiers:
    if modifier.type == 'ARMATURE' and modifier.object is not None:
      armatures[modifier.object.as_pointer()] = modifier.object

  if not armatures:
    raise ValueError(
        'Joint import is enabled, but the selected mesh has no armature.'
    )
  if len(armatures) > 1:
    raise ValueError(
        'Joint import is enabled, but the selected mesh uses multiple '
        'armatures.'
    )
  return next(iter(armatures.values()))


class GNM_PG_json_import_settings(bpy.types.PropertyGroup):
  start_frame: IntProperty(
      name='Start Frame',
      description='Timeline frame for the first animation sample',
      default=1,
  )
  set_scene_fps: BoolProperty(
      name='Set Scene FPS',
      description='Set the scene frame rate to the JSON animation frame rate',
      default=True,
  )
  import_joint_rotations: BoolProperty(
      name='Import Joint Rotations',
      description=(
          'Animate matching bones on the mesh armature using GNM local axes'
      ),
      default=True,
  )
  only_import_bone_rotations: BoolProperty(
      name='Only Import Bone Rotations',
      description=(
          'Ignore JSON root translation and key only matching bone rotations'
      ),
      default=True,
  )
  smoothing_method: EnumProperty(
      name='Smoothing',
      description='Filter for imported shape-key and bone animation values',
      items=(
          ('NONE', 'None', 'Import unfiltered values'),
          (
              'ONE_EURO',
              'One Euro',
              'Adaptive smoothing with less lag during fast movement',
          ),
          (
              'SAVITZKY_GOLAY',
              'Savitzky-Golay',
              'Offline polynomial smoothing that preserves peaks',
          ),
      ),
      default='ONE_EURO',
  )
  smoothing_strength: FloatProperty(
      name='Smoothing Strength',
      description='Higher values increase filtering strength',
      min=0.0,
      max=1.0,
      default=0.15,
      subtype='FACTOR',
  )


class GNM_OT_import_json_shape_key_animation(bpy.types.Operator, ImportHelper):
  """Import shape-key weights from a GNM OpenXR animation JSON."""

  bl_idname = 'gnm.import_json_shape_key_animation'
  bl_label = 'Import JSON Shape Key Animation'
  bl_options = {'REGISTER', 'UNDO'}

  filename_ext = '.json'
  filter_glob: StringProperty(default='*.json', options={'HIDDEN'})
  start_frame: IntProperty(
      name='Start Frame',
      description='Timeline frame for the first animation sample',
      default=1,
  )
  set_scene_fps: BoolProperty(
      name='Set Scene FPS',
      description='Set the scene frame rate to the JSON animation frame rate',
      default=True,
  )
  import_joint_rotations: BoolProperty(
      name='Import Joint Rotations',
      description=(
          'Animate matching bones on the mesh armature using GNM local axes'
      ),
      default=True,
  )
  only_import_bone_rotations: BoolProperty(
      name='Only Import Bone Rotations',
      description=(
          'Ignore JSON root translation and key only matching bone rotations'
      ),
      default=True,
  )
  smoothing_method: EnumProperty(
      name='Smoothing',
      description='Filter for imported shape-key and bone animation values',
      items=(
          ('NONE', 'None', 'Import unfiltered values'),
          (
              'ONE_EURO',
              'One Euro',
              'Adaptive smoothing with less lag during fast movement',
          ),
          (
              'SAVITZKY_GOLAY',
              'Savitzky-Golay',
              'Offline polynomial smoothing that preserves peaks',
          ),
      ),
      default='ONE_EURO',
  )
  smoothing_strength: FloatProperty(
      name='Smoothing Strength',
      description='Higher values increase filtering strength',
      min=0.0,
      max=1.0,
      default=0.15,
      subtype='FACTOR',
  )

  def draw(self, context: bpy.types.Context) -> None:
    layout = self.layout
    layout.prop(self, 'start_frame')
    layout.prop(self, 'set_scene_fps')
    layout.prop(self, 'import_joint_rotations')
    if self.import_joint_rotations:
      layout.prop(self, 'only_import_bone_rotations')
    layout.separator()
    layout.prop(self, 'smoothing_method')
    if self.smoothing_method != 'NONE':
      layout.prop(self, 'smoothing_strength')

  def execute(self, context: bpy.types.Context) -> set[str]:
    settings = context.scene.gnm_json_import_settings
    settings.start_frame = self.start_frame
    settings.set_scene_fps = self.set_scene_fps
    settings.import_joint_rotations = self.import_joint_rotations
    settings.only_import_bone_rotations = self.only_import_bone_rotations
    settings.smoothing_method = self.smoothing_method
    settings.smoothing_strength = self.smoothing_strength

    target = context.view_layer.objects.active
    if (
        target is None
        or target.type != 'MESH'
        or target.data.shape_keys is None
    ):
      self.report(
          {'ERROR'},
          'Select an active mesh object with shape keys before importing.',
      )
      return {'CANCELLED'}

    try:
      payload = animation_data.load_animation_json(self.filepath)
      scene = context.scene
      render = scene.render
      scene_fps = render.fps / render.fps_base
      timeline_fps = (
          animation_data.animation_fps(payload)
          if self.set_scene_fps
          else scene_fps
      )
      keyframes, unmatched_names, last_frame = (
          animation_data.prepare_shape_key_animation(
              payload,
              tuple(block.name for block in target.data.shape_keys.key_blocks),
              start_frame=self.start_frame,
              timeline_fps=timeline_fps,
          )
      )
      armature = None
      joint_keyframes = {}
      unmatched_joint_names = ()
      joint_last_frame = None
      root_translation_keyframes = []
      translation_last_frame = None
      if self.import_joint_rotations:
        armature = _armature_for_mesh(target)
        (
            joint_keyframes,
            unmatched_joint_names,
            joint_last_frame,
        ) = animation_data.prepare_joint_rotation_animation(
            payload,
            tuple(bone.name for bone in armature.data.bones),
            start_frame=self.start_frame,
            timeline_fps=timeline_fps,
        )
        if not self.only_import_bone_rotations:
          (
              root_translation_keyframes,
              translation_last_frame,
          ) = animation_data.prepare_root_translation_animation(
              payload,
              start_frame=self.start_frame,
              timeline_fps=timeline_fps,
          )
    except (OSError, ValueError) as error:
      self.report({'ERROR'}, str(error))
      return {'CANCELLED'}

    if self.smoothing_method != 'NONE':
      try:
        smoothing_args = {
            'algorithm': self.smoothing_method,
            'strength': self.smoothing_strength,
            'source_fps': animation_data.animation_fps(payload),
            'timeline_fps': timeline_fps,
        }
        keyframes = animation_data.smooth_keyframe_channels(
            keyframes, **smoothing_args
        )
        if joint_keyframes:
          joint_keyframes = animation_data.smooth_keyframe_channels(
              joint_keyframes, **smoothing_args
          )
        if root_translation_keyframes:
          smoothed_translation = animation_data.smooth_keyframe_channels({
              'location': root_translation_keyframes,
          }, **smoothing_args)
          root_translation_keyframes = smoothed_translation['location']
      except ValueError as error:
        self.report({'ERROR'}, str(error))
        return {'CANCELLED'}

    if self.set_scene_fps:
      source_fps = animation_data.animation_fps(payload)
      render.fps = max(1, round(source_fps))
      render.fps_base = render.fps / source_fps

    shape_keys = target.data.shape_keys
    key_blocks = shape_keys.key_blocks
    shape_key_paths = set()
    for shape_key_name, samples in keyframes.items():
      shape_key = key_blocks.get(shape_key_name)
      if shape_key is None:
        raise RuntimeError(
            f'Selected mesh is missing shape key {shape_key_name!r}.'
        )
      shape_key_paths.add(shape_key.path_from_id('value'))
      for frame, value in samples:
        shape_key.value = value
        if not shape_key.keyframe_insert(
            data_path='value',
            frame=frame,
            group='GNM Shape Keys',
        ):
          raise RuntimeError(
              f'Could not insert a keyframe for {shape_key_name!r}.'
          )

    _set_imported_curves_linear(shape_keys, shape_key_paths)

    if armature is not None:
      joint_paths = set()
      pose_bones = armature.pose.bones
      for bone_name, samples in joint_keyframes.items():
        pose_bone = pose_bones.get(bone_name)
        if pose_bone is None:
          raise RuntimeError(
              f'Selected armature is missing bone {bone_name!r}.'
          )
        pose_bone.rotation_mode = 'AXIS_ANGLE'
        joint_paths.add(pose_bone.path_from_id('rotation_axis_angle'))
        for frame, rotation in samples:
          angle = math.hypot(*rotation)
          axis = (
              tuple(component / angle for component in rotation)
              if angle > 0.0
              else (0.0, 0.0, 1.0)
          )
          pose_bone.rotation_axis_angle = (angle, *axis)
          if not pose_bone.keyframe_insert(
              data_path='rotation_axis_angle',
              frame=frame,
              group='GNM Joints',
          ):
            raise RuntimeError(
                f'Could not insert a keyframe for joint {bone_name!r}.'
            )
      _set_imported_curves_linear(armature, joint_paths)

    if armature is not None and root_translation_keyframes:
      for frame, translation in root_translation_keyframes:
        armature.location = translation
        if not armature.keyframe_insert(
            data_path='location',
            frame=frame,
            group='GNM Root Translation',
        ):
          raise RuntimeError(
              'Could not insert a keyframe for armature root translation.'
          )
      _set_imported_curves_linear(
          armature, {armature.path_from_id('location')}
      )

    last_imported_frame = max(
        last_frame,
        joint_last_frame if joint_last_frame is not None else last_frame,
        translation_last_frame
        if translation_last_frame is not None
        else last_frame,
    )
    scene.frame_end = max(scene.frame_end, math.ceil(last_imported_frame))
    scene.frame_set(scene.frame_current)

    message = f'Imported {len(keyframes)} shape-key channels.'
    if armature is not None:
      message += f' Imported {len(joint_keyframes)} joint rotations.'
    if root_translation_keyframes:
      message += ' Imported armature root translation.'
    if self.smoothing_method != 'NONE' and self.smoothing_strength > 0.0:
      smoothing_label = {
          'ONE_EURO': 'One Euro',
          'SAVITZKY_GOLAY': 'Savitzky-Golay',
      }[self.smoothing_method]
      message += f' Smoothing: {smoothing_label}.'
    self.report(
        {'INFO'},
        message + f' Skipped {len(unmatched_names)} unmatched shape keys.',
    )
    if unmatched_names:
      self.report(
          {'WARNING'},
          'Unmatched JSON blendshape names: ' + ', '.join(unmatched_names[:8]),
      )
    if unmatched_joint_names:
      self.report(
          {'WARNING'},
          'Unmatched JSON joint names: '
          + ', '.join(unmatched_joint_names[:8]),
      )
    return {'FINISHED'}


class VIEW3D_PT_gnm_json_shape_key_importer(bpy.types.Panel):
  bl_label = 'GNM JSON Shape Keys'
  bl_idname = 'VIEW3D_PT_gnm_json_shape_key_importer'
  bl_space_type = 'VIEW_3D'
  bl_region_type = 'UI'
  bl_category = 'GNM'

  def draw(self, context: bpy.types.Context) -> None:
    layout = self.layout
    settings = context.scene.gnm_json_import_settings
    layout.prop(settings, 'start_frame')
    layout.prop(settings, 'set_scene_fps')
    layout.prop(settings, 'import_joint_rotations')
    if settings.import_joint_rotations:
      layout.prop(settings, 'only_import_bone_rotations')
    layout.separator()
    layout.prop(settings, 'smoothing_method')
    if settings.smoothing_method != 'NONE':
      layout.prop(settings, 'smoothing_strength')

    operator = layout.operator(
        GNM_OT_import_json_shape_key_animation.bl_idname,
        icon='ACTION',
    )
    operator.start_frame = settings.start_frame
    operator.set_scene_fps = settings.set_scene_fps
    operator.import_joint_rotations = settings.import_joint_rotations
    operator.only_import_bone_rotations = settings.only_import_bone_rotations
    operator.smoothing_method = settings.smoothing_method
    operator.smoothing_strength = settings.smoothing_strength


_CLASSES = (
    GNM_PG_json_import_settings,
    GNM_OT_import_json_shape_key_animation,
    VIEW3D_PT_gnm_json_shape_key_importer,
)


def register() -> None:
  for cls in _CLASSES:
    bpy.utils.register_class(cls)
  bpy.types.Scene.gnm_json_import_settings = PointerProperty(
      type=GNM_PG_json_import_settings
  )


def unregister() -> None:
  del bpy.types.Scene.gnm_json_import_settings
  for cls in reversed(_CLASSES):
    bpy.utils.unregister_class(cls)


if __name__ == '__main__':
  register()
