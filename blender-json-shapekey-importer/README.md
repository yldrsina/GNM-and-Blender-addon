# GNM JSON Shape Key Animation Importer

Blender add-on for importing shape-key weights from the JSON produced by
`export_gnm_openxr.py`. Targets Blender 5.2.1.

## Install in Blender 5.2.1

In Blender, open **Edit > Preferences > Get Extensions**, open the menu in the
top-right, and choose **Install from Disk**. Select
`gnm_json_shapekey_importer-1.4.0.zip` from this folder, then enable the
extension in Preferences. Do not select the outer project folder; Blender
installs the packaged ZIP.

The ZIP is a Blender extension package with `blender_manifest.toml` and
`__init__.py` at its root. To rebuild it after changing the add-on, open a
terminal in `gnm_json_shapekey_importer` and run:

```powershell
blender --command extension build
```

Blender writes the extension ZIP into the `dist` subfolder.

## Use

1. Select the character mesh with its shape keys and make it the active object.
2. In the 3D View, open the **GNM** sidebar tab. Set the import and smoothing
   options there, then click **Import JSON Shape Key Animation**.
3. Select the `.gnm_openxr.json` file. The active mesh's shape keys are
   imported, and **Import Joint Rotations** is enabled by default; it keys
   matching bones on the mesh's armature.

The importer matches names case-insensitively and ignores underscores, so both
`nose_wrinkler_r` and `NoseWrinklerR` match. Only shape keys found on the active
mesh are animated; unmatched JSON channels are reported and skipped. Untracked
frames are skipped. Missing matched channels in a tracked frame are keyed to
zero. Animation keyframes use linear interpolation.

The add-on uses the JSON's timestamps to place keyframes. When **Set Scene FPS**
is enabled, the scene frame rate is adjusted to match the source timing. The
importer adds keys to the shape-key animation data and extends, but does not
shrink, the scene end frame.

GNM's own documented video postprocessors are selective: they smooth
`jaw_drop` and `tongue_out`, median-filter tongue motion, and refine eye winks.
They do not smooth every blendshape or joint rotation.

The GNM panel's **Smoothing** menu offers **None**, **One Euro**, and
**Savitzky-Golay**. **Smoothing Strength** ranges from 0 to 1; zero bypasses
filtering. It defaults to a mild 0.15, and increasing it increases filtering.
One Euro adapts its low-pass cutoff to motion speed to balance jitter reduction
against lag. Savitzky-Golay uses a quadratic local fit with a
strength-controlled 3-to-15-sample window to reduce noise while preserving
peaks. Both filters apply to every imported shape-key weight and bone rotation,
and to root translation if enabled.

Blender also provides built-in Graph Editor Butterworth and Gaussian smoothing
operators. They depend on Graph Editor context and selected F-curves, which the
file-import operation cannot reliably guarantee, so they are not included as
automatic import choices. You can apply them afterward in the Graph Editor.

Joint import applies the JSON's GNM bone-aligned axis-angle rotations to bones
whose names match `joint_names` (for example, `left_eye` to `LeftEye`). It
imports rotations only by default. Clear **Only Import Bone Rotations** to also
key the JSON root translation on the armature object (converted from GNM Y-up
to Blender Z-up coordinates). No scale is present in the JSON. The target
armature's local bone axes should match the GNM rig; unmatched joint names are
reported.
The add-on recognizes the GNM OpenXR avatar names, mapping `neck` to
`cn_neckMid_jnt`, `head` to `cn_head_jnt`, and the eyes to `lf_eye_jnt` and
`rt_eye_jnt`.
