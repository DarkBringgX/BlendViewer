# Blend Viewer (Android)

A small Android app that opens Blender `.blend` files and shows:

- the embedded preview thumbnail
- the Blender version the file was saved with
- every named object, mesh, material, collection, camera, light, image, etc.

Works with uncompressed, gzip (old Blender) and Zstandard (Blender 3.0+) files,
and with both the classic header and the Blender 5.0+ header.

## Build

1. Open this folder in Android Studio (File > Open).
2. Let it sync. It downloads Gradle and the Android SDK pieces it needs.
3. Press Run with a phone connected, or Build > Build APK(s).

## Use

- Tap **Open .blend file** and pick a file, or
- in a file manager, choose "Open with" > Blend Viewer.

## Files

- `app/src/main/java/.../BlendParser.kt` – reads the .blend format
- `app/src/main/java/.../MainActivity.kt` – the screen

## Limits / next steps

- It does not render the 3D scene. To do that, read the `ME` (mesh) blocks'
  vertex positions and face data using the same SDNA schema, then draw them
  with OpenGL ES or a library like Filament/SceneView.
- The preview only appears if the file was saved with a preview image
  (Blender's default).
