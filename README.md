# QMuJoCoScene

**English** | [中文](README.zh-CN.md)

![snapshot](assets/QMuJoCoScene.jpg)

A library that embeds the official [MuJoCo](https://github.com/google-deepmind/mujoco) [`Simulate`](https://github.com/google-deepmind/mujoco/tree/main/simulate) viewer as a QML component inside a Qt Quick application. No GLFW required — full MuJoCo physics simulation and interactive 3D rendering run directly within the QML scene.

## Preview

https://github.com/user-attachments/assets/49a18818-608c-457d-b89a-a16b8b40a035

![snapshot](assets/snapshot.png)

![snapshot](assets/pointCloud.png)

![gizmo](assets/gizmo.png)

## Features

- **Zero GLFW dependency**: `QtPlatformUIAdapter` replaces the official `GlfwAdapter`; all OpenGL context management and event handling are driven by Qt.
- **Native QML component**: `MujocoView` inherits `QQuickFramebufferObject` and composes seamlessly with any QML layout, anchors, or animations.
- **Cross-context shared texture**: The MuJoCo render thread owns a private `QOffscreenSurface` + `QOpenGLContext`. The rendered frame is delivered to the Qt Quick scene graph as a shared GL texture via `Qt::AA_ShareOpenGLContexts` — no CPU pixel readback.
- **Frame-paced synchronisation**: The MuJoCo render thread waits for the Qt Quick scene graph to consume each frame before entering the next `mjr_render`, preventing GPU-speed frame generation that would otherwise be discarded and keeping interaction smooth on large windows.
- **Three-thread architecture**: The render thread, physics simulation thread, and Qt main thread each have a dedicated role and never block one another.
- **Drag-and-drop model loading**: Drop a `.xml` or `.mjb` file directly onto the window to hot-swap the model.
- **Discrete GPU preference**: Exports `NvOptimusEnablement` / `AmdPowerXpressRequestHighPerformance` symbols so the driver automatically selects the discrete GPU on dual-GPU laptops.
- **Object trajectory visualisation**: The `addTrajectory` and `setTrajectoryTrackedSite` APIs in [`MujocoQuickItem.h`](https://github.com/G-Yong/QMuJoCoScene/blob/master/src/MujocoQuickItem.h) let users create and manage trajectory objects from QML, providing real-time visualisation of body motion paths (dynamically updated each frame). With `useLine=true` (the default) the segments go through a **GPU overlay**: each trajectory owns its vertex buffer and appends incrementally (adding a point no longer rebuilds the whole trail), and every trajectory is drawn with a single `GL_LINES` call — more segments only add vertices, never draw calls. The overlay is scissored to MuJoCo's scene viewport (so it never covers the UI side panels) and shares the scene depth buffer for correct occlusion; it does not take part in ground reflections. `useLine=false` capsules are still written into the MuJoCo scene, so they keep lighting / shadows / reflections.
- **Drag-teaching gizmo (6-DoF)**: A rviz-style handle (3 rotation rings + 6 translation arrows + 3 plane pads) drawn on a target site (default `tcp`). `gizmoToolAligned` switches between world axes and the tool frame, `gizmoConstantScreenSize` + `gizmoScreenSizePx` keep the handle at a constant on-screen size, and `gizmoAlwaysOnTop` keeps it visible through geometry. Dragging emits `gizmoPoseEdited(position, orientation)` (metres / world quaternion) continuously — the host decides what to do with it (e.g. IK).
- **Surface snapping**: Hold `Ctrl` while dragging (or enable `gizmoSnapAlwaysOn`) to snap the TCP **position** onto the nearest object surface; orientation is left untouched. Snapping engages within `gizmoSnapThreshold` (metres, default 0.010) and releases at 2×. The currently taught robot (links + tool subtree) is excluded automatically. Supported geoms: `plane` / `box` / `sphere` / `cylinder` / `capsule` / `ellipsoid` / `mesh`. `snapSelfTest()` returns an empty string when the geometry self-test passes.
- **Additional-axis gizmo (positioners)**: `setAdditionalAxes({...})` attaches rings / arrows to `hinge` / `slide` joints outside the robot itself. Dragging writes `qpos` directly (no IK) — handy for positioners and other external axes.
- **Contact markers and outlines**: The `contacts` property plus the `setContactMarkersEnabled` family render MuJoCo contacts as on-screen markers (mode, pixel diameter, fill/outline colours, blink rate); the `setOutlineEnabled` family adds outlines to bodies (colour, pixel width, crease angle, depth threshold).
- **History playback and scene editing**: `historyCapacity` / `historyDepth` / `historyScrubIndex` with `seekHistory(i)` replay any past qpos state; `addVisualPrimitive` / `setObjectPosition` / `setObjectSize` / `addStaticObstacle` add and move objects at runtime; `cameraState()` / `setCameraState()` with `cameraTransitionDuration` save and smoothly restore the view.
- **Point cloud rendering**: High-performance point cloud visualisation via a GPU `GL_POINTS` overlay layer that shares MuJoCo's depth buffer (reverse-Z) for correct occlusion with scene geometry. Millions of points in a single draw call. Four render styles: `PointStylePixel` (fixed screen pixels), `PointStyleSquare` (world-size square), `PointStyleCircle` (world-size circle), `PointStyleSphere` (world-size sphere billboard with shading). Per-point colours, uniform colours, and ground reflections (matching MuJoCo's reflective floor).
- **Point cloud collision detection**: Point cloud data is exposed to external collision libraries (e.g. [coal](https://github.com/coal-library/coal)) via thread-safe accessors such as `pointCloudPoints()`. Contact results from the external library are fed back into MuJoCo through `withMutableSimulation()`. See `demo/pointcloudcollision.{h,cpp}` for a complete example. Offers both a high-performance C++ flat-array API (`setPointCloudData`, avoiding QVariant boxing overhead) and a QML-friendly QVariant API (`addPointCloud` / `updatePointCloudPoints` / `setPointCloudColors`).

## Architecture

```
Qt Main Thread
└── MujocoView (QQuickFramebufferObject / QML component)
        │  Mouse / Keyboard / Wheel events → PostXxx() → event queue
        │
        ├── Render Thread  (QOffscreenSurface + private QOpenGLContext)
        │       └── mujoco::Simulate::RenderLoop()
        │               └── mjr_render → con_.offFBO (multisample)
        │               └── SwapBuffers: blit → shared GL texture → glFlush
        │               └── Wait for scene graph consume signal (frame pace)
        │
        ├── Physics Thread
        │       └── mj_step / mj_forward loop
        │
        └── Qt Quick Scene Graph Render Thread
                └── MujocoFboRenderer::render()
                        └── Blit shared texture into Quick FBO → emit consume signal
```

| Class | Responsibility |
|---|---|
| `MujocoQuickItem` | `QQuickFramebufferObject` exposed to QML; manages lifecycle and input-event forwarding |
| `MujocoFboRenderer` | Scene-graph-thread side: blits the shared texture into the FBO provided by Qt Quick |
| `QtPlatformUIAdapter` | Implements `mujoco::PlatformUIAdapter`: offscreen FBO management, shared texture creation, frame-pace condition variable, event queue |

`MujocoQuickItem.h` is the public header intended for external consumers. It only includes Qt / C++ standard library headers plus the lightweight `IMujocoHost.h` and `simulationtypes.h`; it never includes MuJoCo or `simulate` headers. Advanced callback interfaces that require `mjModel` / `mjData` use only forward-declared types in the header. `QtPlatformUIAdapter.h`, `simulate.h`, and `mujoco.h` are confined to implementation files or internal adapter headers.

### Key Design Decisions

| Problem | Solution |
|---|---|
| `con_.offColor_r` is a renderbuffer — it cannot be shared across contexts or sampled as a texture | The adapter creates its own `GL_TEXTURE_2D` + companion FBO; during `SwapBuffers` the multisample offFBO is resolved (blit) into that texture |
| `QOpenGLContext` / `QOffscreenSurface` lose thread affinity when the render thread exits | The render thread calls `moveToThread(nullptr)` before exiting; the main thread's `stop()` calls `moveToThread(currentThread())` and then deletes the objects |
| Rotation / panning stutter on large windows | A `condition_variable` frame pace ties the `mjr` loop rate to the monitor refresh rate |
| Frame rate falls as trajectories get longer | `useLine=true` trajectories bypass `user_scn`: each trajectory owns its vertex buffer, appends incrementally, and is drawn with one `GL_LINES` call. (MuJoCo submits every geom individually and re-draws the whole scene for reflections, so the per-frame cost used to grow linearly with the segment count.) `useLine=false` capsules still render as scene geoms |

## Dependencies

| Component | Version |
|---|---|
| Qt | 5.15.2 (requires `quick` and `opengl` modules) |
| MuJoCo | 3.16.0 Windows x86_64 |
| Compiler | MSVC 2019 64-bit (`/utf-8`) |
| OpenGL | 3.3 Compatibility Profile |

## Quick Start

**1. Clone and set the model path**

In `demo/main.cpp`, change `initialXmlPath` to point to your own model:

```cpp
engine.rootContext()->setContextProperty(
    "initialXmlPath",
    QStringLiteral("path/to/your/model.xml"));
```

**2. Open in Qt Creator**

Open `demo/demo.pro`, select the `Desktop Qt 5.15.2 MSVC2019 64bit` kit, and build.

**3. Dual-GPU laptops**

`main.cpp` already exports `NvOptimusEnablement` and `AmdPowerXpressRequestHighPerformance`. NVIDIA / AMD drivers will automatically route the process to the discrete GPU.

Copy this snippet to the top of your own project's `main.cpp` (must be in the main executable — ineffective inside static libraries or DLLs):

```cpp
#if defined(_WIN32)
extern "C" {
    __declspec(dllexport) unsigned long NvOptimusEnablement = 0x00000001;
    __declspec(dllexport) int AmdPowerXpressRequestHighPerformance = 1;
}
#endif
```

## Using in Your Own Project

**C++ side** — include in your `.pro` file and register the QML type in `main()`:

```qmake
include(path/to/src/qmujocoscene.pri)
```

```cpp
// main.cpp
#include "MujocoQuickItem.h"

QGuiApplication::setAttribute(Qt::AA_UseDesktopOpenGL);
QGuiApplication::setAttribute(Qt::AA_ShareOpenGLContexts); // required

// The QML module URI is arbitrary — it must match the `import` in your QML files.
qmlRegisterType<MujocoQuickItem>("Mujoco", 1, 0, "MujocoView");
```

**QML side**:

```qml
import Mujoco 1.0

MujocoView {
    id: mujocoView
    objectName: "mujocoView"
    anchors.fill: parent
    focus: true

    Component.onCompleted: loadScene("path/to/model.xml")
}
```

**Hot-swap model from C++** (thread-safe):

```cpp
// Retrieve the MujocoView instance from the QML scene.
// The objectName must match the one set in your .qml file.
auto *mujocoViewItem =
    engine.rootObjects().first()->findChild<MujocoQuickItem*>("mujocoView");
if (mujocoViewItem)
    mujocoViewItem->loadScene("new_model.xml");
```

**QML drag-and-drop**: The `DropArea` example in the demo can be reused directly — drag a `.xml` or `.mjb` file onto the window to switch models.

## Drag-Teaching Gizmo and Surface Snapping

`MujocoQuickItem` ships a rviz-style 6-DoF handle drawn on a target site (default `tcp`).
Dragging is reported as a signal — the library does no IK; what happens next is up to you.

```qml
MujocoView {
    id: view

    gizmoVisible: true           // show the handle (tracks site "tcp")
    gizmoToolAligned: true       // align to the tool frame (false = world axes)
    gizmoAlwaysOnTop: true       // never occluded by geometry
    gizmoScreenSizePx: 320       // constant on-screen diameter (px)

    gizmoSnapEnabled: true       // hold Ctrl to snap the TCP onto a surface
    gizmoSnapAlwaysOn: false     // true = snap without holding Ctrl
    gizmoSnapThreshold: 0.010    // snap distance (metres); releases at 2x

    onGizmoPoseEdited: function(position, orientation) {
        // position: world-space metres; orientation: world-space quaternion
        solveAndApply(position, orientation)
    }
}
```

Notes:

- **Only the position snaps**; the orientation stays exactly as dragged.
- The taught robot's own subtree (links + tool) is excluded from snapping; the ground, workpieces,
  obstacles and other robots all remain valid targets.
- `Ctrl` is momentary and takes effect immediately during a drag (no mouse movement required).
  Set `gizmoSnapAlwaysOn` to snap for the whole teaching session.
- `snapSelfTest()` verifies the geometry (all seven geom types, subtree exclusion, hysteresis).
- External axes (positioners) use a separate gizmo: `setAdditionalAxes(["joint_ext1", "joint_ext2"])`
  writes `qpos` directly and does not participate in snapping.

## Model Library

MuJoCo ships an extensive set of example models. Browse them at the [MuJoCo Model Zoo](https://mujoco.readthedocs.io/en/stable/models.html).

---

## Patches to MuJoCo Vendored Sources

> When upgrading to a new `mujoco-*-windows-x86_64` release, re-apply the changes listed below to the corresponding files in the new version.

### Background

The `PAUSE / LOADING...` overlay near the top-centre of the viewport is drawn by
`simulate.cc::Simulate::Render()` via a direct `mjr_overlay(mjFONT_BIG, mjGRID_TOP, ...)` call
into the offscreen FBO — it cannot be intercepted at the wrapper level.
To work around this, a `status_overlay` toggle and a `status_overlay_text` read-only buffer
were added to `Simulate`, then exposed to QML through the
`MujocoQuickItem::statusOverlayVisible` / `statusOverlayText` properties.

[See `patches/status-overlay.patch`](patches/status-overlay.patch) — 6 change sites in total (4 in `simulate.cc`, 2 in `simulate.h`).

### Upgrade Steps

Both patches touch `simulate/simulate.cc` (and `status-overlay.patch` also modifies
`simulate/simulate.h`). The files in `patches/` always target the **currently vendored**
release and embed its directory name (`mujoco-3.16.0-windows-x86_64/...`), so
`git apply --directory=...` does **not** work — rewrite the version prefix into temporary
copies and apply from the repository root. Patches for older releases are kept under
`patches/<version>/`.

1. Place the new `mujoco-X.Y.Z-windows-x86_64/` directory alongside this repository and update `MUJOCO_DIR` in `src/qmujocoscene.pri`.
2. From the repository root, run (replace `X.Y.Z` with the actual new version):
   ```bash
   sed 's/mujoco-3\.16\.0-windows-x86_64/mujoco-X.Y.Z-windows-x86_64/g' \
       patches/status-overlay.patch        > /tmp/status-overlay.patch
   sed 's/mujoco-3\.16\.0-windows-x86_64/mujoco-X.Y.Z-windows-x86_64/g' \
       patches/user-scn-managed-mode.patch > /tmp/user-scn-managed-mode.patch

   git apply --ignore-whitespace /tmp/status-overlay.patch
   git apply --ignore-whitespace /tmp/user-scn-managed-mode.patch
   ```
   `--ignore-whitespace` is required because upstream runs clang-format across releases,
   which realigns identifiers and re-wraps long calls; the change sites themselves do not
   move. Two further caveats:
   - The Windows zip ships `simulate/*` with CRLF; this repository normalizes the vendored
     copies to LF before generating/applying patches, otherwise `git apply` rejects the
     context wholesale. (GitHub raw sources are LF already.)
   - If `git apply` still refuses a hunk, use `git apply --reject` and merge the leftovers
     in `*.rej` by hand against the change sites below.

3. `patches/status-overlay.patch` — **6 change sites** (4 in `simulate.cc`, 2 in `simulate.h`):
   - `simulate.h`: add the `status_overlay` field below `pause_update`; add the `status_overlay_text` field below `load_error`.
   - `simulate.cc`: add `UpdateStatusOverlayText()` after `zoom_increment`; call it at the start of `Render()`; gate both overlay-drawing calls behind the `status_overlay` toggle.

4. `patches/user-scn-managed-mode.patch` — **1 change site**:
   - `simulate.cc` `Sync()`: in the non-passive branch (`if (!is_passive_)`), after
     `mjv_updateScene(...)`, append `user_scn`'s geoms to `scn` and sync its rendering
     flags (mirroring the logic the passive branch already has natively), so that
     visual-only primitives injected via `Simulate::user_scn` are rendered in managed
     mode.