# QMuJoCoScene

[English](README.md) | **中文**

![snapshot](assets/QMuJoCoScene.jpg)

将 [MuJoCo](https://github.com/google-deepmind/mujoco) 官方 [`Simulate`](https://github.com/google-deepmind/mujoco/tree/main/simulate) 查看器以 QML 组件的形式嵌入 Qt Quick 应用的集成库。无需 GLFW，直接在 QML 场景中运行完整的 MuJoCo 物理仿真与交互式 3D 渲染。

## 效果

https://github.com/user-attachments/assets/49a18818-608c-457d-b89a-a16b8b40a035

![snapshot](assets/snapshot.png)

![snapshot](assets/pointCloud.png)

![gizmo](assets/gizmo.png)

## 特性

- **零 GLFW 依赖**：用 `QtPlatformUIAdapter` 替换官方 `GlfwAdapter`，所有 OpenGL 上下文、事件均由 Qt 管理。
- **QML 原生组件**：`MujocoView` 继承 `QQuickFramebufferObject`，可与任意 QML 布局、锚点、动画无缝组合。
- **跨上下文共享纹理**：MuJoCo 渲染线程持有私有 `QOffscreenSurface` + `QOpenGLContext`；渲染结果通过 `Qt::AA_ShareOpenGLContexts` 共享的 GL 纹理传递给 Qt Quick scenegraph，无像素级 CPU 回读。
- **帧节拍同步**：MuJoCo 渲染线程严格等待 Qt Quick scenegraph 取走上一帧后再进入下一次 `mjr_render`，避免以 GPU 极限速率生成被丢弃的帧，大窗口下交互保持流畅。
- **三线程架构**：渲染线程、物理仿真线程、Qt 主线程各司其职，互不阻塞。
- **拖拽加载模型**：直接将 `.xml` / `.mjb` 文件拖入窗口即可热切换模型。
- **独立 GPU 优先**：导出 `NvOptimusEnablement` / `AmdPowerXpressRequestHighPerformance` 符号，在双显卡笔记本上自动选用独立 GPU。
- **物体运动轨迹可视化**：`MujocoQuickItem` 提供的 `addTrajectory` / `setTrajectoryTrackedSite` 等接口（见 [`MujocoQuickItem.h`](https://github.com/G-Yong/QMuJoCoScene/blob/master/src/MujocoQuickItem.h)），允许用户在 QML 端创建和管理轨迹对象，实时可视化指定物体的运动轨迹（动态刷新）。`useLine=true`（默认）的线段走 **GPU 叠加层**：每条轨迹各自持有顶点缓冲并**增量追加**（追加一个点不再重建整条），渲染时每条轨迹一次 `GL_LINES`，线段数量只增加顶点数、不增加 draw call；叠加层按 MuJoCo 的场景视口剪裁（不会盖住 UI 侧栏），与场景共用深度缓冲、遮挡正确（不参与地面倒影）。`useLine=false` 的胶囊仍走 MuJoCo 场景图元，受光照/阴影/倒影。
- **拖动示教 gizmo（6-DoF）**：在指定 site（默认 `tcp`）上叠加 rviz 风格的交互手柄（3 个旋转环 + 6 根平移箭头 + 3 个平面拖动块）。`gizmoToolAligned` 切换世界轴 / 工具坐标系对齐，`gizmoConstantScreenSize` + `gizmoScreenSizePx` 让手柄在屏幕上恒定大小，`gizmoAlwaysOnTop` 使其不被场景遮挡。拖动时连续发出 `gizmoPoseEdited(position, orientation)`（位置米 / 世界系四元数），由上层决定如何落点（如 IK）。
- **表面吸附**：拖动时按住 `Ctrl`（或打开 `gizmoSnapAlwaysOn`）可把 TCP **位置**吸附到最近的物体表面，姿态保持不变。`gizmoSnapThreshold`（米，默认 0.010）内进入吸附，拖离 2× 才脱开；自动排除当前示教机器人自身的连杆与工具；支持 `plane` / `box` / `sphere` / `cylinder` / `capsule` / `ellipsoid` / `mesh` 七类几何。`snapSelfTest()` 返回空串表示几何自检通过。
- **附加轴 gizmo（变位机）**：`setAdditionalAxes({...})` 给机器人本体之外的 `hinge` / `slide` 关节挂上旋转环或平移箭头，拖动**直接写 qpos**、不经逆解，适合变位机等外部轴。
- **接触点标记与轮廓描边**：`contacts` 属性配合 `setContactMarkersEnabled` 系列接口把 MuJoCo 接触点画成屏幕标记（模式 / 像素直径 / 填充与描边颜色 / 闪烁频率）；`setOutlineEnabled` 系列给物体描边（颜色、像素宽、折痕角、深度阈值）。
- **仿真历史回放与场景编辑**：`historyCapacity` / `historyDepth` / `historyScrubIndex` + `seekHistory(i)` 可回看任意历史时刻的 qpos；`addVisualPrimitive` / `setObjectPosition` / `setObjectSize` / `addStaticObstacle` 可在运行时增删与摆动物体；`cameraState()` / `setCameraState()` 配合 `cameraTransitionDuration` 保存并带动画恢复视角。
- **点云渲染**：通过 GPU `GL_POINTS` 叠加层实现高性能点云可视化，共享 MuJoCo 渲染帧缓冲的深度缓冲（reverse-Z），与场景几何正确互遮挡。一次 draw call，百万级点。支持四种渲染样式：`PointStylePixel`（固定像素）、`PointStyleSquare`（世界尺寸方形）、`PointStyleCircle`（世界尺寸圆形）、`PointStyleSphere`（世界尺寸、球面着色 billboard）。支持逐点颜色、统一颜色、地面倒影（仿 MuJoCo 反射地面）。
- **点云碰撞检测**：点云数据通过 `pointCloudPoints()` 等线程安全访问器暴露给外部碰撞库（如 [coal](https://github.com/coal-library/coal)），外部库的接触结果经 `withMutableSimulation()` 写回 MuJoCo。详见 `demo/pointcloudcollision.{h,cpp}` 示例。提供高效 C++ 扁平数组接口（`setPointCloudData`，避免 QVariant 装箱开销）和 QML 友好的 QVariant 接口（`addPointCloud` / `updatePointCloudPoints` / `setPointCloudColors`）。

## 架构

```
Qt 主线程
└── MujocoView (QQuickFramebufferObject / QML 组件)
        │  鼠标 / 键盘 / 滚轮事件 → PostXxx() → 事件队列
        │
        ├── 渲染线程  (QOffscreenSurface + 私有 QOpenGLContext)
        │       └── mujoco::Simulate::RenderLoop()
        │               └── mjr_render → con_.offFBO (multisample)
        │               └── SwapBuffers: blit → 共享 GL 纹理 → glFlush
        │               └── 等待 scenegraph 消费信号（帧节拍）
        │
        ├── 物理线程
        │       └── mj_step / mj_forward 循环
        │
        └── Qt Quick scenegraph 渲染线程
                └── MujocoFboRenderer::render()
                        └── 将共享纹理 blit 到 Quick FBO → 发出消费信号
```

| 类 | 职责 |
|---|---|
| `MujocoQuickItem` | QML 可用的 `QQuickFramebufferObject`，管理生命周期、输入事件转发 |
| `MujocoFboRenderer` | scenegraph 渲染线程端：把共享纹理 blit 到 Quick 提供的 FBO |
| `QtPlatformUIAdapter` | 实现 `mujoco::PlatformUIAdapter`：offscreen FBO 管理、共享纹理创建、帧节拍 CV、事件队列 |

`MujocoQuickItem.h` 是可交付给外部客户的公共头文件。它只包含 Qt / C++ 标准库头，以及轻量的 `IMujocoHost.h`、`simulationtypes.h`，不包含 MuJoCo 或 `simulate` 目录下的头文件；需要 `mjModel` / `mjData` 的高级回调接口仅在头文件中前向声明类型。真正依赖 MuJoCo 的 `QtPlatformUIAdapter.h`、`simulate.h`、`mujoco.h` 只在实现文件或内部适配器头中使用。

### 关键设计说明

| 问题 | 解决方案 |
|---|---|
| `con_.offColor_r` 是 renderbuffer，不能跨 context 共享也不能作为纹理采样 | 适配器自行创建 `GL_TEXTURE_2D` + 配套 FBO，在 `SwapBuffers` 里把 multisample offFBO blit 解析到该纹理 |
| `QOpenGLContext` / `QOffscreenSurface` 在渲染线程结束后线程亲和性失效 | 渲染线程退出前调用 `moveToThread(nullptr)` 交出所有权，主线程 `stop()` 再 `moveToThread(currentThread())` 后删除 |
| 大窗口下旋转 / 移动场景卡顿 | `condition_variable` 帧节拍：每帧渲染后等待 scenegraph 消费，使 mjr 循环速率自动与显示器刷新率对齐 |
| 轨迹越长帧率越低 | `useLine=true` 的轨迹不进 `user_scn`：每条轨迹各自持有顶点缓冲、追加点增量更新，每条轨迹一次 `GL_LINES`。（MuJoCo 逐 geom 提交、开反射时整场景再画一遍，旧实现每帧成本随线段数线性增长。）`useLine=false` 的胶囊仍写进场景，受光照/阴影/倒影 |

## 依赖

| 组件 | 版本 |
|---|---|
| Qt | 5.15.2（需含 `quick`、`opengl` 模块）|
| MuJoCo | 3.16.0 Windows x86_64 |
| 编译器 | MSVC 2019 64-bit（`/utf-8`）|
| OpenGL | 3.3 Compatibility Profile |

## 快速开始

**1. 克隆并配置路径**

在 `demo/main.cpp` 中将 `initialXmlPath` 改为你自己的模型路径：

```cpp
engine.rootContext()->setContextProperty(
    "initialXmlPath",
    QStringLiteral("path/to/your/model.xml"));
```

**2. 用 Qt Creator 打开**

打开 `demo/demo.pro`，选择 `Desktop Qt 5.15.2 MSVC2019 64bit` Kit，直接构建运行。

**3. 双显卡笔记本**

`main.cpp` 顶部已导出 `NvOptimusEnablement` 和 `AmdPowerXpressRequestHighPerformance` 符号，NVIDIA / AMD 驱动会自动将本进程切至独立 GPU。

将此代码段复制到你自己项目的 `main.cpp` 顶部（必须在主可执行文件中，静态库 / DLL 中无效）：

```cpp
#if defined(_WIN32)
extern "C" {
    __declspec(dllexport) unsigned long NvOptimusEnablement = 0x00000001;
    __declspec(dllexport) int AmdPowerXpressRequestHighPerformance = 1;
}
#endif
```

## 在自己的项目中使用

**C++ 端**：在 `.pro` 文件中引入，并在 `main()` 里注册 QML 类型：

```qmake
include(path/to/src/qmujocoscene.pri)
```

```cpp
// main.cpp
#include "MujocoQuickItem.h"

QGuiApplication::setAttribute(Qt::AA_UseDesktopOpenGL);
QGuiApplication::setAttribute(Qt::AA_ShareOpenGLContexts); // 必须

// QML 模块名（URI）可任意指定，只要与 .qml 里的 import 一致即可
qmlRegisterType<MujocoQuickItem>("Mujoco", 1, 0, "MujocoView");
```

**QML 端**：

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

**C++ 热切换模型**（线程安全）：

```cpp
// 从 QML 场景取回 MujocoView 实例（objectName 需与 .qml 中的一致）
auto *mujocoViewItem =
    engine.rootObjects().first()->findChild<MujocoQuickItem*>("mujocoView");
if (mujocoViewItem)
    mujocoViewItem->loadScene("new_model.xml");
```

**QML 拖拽加载**：demo 中的 `DropArea` 示例可直接复用，将 `.xml` / `.mjb` 拖入窗口即可切换。

## 拖动示教（gizmo）与表面吸附

`MujocoQuickItem` 内置一个 rviz 风格的 6-DoF 交互手柄，叠加在指定 site（默认 `tcp`）上，
拖动结果以信号形式交回给上层 —— 库本身不做逆解，怎么用由你决定。

```qml
MujocoView {
    id: view

    gizmoVisible: true           // 显示手柄（跟踪 site "tcp"）
    gizmoToolAligned: true       // 手柄对齐工具坐标系（false = 世界轴）
    gizmoAlwaysOnTop: true       // 不被场景物体遮挡
    gizmoScreenSizePx: 320       // 手柄在屏幕上的直径（像素，恒定大小）

    gizmoSnapEnabled: true       // 按住 Ctrl 时把 TCP 位置吸附到物体表面
    gizmoSnapAlwaysOn: false     // true = 不用按 Ctrl 也吸附
    gizmoSnapThreshold: 0.010    // 吸附距离（米），拖离 2 倍距离才脱开

    onGizmoPoseEdited: function(position, orientation) {
        // position: 世界系位置（米）；orientation: 世界系四元数
        // 在这里做 IK / 碰撞检查 / 记录示教点……
        solveAndApply(position, orientation)
    }
}
```

几个要点：

- **只有位置会被吸附**，姿态保持拖动时的值（需要时用旋转环自己调）。
- 吸附目标自动排除**当前示教机器人自身**（含工具）的整棵子树，其余（地面、工件、障碍物、其它机器人）都可吸。
- `Ctrl` 是瞬时触发键，可在拖动过程中按下/松开立即生效（不需要动鼠标）；
  若希望整个示教过程都吸，把 `gizmoSnapAlwaysOn` 设为 `true`。
- 几何正确性可用 `snapSelfTest()` 自检：返回空串 = 通过（覆盖七类 geom、子树排除、回差规则）。
- 附加轴（变位机）另有一套 gizmo：`setAdditionalAxes(["joint_ext1", "joint_ext2"])`，
  拖动直接写 `qpos`，不走逆解，也不参与吸附。

## 模型库

MuJoCo 官方提供了丰富的示例模型，可在 [MuJoCo 模型库](https://mujoco.readthedocs.io/en/stable/models.html) 中找到。

---

## 对 MuJoCo vendored 源码的补丁说明

> 升级 `mujoco-*-windows-x86_64` 时，需将以下改动重新应用到新版本对应文件。

### 背景

中上方的 `PAUSE / LOADING...` 覆盖文字由官方 `simulate.cc::Simulate::Render()` 直接调用
`mjr_overlay(mjFONT_BIG, mjGRID_TOP, ...)` 绘制进离屏 FBO，无法在封装层拦截。
为此给 `Simulate` 添加了 `status_overlay` 开关与 `status_overlay_text` 只读缓冲，
再通过 `MujocoQuickItem::statusOverlayVisible` / `statusOverlayText` 属性暴露给 QML。

[补丁请查看 `patches/status-overlay.patch`](patches/status-overlay.patch)，共 6 处改动（`simulate.cc` 4 处、`simulate.h` 2 处）

### 升级步骤

两个补丁都作用于 `simulate/simulate.cc`（其中 `status-overlay.patch` 还会改
`simulate/simulate.h`）。`patches/` 里的补丁**始终对应当前 vendored 的那个版本**，
路径里写死的是它的目录名（`mujoco-3.16.0-windows-x86_64/...`），所以
`git apply --directory=...` **不适用**——应把版本前缀改写进临时副本后在仓库根目录应用；
旧版本的补丁保留在 `patches/<version>/` 下。

1. 将新版 `mujoco-X.Y.Z-windows-x86_64/` 目录放到本仓库同级目录，更新 `src/qmujocoscene.pri` 中的 `MUJOCO_DIR`。
2. 在仓库根目录执行（把 `X.Y.Z` 换成实际新版本号）：
   ```bash
   sed 's/mujoco-3\.16\.0-windows-x86_64/mujoco-X.Y.Z-windows-x86_64/g' \
       patches/status-overlay.patch        > /tmp/status-overlay.patch
   sed 's/mujoco-3\.16\.0-windows-x86_64/mujoco-X.Y.Z-windows-x86_64/g' \
       patches/user-scn-managed-mode.patch > /tmp/user-scn-managed-mode.patch

   git apply --ignore-whitespace /tmp/status-overlay.patch
   git apply --ignore-whitespace /tmp/user-scn-managed-mode.patch
   ```
   必须带 `--ignore-whitespace`：上游每个版本都会跑 clang-format，会重新对齐变量名、
   重排长调用的换行，但改动点本身没移动。另有两点要注意：
   - 上游 Windows zip 里的 `simulate/*` 是 CRLF；本仓库在生成/应用补丁前统一归一化成 LF，
     否则 `git apply` 会因上下文整块不匹配而失败（GitHub raw 源本来就是 LF）。
   - 若仍有 hunk 被拒，用 `git apply --reject`，再按下面的改动点手工合并 `*.rej`。

3. `patches/status-overlay.patch`，共 **6 处改动**（`simulate.cc` 4 处、`simulate.h` 2 处）：
   - `simulate.h`：在 `pause_update` 下方加 `status_overlay` 字段；在 `load_error` 下方加 `status_overlay_text` 字段。
   - `simulate.cc`：在 `zoom_increment` 之后加 `UpdateStatusOverlayText()` 函数；在 `Render()` 开头调用它；将两处绘制 overlay 的代码改为受 `status_overlay` 开关控制。

4. `patches/user-scn-managed-mode.patch`，共 **1 处改动**：
   - `simulate.cc` 的 `Sync()`：在非 passive 分支（`if (!is_passive_)`）里 `mjv_updateScene(...)`
     之后，追加把 `user_scn` 的几何体并入 `scn`、并同步其渲染 flag 的代码（与 passive
     分支已有的原生逻辑一致），使 managed 模式下经 `Simulate::user_scn` 注入的纯可视
     图元能被渲染。