#pragma once
// ---------------------------------------------------------------------------
// MujocoQuickItem
//
// 基于 QQuickFramebufferObject 的 QML 集成点，把 mujoco::Simulate 的渲染
// 输出搬到 Qt Quick scenegraph：
//
//   Mujoco 渲染线程 (QOffscreenSurface)
//      └─ Simulate::RenderLoop()
//             └─ mjr_render → con.offFBO (multisample)
//             └─ SwapBuffers (我们改成) blit 到 con.offFBO_r → 通知主线程
//   ↓ 跨 context 共享纹理 (Qt::AA_ShareOpenGLContexts)
//   Qt Quick scenegraph 渲染线程
//      └─ MujocoFboRenderer::render()
//             └─ glBlitFramebuffer 把共享纹理拷贝到 Quick 提供的 FBO
//
// 使用：
//   - QML: import 后实例化 MujocoView，通过 xmlPath 或 loadScene 加载模型
//   - C++: 也可作为 QQuickItem 嵌入；Widget 工程通过 QQuickWidget 集成
// ---------------------------------------------------------------------------

#include <QQuickFramebufferObject>
#include <QString>
#include <QStringList>
#include <QSize>
#include <QVariant>
#include <QVector>
#include <QVector4D>
#include <QQuaternion>
#include <QMatrix4x4>
#include <QPointF>
#include <QColor>
#include <QPoint>
#include <QtCore/qglobal.h>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "IMujocoHost.h"
#include "DragTeachGizmo.h"
#include "AxisGizmo.h"
#include "OutlineTypes.h"
#include "simulationtypes.h"

class QOpenGLContext;
class QOffscreenSurface;

struct mjModel_;
typedef mjModel_ mjModel;
struct mjData_;
typedef mjData_ mjData;
struct mjContact_;
typedef mjContact_ mjContact;
struct mjPreContact_;
typedef mjPreContact_ mjPreContact;
struct mjSpec_;
typedef mjSpec_ mjSpec;
struct mjvScene_;
typedef mjvScene_ mjvScene;
namespace mujoco { class Simulate; }
namespace mjqt { class QtPlatformUIAdapter; }

class PointCloudRenderer;
class OutlineRenderer;

#ifndef MUJOCOQUICKITEM_EXPORT
#  define MUJOCOQUICKITEM_EXPORT
#endif

// https://www.zhihu.com/people/darboy/posts 这些教程好像不错，还有代码仓库：https://github.com/LitchiCheng/mujoco-learning

class MUJOCOQUICKITEM_EXPORT MujocoQuickItem : public QQuickFramebufferObject, public mjqt::IMujocoHost {
    Q_OBJECT
    Q_PROPERTY(QString xmlPath READ xmlPath WRITE setXmlPath NOTIFY xmlPathChanged)
    Q_PROPERTY(bool simulationRunning READ simulationRunning WRITE setSimulationRunning NOTIFY simulationRunningChanged)
    Q_PROPERTY(bool helpVisible READ helpVisible WRITE setHelpVisible NOTIFY helpVisibleChanged)
    Q_PROPERTY(bool infoVisible READ infoVisible WRITE setInfoVisible NOTIFY infoVisibleChanged)
    Q_PROPERTY(bool profilerVisible READ profilerVisible WRITE setProfilerVisible NOTIFY profilerVisibleChanged)
    Q_PROPERTY(bool sensorVisible READ sensorVisible WRITE setSensorVisible NOTIFY sensorVisibleChanged)
    Q_PROPERTY(bool pauseUpdateEnabled READ pauseUpdateEnabled WRITE setPauseUpdateEnabled NOTIFY pauseUpdateEnabledChanged)
    Q_PROPERTY(bool fullscreenRequested READ fullscreenRequested WRITE setFullscreenRequested NOTIFY fullscreenRequestedChanged)
    Q_PROPERTY(bool orthographicCamera READ orthographicCamera WRITE setOrthographicCamera NOTIFY orthographicCameraChanged)
    Q_PROPERTY(bool vSyncEnabled READ vSyncEnabled WRITE setVSyncEnabled NOTIFY vSyncEnabledChanged)
    Q_PROPERTY(bool busyWaitEnabled READ busyWaitEnabled WRITE setBusyWaitEnabled NOTIFY busyWaitEnabledChanged)
    Q_PROPERTY(bool leftUiVisible READ leftUiVisible WRITE setLeftUiVisible NOTIFY leftUiVisibleChanged)
    Q_PROPERTY(bool rightUiVisible READ rightUiVisible WRITE setRightUiVisible NOTIFY rightUiVisibleChanged)
    Q_PROPERTY(bool statusOverlayVisible READ statusOverlayVisible WRITE setStatusOverlayVisible NOTIFY statusOverlayVisibleChanged)
    Q_PROPERTY(QString statusOverlayText READ statusOverlayText NOTIFY statusOverlayTextChanged)
    Q_PROPERTY(QString modelTitle READ modelTitle NOTIFY modelTitleChanged)
    Q_PROPERTY(QVariantList contacts READ contacts NOTIFY contactsChanged)
    Q_PROPERTY(int cameraTransitionDuration READ cameraTransitionDuration WRITE setCameraTransitionDuration NOTIFY cameraTransitionDurationChanged)
    // 仿真回放（历史滚动缓冲）：见 seekHistory() / historyScrubIndex。
    Q_PROPERTY(int historyCapacity READ historyCapacity NOTIFY historyCapacityChanged)
    Q_PROPERTY(int historyDepth READ historyDepth NOTIFY historyDepthChanged)
    Q_PROPERTY(int historyScrubIndex READ historyScrubIndex NOTIFY historyScrubIndexChanged)
    // 拖动示教 gizmo（见文件末 GizmoState 说明）。
    Q_PROPERTY(bool gizmoVisible READ gizmoVisible WRITE setGizmoVisible NOTIFY gizmoVisibleChanged)
    Q_PROPERTY(bool gizmoDragging READ gizmoDragging NOTIFY gizmoDraggingChanged)
    // gizmo 手柄对齐坐标系：false=世界坐标轴（默认），true=工具坐标系（跟随 TCP 姿态）。
    Q_PROPERTY(bool gizmoToolAligned READ gizmoToolAligned WRITE setGizmoToolAligned NOTIFY gizmoToolAlignedChanged)
    // gizmo 恒定屏幕尺寸：true（默认）= 相机拉远/拉近时自动换算 world 尺寸，屏幕上看起来
    // 大小不变（**最大的旋转环**直径恒为 gizmoScreenSizePx 像素）；false = 用 setGizmoSize()
    // 给的固定世界尺寸（拉近就变大、拉远就变小，远了会看不清）。
    Q_PROPERTY(bool gizmoConstantScreenSize READ gizmoConstantScreenSize WRITE setGizmoConstantScreenSize NOTIFY gizmoConstantScreenSizeChanged)
    // 恒定屏幕尺寸下 gizmo 的屏幕跨度（像素）：取三个旋转环里投影最大的那个，其椭圆长轴
    //（即直径）恒为这个值。单位是 item 逻辑像素，与命中测试同一坐标系。默认 120。
    Q_PROPERTY(double gizmoScreenSizePx READ gizmoScreenSizePx WRITE setGizmoScreenSizePx NOTIFY gizmoScreenSizePxChanged)
    // gizmo 一直显示在最前面：true（默认）= gizmo 的线框画在所有物体之上、不被遮挡
    //（画进 user_scn 的副本被撤下，改由一个关掉深度测试的叠加层绘制）；false = 和普通
    // 几何一样参与深度、会被前景物体挡住。仅线框模式（kGizmoWireframe，默认开）下生效。
    Q_PROPERTY(bool gizmoAlwaysOnTop READ gizmoAlwaysOnTop WRITE setGizmoAlwaysOnTop NOTIFY gizmoAlwaysOnTopChanged)
    // 表面吸附：拖动时把 TCP **位置**吸附到最近的物体表面（姿态不变）。
    // gizmoSnapEnabled = 功能总开关（默认 true）；按住 Ctrl 时生效。
    // gizmoSnapAlwaysOn = 无需按 Ctrl 也吸附（默认 false）。
    // gizmoSnapThreshold = 进入吸附的距离（米，默认 0.010 = 10 mm），脱开阈值 = 2×。
    Q_PROPERTY(bool gizmoSnapEnabled READ gizmoSnapEnabled WRITE setGizmoSnapEnabled NOTIFY gizmoSnapEnabledChanged)
    Q_PROPERTY(bool gizmoSnapAlwaysOn READ gizmoSnapAlwaysOn WRITE setGizmoSnapAlwaysOn NOTIFY gizmoSnapAlwaysOnChanged)
    Q_PROPERTY(double gizmoSnapThreshold READ gizmoSnapThreshold WRITE setGizmoSnapThreshold NOTIFY gizmoSnapThresholdChanged)
    // TCP 世界位置（米）—— 模型加载后每帧刷新（不依赖 gizmo 可见性）。姿态不对外
    // 暴露；设位置用下面的 setTcpPosition()（走 IK）。
    Q_PROPERTY(QVector3D tcpPosition READ tcpPosition NOTIFY tcpPositionChanged)
    // ------------------------------------------------------------------
    // 实时关节值（结构化，给界面控件绑定用）
    // ------------------------------------------------------------------
    // 只列 hinge / slide 关节（模型索引序；ball/free 的 qpos 是多维的，跳过）。
    // jointNames 与 jointValues 一一对应。hinge 的单位由 jointValuesDegrees 决定
    //（true=度 / false=弧度），slide 恒为米；要原始弧度用 jointPosition(i)。
    // 名字或值变化时发 jointValuesChanged（值没变不发，静止时不刷 UI）。
    Q_PROPERTY(QStringList jointNames READ jointNames NOTIFY jointValuesChanged)
    Q_PROPERTY(QVariantList jointValues READ jointValues NOTIFY jointValuesChanged)
    // 关节值的角度单位：true（默认）= 度，false = 弧度。只影响 jointValues/
    // jointValueByName（jointPosition() 始终返回原始弧度/米）。
    Q_PROPERTY(bool jointValuesDegrees READ jointValuesDegrees WRITE setJointValuesDegrees NOTIFY jointValuesDegreesChanged)
public:
    enum PrimitiveType {
        PrimitiveBox = 0,
        PrimitiveSphere,
        PrimitiveCapsule,
        PrimitiveCylinder,
        PrimitiveEllipsoid
    };
    Q_ENUM(PrimitiveType)

    // 点云中单个点的渲染样式（参考 RViz 点云显示，全部是正对相机的 point sprite，
    // 由 GPU 的 GL_POINTS 叠加层绘制，可承载百万级点）：
    //   PointStylePixel  —— 固定屏幕像素大小，最快；pointSize 单位为像素。
    //   PointStyleSquare —— 世界尺寸方片，随距离透视缩放；pointSize 单位为米（半边长）。
    //   PointStyleCircle —— 世界尺寸圆片，正对相机；pointSize 单位为米（半径）。
    //   PointStyleSphere —— 世界尺寸、正对相机、带球面着色（RViz 的 Spheres/Billboards）；
    //                       pointSize 单位为米（半径）。
    enum PointCloudStyle {
        PointStylePixel = 0,
        PointStyleSquare,
        PointStyleCircle,
        PointStyleSphere
    };
    Q_ENUM(PointCloudStyle)

    explicit MujocoQuickItem(QQuickItem *parent = nullptr);
    ~MujocoQuickItem() override;

    Renderer* createRenderer() const override;

    // QML / C++ 接口
    QString xmlPath() const { return m_xmlPath; }
    void    setXmlPath(const QString& path);

    // 场景生命周期 ---------------------------------------------------------
    // loadScene: 从磁盘加载 .xml / .mjb 场景；
    //   (GL context / 渲染线程 / 物理线程)。返回值表示请求是否被接受 (同步
    //   阶段的输入校验)，实际加载结果通过 sceneLoaded / sceneLoadFailed
    //   信号异步通知。
    Q_INVOKABLE bool loadScene(const QString& filename);
    // loadSceneFromData: 从内存缓冲加载场景，不落盘。format 指定数据格式，
    //   可取 "xml" 或 "mjb"：xml 走 mj_parseXMLString + mj_compile，
    //   mjb 走 mj_loadModelBuffer。XML 里引用的 mesh/texture 仍按其中 file=
    //   指向的路径从磁盘读取（本工程生成的是绝对路径）。
    Q_INVOKABLE bool loadSceneFromData(const QByteArray& data,
                                       const QString& format = QStringLiteral("xml"));
    // loadSceneFromXml: QML 友好的便捷入口（QML 字符串 → UTF-8 缓冲）。
    Q_INVOKABLE bool loadSceneFromXml(const QString& xml);
    // closeScene: 关闭当前场景并释放渲染/物理线程及相关资源。
    Q_INVOKABLE void closeScene();
    // lastError: 最近一次加载失败的错误信息 (中文/英文均可，由底层提供)。
    Q_INVOKABLE QString lastError() const;
    // saveSceneAsXml: 将当前场景以 MJCF XML 格式写入 filename。
    //   先 mj_copyBack 把编译期模型上的运行时改动（拖动/摆放/缩放/新增物体）写回 mjSpec，
    //   再用 mj_saveXML 写出。同步执行：成功返回 true；失败返回 false，原因见 lastError()。
    //   注意：外部资源（mesh/纹理）不嵌入，仅保留引用路径；只有由 XML 加载的场景才有
    //   可编辑 spec（.mjb 场景会返回 false）。
    Q_INVOKABLE bool saveSceneAsXml(const QString& filename);
    // saveSceneAsMjb: 将当前已编译的模型以 MuJoCo 二进制格式（.mjb）写入 filename。
    //   完全自包含：内嵌所有 mesh/纹理数据，无需原始资源文件即可重新加载。
    Q_INVOKABLE bool saveSceneAsMjb(const QString& filename);

    // 向已加载的 XML 场景追加一个基础物体并重编译模型。
    // <worldbody>
    // <body name="box1" pos="0 0 0.5">
    //     <freejoint/>
    //     <inertial mass="1.0" pos="0 0 0" diaginertia="0.001 0.001 0.001"/>
    //     <geom type="box" size="0.1 0.1 0.1"/>
    // </body>
    // </worldbody>
    // type: PrimitiveBox、PrimitiveSphere、PrimitiveCapsule、PrimitiveCylinder 或 PrimitiveEllipsoid。
    // size: box 为半尺寸 xyz；sphere 为 x 半径；capsule/cylinder 为 x 半径、y 半长；
    //       ellipsoid 为 xyz 半径。freeJoint=true 时物体可自由运动。
    // 注意：.mjb 场景没有可编辑的 mjSpec，调用会返回 false。
    Q_INVOKABLE bool addPrimitive(PrimitiveType type,
                                  const QVector3D& position = QVector3D(0.0f, 0.0f, 0.5f),
                                  const QVector3D& size = QVector3D(0.1f, 0.1f, 0.1f),
                                  double mass = 1.0,
                                  bool freeJoint = true,
                                  const QString& name = QString());
    // 批量追加基础物体，只重编译一次；返回新增 bodyId 列表。
    Q_INVOKABLE QVariantList addPrimitives(const QVariantList& types,
                                           const QVariantList& positions,
                                           const QVariantList& sizes,
                                           double mass = 1.0,
                                           bool freeJoint = true,
                                           const QString& namePrefix = QString());

    // 使用 MuJoCo 官方 user_scn 追加仅用于渲染的可视化几何体。
    // 这些 geom 不参与碰撞/动力学，不会进入 objectCount()/objects()，也不会被保存到 .xml/.mjb。
    // 返回 user_scn 中的 geom 下标；失败返回 -1。
    Q_INVOKABLE int addVisualPrimitive(PrimitiveType type,
                                       const QVector3D& position = QVector3D(0.0f, 0.0f, 0.5f),
                                       const QVector3D& size = QVector3D(0.1f, 0.1f, 0.1f),
                                       const QVector4D& rgba = QVector4D(0.2f, 0.6f, 0.9f, 1.0f));
    // 批量追加可视化 geom；types 支持 PrimitiveType 枚举值，positions/sizes/rgba 支持 QVector3D/QVector4D 或数字列表。
    // 返回每个新增 geom 的 user_scn 下标；任一输入非法时返回空列表且不修改场景。
    Q_INVOKABLE QVariantList addVisualPrimitives(const QVariantList& types,
                                                 const QVariantList& positions,
                                                 const QVariantList& sizes,
                                                 const QVariantList& rgba = QVariantList());
    Q_INVOKABLE int visualPrimitiveCount() const;
    Q_INVOKABLE bool setVisualPrimitivePosition(int index, const QVector3D& position);
    Q_INVOKABLE bool setVisualPrimitiveSize(int index, const QVector3D& size);
    Q_INVOKABLE void clearVisualPrimitives();

    // 向 XML 场景追加静态碰撞障碍物并重编译模型。语义对应 MJCF worldbody/geom：
    // <worldbody>
    //   <geom name="obstacle1" type="box" pos="0 0 0.5"
    //         size="0.1 0.1 0.1"
    //         rgba="0.9 0.25 0.15 0.8"
    //         contype="1" conaffinity="1"/>
    // </worldbody>
    // mass=0、无 joint、contype/conaffinity 默认均为 1，可参与碰撞但不会被动力学推动。
    // 返回新增 bodyId；失败返回 -1。.mjb 场景没有可编辑 mjSpec，会返回 -1。
    Q_INVOKABLE int addStaticObstacle(PrimitiveType type,
                                      const QVector3D& position = QVector3D(0.0f, 0.0f, 0.5f),
                                      const QVector3D& size = QVector3D(0.1f, 0.1f, 0.1f),
                                      const QVector4D& rgba = QVector4D(0.9f, 0.25f, 0.15f, 0.8f),
                                      int contype = 1, // 位掩码，默认 1，表示与默认碰撞组发生碰撞；设置为 0 则不与任何物体发生碰撞。（允许我去碰别人）
                                      int conaffinity = 1,// 位掩码，默认 1，表示属于默认碰撞组；仅当其他物体的 contype 与该值的按位与非零时才发生碰撞。（允许别人来碰我）
                                      const QString& name = QString());
    // 批量追加静态障碍物，只重编译一次；返回新增 bodyId 列表。
    Q_INVOKABLE QVariantList addStaticObstacles(const QVariantList& types,
                                                const QVariantList& positions,
                                                const QVariantList& sizes,
                                                const QVariantList& rgba = QVariantList(),
                                                int contype = 1,
                                                int conaffinity = 1,
                                                const QString& namePrefix = QString());

    // ------------------------------------------------------------------
    // 轨迹（尾迹）可视化接口
    // ------------------------------------------------------------------
    // 用于绘制机械臂末端等运动轨迹。每条 trajectory 内部维护一个固定容量的
    // 点位环形队列：append 新点超过 maxPoints 时丢弃最老点，然后重建 N-1 段连线。
    // 轨迹仅用于渲染，不参与物理、不会保存到 .xml / .mjb。
    //
    // useLine = true  → 批量 GPU 线段叠加层（GL_LINES），width 单位为像素，永远朝向
    //                   相机。所有同线宽轨迹合成一次 draw call：线段数量再多也只有
    //                   O(线宽种数) 次提交（不进 user_scn，故不参与倒影/阴影）。
    // useLine = false → mjGEOM_CAPSULE，写进 user_scn 尾部（与 addVisualPrimitive
    //                   共用但占用尾部段，互不影响各自 index），width 单位为米
    //                   （胶囊半径），受光照/阴影/倒影。
    // 失败返回值：addTrajectory 返回 -1；其余 setter 返回 false（多数情况是
    // trajectoryId 不存在或场景未加载）。
    Q_INVOKABLE int addTrajectory(int maxPoints = 256,
                                  float width = 2.0f,
                                  const QVector4D& rgba = QVector4D(1.0f, 0.85f, 0.2f, 1.0f),
                                  bool useLine = true);
    Q_INVOKABLE bool removeTrajectory(int trajectoryId);
    Q_INVOKABLE void clearTrajectories();
    // 向指定轨迹追加一个采样点（世界坐标）。
    Q_INVOKABLE bool appendTrajectoryPoint(int trajectoryId, const QVector3D& point);
    // 抬笔：使该轨迹下一个入队的点与上一个点断开（不连线）。用于把工艺开→关
    // 之间的移动段与随后的新工艺段分隔，避免跨段假连线。
    Q_INVOKABLE bool breakTrajectory(int trajectoryId);
    // 清空指定轨迹的点位，但保留轨迹本体（仍可继续 append / 跟踪）。
    Q_INVOKABLE bool clearTrajectoryPoints(int trajectoryId);
    Q_INVOKABLE int  trajectoryCount() const;
    Q_INVOKABLE int  trajectoryPointCount(int trajectoryId) const;
    Q_INVOKABLE bool setTrajectoryVisible(int trajectoryId, bool visible);
    Q_INVOKABLE bool setTrajectoryColor(int trajectoryId, const QVector4D& rgba);
    Q_INVOKABLE bool setTrajectoryWidth(int trajectoryId, float width);
    Q_INVOKABLE bool setTrajectoryMaxPoints(int trajectoryId, int maxPoints);
    // 自动跟踪：每帧渲染回调中按当前 m, d 采样指定 body 的世界坐标（xpos）
    // 并 append 到该轨迹。bodyId < 0 表示关闭跟踪；minDistance > 0 时只有
    // 新点距上一点超过阈值才入队（避免静止时堆积重复点）。
    Q_INVOKABLE bool setTrajectoryTrackedBody(int trajectoryId,
                                              int bodyId,
                                              double minDistance = 0.0);
    // 自动跟踪：按 site 名采样其世界坐标（site_xpos）；适合直接绑定 TCP。
    // siteName 为空表示关闭跟踪。
    // site是body的附属物，通常用来标记末端执行器位置，例如 xml 中 link6 下的 tcp site：
    // <body name="link6" ...>
    //     ...
    //     <site name="tcp" pos="0 0 0.15" size="0.01" rgba="1 0 0 1"/>
    // </body>
    Q_INVOKABLE bool setTrajectoryTrackedSite(int trajectoryId,
                                              const QString& siteName,
                                              double minDistance = 0.0);
    // 返回当前模型里所有 site 的名字（按 site id 顺序）。site 与 body 的命名空间
    // 是分开的，objectInfo() 列出的 link1..link6 等是 body 名，不一定存在同名 site。
    // 用于配合 setTrajectoryTrackedSite 排查 / 选择 TCP。场景未加载时返回空列表。
    Q_INVOKABLE QStringList siteNames() const;

    // ------------------------------------------------------------------
    // 拖动示教 gizmo（6-DoF，仅在仿真停止时使用）
    // ------------------------------------------------------------------
    // 在 TCP（默认 site 名 "tcp"）上叠加一个 rviz 风格的 6 自由度交互 gizmo：
    // 三个轴（默认世界轴，见 gizmoToolAligned）的旋转环围成一圈，环内从 TCP 中心
    // 沿每个轴的正负方向各伸出一根平移箭头（共 6 根，整体落在旋转环内）；另外在
    // 两根正轴之间的对角方向上有三个平面拖动手柄（XY/YZ/ZX，各画成一个正方形
    // 外框），拖它们可以同时沿平面内两个轴移动。中心不画标记。圆环/箭头/平面手柄
    // 目前用 mjGEOM_LINE 线框绘制（见 .cpp 顶部 kGizmoWireframe，可切回实体）；
    // 线宽未选中 2px、悬停/拖动中 6px（kLineWidthPx / kLineWidthSelPx，单位为像素）。
    // 拖动时按屏幕投影解算目标世界位姿增量，通过 gizmoPoseEdited() 连续发出（位置单位：米；
    // 姿态：世界系四元数），由上层用 IK 落到关节。gizmo 只画进 user_scn，
    // 不参与物理/存档；仿真开始运行时自动隐藏。手柄默认只跟随 TCP 位置移动、
    // 与世界轴对齐（rviz 交互标记风格）；gizmoToolAligned=true 时改为跟随 TCP
    // 姿态旋转（工具坐标系）。
    bool gizmoVisible() const { return m_gizmo.visible(); }
    void setGizmoVisible(bool visible);
    // 主 gizmo 或附加轴 gizmo 任一在拖动。
    bool gizmoDragging() const { return m_gizmo.dragging() || m_axisGizmo.dragging(); }
    // 手柄对齐：false=世界轴（默认），true=工具坐标系（手柄随 TCP 姿态旋转）。
    bool gizmoToolAligned() const { return m_gizmo.toolAligned(); }
    void setGizmoToolAligned(bool aligned);
    // TCP 世界位置（米）。模型加载后每帧刷新。
    QVector3D tcpPosition() const { return m_gizmoPosWorld; }
    // 实时关节值（只含 hinge/slide，模型顺序）；jointNames 与 jointValues 一一对应。
    // 数据来自渲染线程每帧采样的 GUI 线程缓存，直接读即可。
    QStringList  jointNames() const;
    QVariantList jointValues() const;
    // 关节值的角度单位（true=度 / false=弧度；slide 恒为米）。
    bool jointValuesDegrees() const { return m_jointValuesDegrees; }
    void setJointValuesDegrees(bool deg);
    // 设定 gizmo 跟踪的 site 名（默认 "tcp"）。
    Q_INVOKABLE void setGizmoTrackedSite(const QString& siteName);
    // 设定 TCP **目标位置**（世界系，米）：姿态保持当前值不变，然后走与手动拖动 gizmo
    // 完全相同的那条路 —— 内部 emit gizmoPoseEdited(pos, ori)，由上层做 IK 并写关节。
    // 所以这里只是"设目标值"，能否到位由 IK 决定（不可解则原地不动）。
    // 返回 false = 场景未加载 / 拿不到参考 site 的姿态（无法构造目标位姿）。
    Q_INVOKABLE bool setTcpPosition(const QVector3D& position);
    // gizmo 手柄的世界尺寸（米），影响箭头长度/环半径与命中判定。
    // ⚠️ 只在 gizmoConstantScreenSize=false 时生效；恒定屏幕尺寸模式下改
    //    gizmoScreenSizePx（世界尺寸每帧按相机距离换算，这个值只被记下来备用）。
    Q_INVOKABLE void setGizmoSize(double worldSize);
    // 恒定屏幕尺寸开关与屏幕跨度（像素）。
    bool   gizmoConstantScreenSize() const { return m_gizmo.constantScreenSize(); }
    void   setGizmoConstantScreenSize(bool on);
    double gizmoScreenSizePx() const { return m_gizmo.screenSizePx(); }
    void   setGizmoScreenSizePx(double px);
    // gizmo 是否一直显示在最前面（不被物体遮挡），默认 true。
    bool   gizmoAlwaysOnTop() const { return m_gizmo.alwaysOnTop(); }
    void   setGizmoAlwaysOnTop(bool on);
    // 表面吸附（见 Q_PROPERTY 注释）。阈值单位米（与 setGizmoSize 等一致），脱开阈值 = 2×；
    // 吸附只在平移箭头 / 平面拖动时生效（旋转拖动不改位置，无需吸附）。
    bool   gizmoSnapEnabled() const { return m_gizmo.snapEnabled(); }
    void   setGizmoSnapEnabled(bool on);
    bool   gizmoSnapAlwaysOn() const { return m_gizmo.snapAlwaysOn(); }
    void   setGizmoSnapAlwaysOn(bool on);
    double gizmoSnapThreshold() const { return m_gizmo.snapThreshold(); }
    void   setGizmoSnapThreshold(double meters);
    // 吸附几何求解的自检：返回空串 = 通过，否则为失败描述（含 plane/box/sphere/
    // cylinder/capsule/ellipsoid/mesh 的最近点、机器人子树排除、回差规则）。
    Q_INVOKABLE QString snapSelfTest() const;
    // 附加轴 / 变位机 gizmo：控制机器人本体之外的单自由度关节（hinge 旋转 / slide 平移）。
    // 拖动**直接改该关节 qpos，不做逆解**；显示与否跟随主 gizmo（gizmoVisible）。
    // jointNames = 要挂 gizmo 的关节名列表；空列表 = 关闭。关节类型自动按模型判定。
    Q_INVOKABLE void setAdditionalAxes(const QStringList& jointNames);
    // 上层在 gizmoPoseEdited() 槽内回调：报告刚给出的位姿 IK 是否可解。
    // 不可解不会打断拖动（手柄始终跟手），只决定松手时 gizmo 回弹到哪。
    Q_INVOKABLE void reportGizmoEditSolvable(bool solvable);

    // ------------------------------------------------------------------
    // 点云（point cloud）可视化接口
    // ------------------------------------------------------------------
    // MuJoCo 原生不支持点云。这里用 GPU 的 GL_POINTS 叠加层把点云直接画进
    // MuJoCo 的离屏帧缓冲（共享其深度缓冲 → 与场景正确互遮挡），一个点云一次
    // draw call，可承载百万级点。点云仅用于渲染，不参与物理、不会保存到
    // .xml / .mjb，与 addVisualPrimitive / 轨迹各自独立。
    //
    // 碰撞：本类不在 MuJoCo 内部对点云做碰撞。点云数据通过 pointCloudPoints()
    // 等线程安全访问器暴露给外部碰撞库（如 coal）；外部库算出的接触结果可经由
    // withMutableSimulation() 等机制写回 MuJoCo（见 demo/pointcloudcollision）。
    //
    // 高效写入（推荐，3D 传感器 → C++）：用 setPointCloudData() 传扁平 float 数组，
    // 直接上传 GPU，避免 QVariant 装箱开销。QVariant 接口（addPointCloud 的 points
    // 参数 / updatePointCloudPoints / setPointCloudColors）保留给 QML 与小点云。
    //
    // points 输入（QVariant 形式）支持：
    //   1. QVector3D 列表（或每个元素是 [x,y,z] 子列表）；
    //   2. 扁平数字列表 [x0,y0,z0, x1,y1,z1, ...]，长度须为 3 的倍数。
    //
    // 失败返回值：addPointCloud 返回 -1；其余 setter 返回 false（多为 cloudId 不存在
    // 或场景未加载）。
    Q_INVOKABLE int addPointCloud(const QVariant& points = QVariantList(),
                                  float pointSize = 3.0f,
                                  PointCloudStyle style = PointStylePixel,
                                  const QVector4D& rgba = QVector4D(0.2f, 0.8f, 1.0f, 1.0f));
    Q_INVOKABLE bool removePointCloud(int cloudId);
    Q_INVOKABLE void clearPointClouds();

    // 高效批量写入：positions 为扁平 [x,y,z, ...]（长度须为 3 的倍数）。
    // colors 为扁平 [r,g,b,a, ...]（0~1），可为空表示用统一颜色；非空时长度须为
    // (positions.size()/3)*4。直接上传 GPU，适合百万级点的逐帧更新。
    void setPointCloudData(int cloudId,
                           const QVector<float>& positions,
                           const QVector<float>& colors = QVector<float>());

    // 替换指定点云的全部点（QVariant，QML 友好）；保留样式 / 尺寸 / 颜色设置。
    Q_INVOKABLE bool updatePointCloudPoints(int cloudId, const QVariant& points);
    // 设置每点颜色（rgba，0~1）。colors 数量须与当前点数一致，否则返回 false；
    // 传入空列表则清除每点颜色，回退到统一颜色。
    Q_INVOKABLE bool setPointCloudColors(int cloudId, const QVariant& colors);
    Q_INVOKABLE bool setPointCloudVisible(int cloudId, bool visible);
    // 设置点云统一颜色（每点颜色未设置时生效）。
    Q_INVOKABLE bool setPointCloudColor(int cloudId, const QVector4D& rgba);
    // 设置点尺寸：Pixel 样式为像素，其余样式为世界半径（米）。
    Q_INVOKABLE bool setPointCloudPointSize(int cloudId, float pointSize);
    Q_INVOKABLE bool setPointCloudStyle(int cloudId, PointCloudStyle style);
    // 开关该点云的地面倒影（仿照 MuJoCo 反射地面）。enable=true 时额外画一遍
    // 关于 z=planeZ 平面的镜像点云，透明度乘以 intensity（0~1，建议跟地面 reflectance 一致）。
    // 点云是渲染叠加层，倒影同样不参与物理；planeZ 默认 0（地面高度）。
    Q_INVOKABLE bool setPointCloudGroundReflection(int cloudId, bool enable,
                                                  float planeZ = 0.0f,
                                                  float intensity = 0.35f);
    Q_INVOKABLE int pointCloudCount() const;
    Q_INVOKABLE int pointCloudPointCount(int cloudId) const;
    // 线程安全地返回指定点云的全部点（世界坐标，QVariantList<QVector3D>），
    // 供 coal 等外部碰撞库读取；cloudId 不存在时返回空列表。
    Q_INVOKABLE QVariantList pointCloudPoints(int cloudId) const;
    // C++ 便捷访问：等价于 pointCloudPoints，但直接返回 QVector<QVector3D>。
    QVector<QVector3D> pointCloudPointsRaw(int cloudId) const;

    // ------------------------------------------------------------------
    // 碰撞点标记（固定像素圆点 overlay，闪烁，不随相机推拉缩放，不吃深度测试）
    // ------------------------------------------------------------------
    // 用途：MuJoCo 自带的接触点显示（mjVIS_CONTACTPOINT）是世界尺寸的实体圆柱，
    // 远看过大、又参与深度测试会被物体挡住。本标记是固定像素大小的圆点、画在最前、
    // 会闪烁，便于快速定位碰撞位置。数据源为 d->contact。coal 注入的接触也在同一
    // 张表里，一视同仁。
    //
    // 两种采样模式（setContactMarkerMode 切换）：
    //   ContactMarkerDeepestPerPair（默认）—— 每对碰撞 body 只取穿透最深处一个点
    //     （与"整块变红"同口径，画面最干净）。
    //   ContactMarkerAllPoints       —— 画出所有穿透接触点（面-面接触会一次冒出
    //     几十个点，更能反映接触区域，但更密）。
    enum ContactMarkerMode {
        ContactMarkerDeepestPerPair = 0,
        ContactMarkerAllPoints      = 1
    };
    Q_ENUM(ContactMarkerMode)

    Q_INVOKABLE void setContactMarkersEnabled(bool enabled);
    Q_INVOKABLE bool contactMarkersEnabled() const;
    // 单点 / 多点模式切换，默认 ContactMarkerDeepestPerPair（单点）。
    Q_INVOKABLE void setContactMarkerMode(ContactMarkerMode mode);
    Q_INVOKABLE ContactMarkerMode contactMarkerMode() const;
    // 圆点直径（像素），默认 12。
    Q_INVOKABLE void setContactMarkerSize(float pixelDiameter);
    // 填充色 / 描边色（默认亮黄 + 近黑描边）。
    Q_INVOKABLE void setContactMarkerColors(const QVector4D& fill, const QVector4D& outline);
    // 闪烁频率（Hz），默认 2.5；hz<=0 => 常亮不闪。
    Q_INVOKABLE void setContactMarkerBlink(float hz);
    // 当前标记点数（便于调试/验证）。
    Q_INVOKABLE int  contactMarkerCount() const;

    // ------------------------------------------------------------------
    // 整场景描边（线稿叠加）
    // 屏幕空间后处理：自建法线+深度 G-buffer → 全屏边缘检测 → 只把"线"混合到
    // 场景上，mjr_render 的光照/材质/贴图完全不变。默认关闭（关闭时零开销）。
    // 细节见 docs/superpowers/specs/2026-10-22-scene-outline-design.md
    // ------------------------------------------------------------------
    Q_INVOKABLE void setOutlineEnabled(bool enabled);
    Q_INVOKABLE bool outlineEnabled() const;
    // 线颜色（含透明度），默认黑 (0,0,0,1)。
    Q_INVOKABLE void setOutlineColor(const QVector4D& rgba);
    Q_INVOKABLE QVector4D outlineColor() const;
    // 线宽（像素），默认 1.2，夹到 [1, 8]。
    Q_INVOKABLE void setOutlineWidthPx(float px);
    Q_INVOKABLE float outlineWidthPx() const;
    // 是否画同一物体内部的折痕线，默认 true。关掉只剩外轮廓（最干净）。
    Q_INVOKABLE void setOutlineCreasesEnabled(bool enabled);
    Q_INVOKABLE bool outlineCreasesEnabled() const;
    // 折痕判定角（度），默认 60，夹到 [1, 179]。网格模型面片法线有噪声，
    // 30° 会把面片噪声全画成线；60° 接近 CAD 的 shaded-with-edges 观感。
    Q_INVOKABLE void setOutlineCreaseAngleDeg(float deg);
    Q_INVOKABLE float outlineCreaseAngleDeg() const;
    // 轮廓/物体交界的相对深度差阈值，默认 0.02，夹到 [1e-4, 1]。
    Q_INVOKABLE void setOutlineDepthThreshold(float rel);
    Q_INVOKABLE float outlineDepthThreshold() const;

    // ------------------------------------------------------------------
    // 场景物体查询与编辑接口
    // ------------------------------------------------------------------

    // 返回场景 body 数量，包含 MuJoCo world body (body id 0)。
    Q_INVOKABLE int objectCount() const;
    // 返回第 index 个场景 body 的基础属性；index 与 MuJoCo body id 一致，越界返回空结构。
    Q_INVOKABLE SceneObjectInfo objectInfo(int index) const;
    // 以 QVariantList 形式返回全部场景 body 属性快照。
    Q_INVOKABLE QVariantList objects() const;
    // 按 MuJoCo body id 设置 body 位置。free joint body 写入 qpos；静态 body 修改 body_pos。
    Q_INVOKABLE bool setObjectPosition(int bodyId, const QVector3D& position);
    // 按 MuJoCo body id 设置 body 姿态（四元数，标量在前，对应 MuJoCo [w,x,y,z]；
    // QML 中用 Qt.quaternion(w, x, y, z) 构造）。free joint body 写入 qpos 的四元数分量；
    // 静态 body 修改 body_quat（相对父 body 的局部姿态）。传入的四元数会自动归一化。
    Q_INVOKABLE bool setObjectOrientation(int bodyId, const QQuaternion& orientation);
    // 按 MuJoCo body id 同时设置 body 的位置与姿态，语义等同于先后调用
    // setObjectPosition 与 setObjectOrientation，但只做一次 mj_forward。
    Q_INVOKABLE bool setObjectPose(int bodyId,
                                   const QVector3D& position,
                                   const QQuaternion& orientation);

    // 直接写 model->body_pos / body_quat（局部坐标，即 XML 的 pos/quat 属性），
    // 不做任何世界 ↔ 局部坐标变换。适用于静态 body（无 free joint）；
    // free joint body 与 setObjectPosition / setObjectPose 行为相同。
    Q_INVOKABLE bool setObjectLocalPosition(int bodyId, const QVector3D& localPosition);
    Q_INVOKABLE bool setObjectLocalPose(int bodyId,
                                        const QVector3D& localPosition,
                                        const QQuaternion& localOrientation);
    // 按 MuJoCo body id 设置其直属 geoms 的绝对 size 参数。
    Q_INVOKABLE bool setObjectSize(int bodyId, const QVector3D& size);
    // 按 MuJoCo body id 对其直属 geoms 的 size 参数做乘法缩放。
    Q_INVOKABLE bool scaleObject(int bodyId, const QVector3D& scale);
    // 按 MuJoCo body id 设置其直属 geoms 的颜色（rgba，0~1）。用于碰撞高亮等。
    // 仅修改 geom_rgba，不影响材质贴图；返回是否命中至少一个 geom。
    Q_INVOKABLE bool setObjectColor(int bodyId, const QVector4D& rgba);

    // 返回 body 所有直属 geom 的 rgba（顺序与 MuJoCo body_geomadr 一致）。
    // 用于碰撞高亮前保存各 geom 独立颜色，以便精确还原多 geom body。
    Q_INVOKABLE QVector<QVector4D> objectGeomColors(int bodyId) const;
    // 逐 geom 还原颜色；colors 长度须与 body_geomnum 一致，否则不足部分按最后一个色填充。
    Q_INVOKABLE bool setObjectGeomColors(int bodyId, const QVector<QVector4D>& colors);

    // 按 MuJoCo body id 设置其直属 geoms 的碰撞属性，用于关闭/开启 MuJoCo 自身
    // 碰撞（例如把 body 抽离到 coal 做精确碰撞后，应设为 0 避免重复检测）。
    // contype：允许我去碰别人；conaffinity：允许别人来碰我；均为位掩码，0 表示不参与。
    Q_INVOKABLE bool setObjectContype(int bodyId, int contype);
    Q_INVOKABLE bool setObjectConaffinity(int bodyId, int conaffinity);
    Q_INVOKABLE int  objectContype(int bodyId) const;
    Q_INVOKABLE int  objectConaffinity(int bodyId) const;

    // 提取指定 body 所有三角网格 geom 的合并三角网格，顶点位于 body 局部坐标系
    // （已按各 geom 的 geom_pos/geom_quat 变换），单位为米。供外部碰撞库（如 coal）
    // 构建精确网格碰撞模型。body 无 mesh geom 时返回 valid=false。
    Q_INVOKABLE BodyMeshData bodyCollisionMesh(int bodyId) const;

    // ------------------------------------------------------------------
    // 外部窄阶段碰撞接入（external narrow-phase collision）
    //
    // 让外部碰撞库（如 coal / hpp-fcl）的精确碰撞结果真正进入 MuJoCo 的约束
    // 求解器，从而产生真实接触力、参与动力学交互（而非仅做旁路可视化）。
    //
    // 原理：MuJoCo 通过全局碰撞函数表 mjCOLLISIONFUNC[type1][type2] 分派每一对
    // geom 的近相位（narrow-phase）碰撞。安装后本类把 mesh×mesh 表项替换为内部
    // 跳板函数；当 MuJoCo 宽相位提议一对 mesh geom 时，跳板：
    //   1. 由 geom 反查 body，调用 filter 判断该 body 对是否由外部库接管；
    //   2. 不接管 → 回退到 MuJoCo 原始 mesh 凸包碰撞；
    //   3. 接管 → 调用 provider 计算精确接触，把结果写入 mjContact（dist/pos/
    //      frame，其余 friction/solref/solimp 由 MuJoCo 自动补全），交给求解器。
    //
    // 线程：filter / provider 在 MuJoCo 物理线程内、持 sim.mtx 锁时被调用，必须
    // 轻量且不得再次加锁 sim.mtx。安装/卸载本身也在 sim.mtx 锁内完成，与物理
    // 线程串行化。mjCOLLISIONFUNC 是进程级全局表，但每个 MujocoQuickItem 拥有
    // 独立的 mjModel/mjData；跳板按传入的 mjModel* 反查所属实例，因此可同时存在
    // 多个实例各自安装外部窄阶段（全局表只 patch 一次，引用计数式恢复）。
    //
    // 限制：当前仅拦截 mesh×mesh；被接管的 body 应为纯 mesh geom。
    // ------------------------------------------------------------------

    // 外部窄阶段产生的单个接触点（世界坐标）。
    struct ExternalContactPoint {
        double pos[3];     // 世界坐标接触点
        double normal[3];  // 单位法向，约定从 body1 指向 body2
        double dist;       // 沿法向带符号距离；负值表示穿透
    };

    // 判定一对 body 是否由外部窄阶段接管（顺序无关，物理线程调用，须轻量）。
    using ExternalPairFilter = std::function<bool(int body1, int body2)>;

    // 计算一对 body 的精确接触（物理线程调用）。给定两 body 的世界位姿
    //（position 3 + row-major 3x3 旋转矩阵 xmat），把接触写入 out（容量 maxOut），
    // 返回接触点数；法向务必从 body1 指向 body2。
    using ExternalNarrowPhaseFn = std::function<int(
        int body1, const double xpos1[3], const double xmat1[9],
        int body2, const double xpos2[3], const double xmat2[9],
        ExternalContactPoint* out, int maxOut)>;

    // 安装/替换外部窄阶段接入。filter 与 provider 必须同时有效；任一为空则
    // 卸载并恢复 MuJoCo 默认 mesh 碰撞。线程安全。
    void setExternalNarrowPhase(ExternalPairFilter filter,
                                ExternalNarrowPhaseFn provider);
    bool externalNarrowPhaseInstalled() const;

    // ------------------------------------------------------------------
    // 关节查询与控制接口
    // ------------------------------------------------------------------

    // 返回当前场景的关节数量；场景未加载时返回 0。
    Q_INVOKABLE int jointCount() const;
    // 返回第 index 个关节的固有属性；index 越界时返回默认构造的空结构。
    Q_INVOKABLE JointInfo jointInfo(int index) const;
    // 返回名字对应的关节 id（mjModel 关节下标，0 … jointCount()-1）；
    // 找不到或场景未加载返回 -1。与 actuatorIndex() 同口径。
    Q_INVOKABLE int jointIndexByName(const QString& name) const;
    // 按名字读**实时**关节值（只含 hinge/slide；单位同 jointValues —— hinge 随
    // jointValuesDegrees 换算，slide 恒为米）。找不到该关节返回 NaN。
    Q_INVOKABLE double jointValueByName(const QString& name) const;
    // 读取第 index 个关节的当前 qpos 值（列表长度 = qposDim）。
    // hinge/slide 关节列表长度为 1，ball 为 4，free 为 7。
    // 场景未加载或 index 越界时返回空列表。
    Q_INVOKABLE QVariantList jointPosition(int index) const;
    // 设置第 index 个关节的 qpos 值。values 长度须与 qposDim 匹配。
    // 对 hinge/slide 关节可直接传 [angle] 或 [distance]。
    // 返回 false 表示场景未加载、index 越界或 values 长度不匹配。
    Q_INVOKABLE bool setJointPosition(int index, const QVariantList& values);
    // 单自由度快捷接口，仅适用于 hinge / slide 关节。
    // 对 free / ball 关节调用会返回 false。
    Q_INVOKABLE bool setJointValue(int index, double value);
    // 按关节名称设置单自由度值，内部查找 joint index 后调用 setJointValue。
    // 仅适用于 hinge / slide 关节。
    Q_INVOKABLE bool setJointValueByName(const QString& name, double value);
    // 立即写关节值（hinge/slide）：同步 d->qpos / qpos_ / qpos_prev_ 三缓存并 mj_forward，
    // 立刻反映到世界位姿。区别于 setJointValueByName（仅写缓存，下一帧 Sync 才生效）。
    Q_INVOKABLE bool setJointValueByNameSync(const QString& name, double value);
    // 设置关节在父 body 局部坐标系中的锚点位置（修改 mjModel::jnt_pos）。
    // 仅对 hinge / slide / ball 关节有效；free joint 的 pos 无意义，返回 false。
    // 写入后自动调用 mj_forward 更新运动学。
    Q_INVOKABLE bool setJointAnchorPos(int index, const QVector3D& pos);
    // 设置关节在父 body 局部坐标系中的旋转/滑动轴方向（修改 mjModel::jnt_axis）。
    // 仅对 hinge / slide 关节有效；free / ball 关节的 axis 无意义，返回 false。
    // 传入向量会自动归一化。
    Q_INVOKABLE bool setJointAxis(int index, const QVector3D& axis);
    // 以扁平 QVariantList 读取全部关节的 qpos 值（按 qpos 顺序拼接）。
    // 长度 = m->nq；场景未加载时返回空列表。
    Q_INVOKABLE QVariantList joints() const;
    // 以扁平 QVariantList 批量写入关节的 qpos 值。
    // 支持部分写入：若 values 长度小于 m->nq，则只写入前 values.size() 个 qpos，
    // 其余保持当前值不变；长度超过 m->nq 时多余部分被忽略。返回是否成功写入。
    Q_INVOKABLE bool setJoints(const QVariantList& values);
    // 同步写入关节 qpos 值 + 执行 mj_forward + 返回当前接触快照。
    // 支持部分写入：只写入前 min(values.size(), m->nq) 个 qpos，其余保持不变。
    // 写入失败（模型未加载或 values 为空）时返回空列表；成功时以
    // QVariantList<ContactInfo> 返回接触（无碰撞时也为空列表）。
    // 同时会把接触快照投递到 GUI 线程更新 m_contactSnapshot 并发 contactsChanged。
    Q_INVOKABLE QVariantList setJointsAndDetect(const QVariantList& values);
    // 按关节名称指定写入部分关节的 qpos 值，其余关节保持不变；然后执行
    // mj_forward 并返回当前接触快照（与按序列写入版本相同语义）。
    // values 的 key 为关节名称（字符串），value 为目标 qpos 值：
    //   hinge / slide 关节：传 double（或可转为 double 的值）；
    //   ball / free  关节：传 QVariantList，长度须与 qposDim（4/7）匹配。
    // 无法解析的 key（关节不存在、类型不匹配、列表长度错误）会被静默跳过。
    // 写入失败（模型未加载或 values 为空）时返回空列表；成功时以
    // QVariantList<ContactInfo> 返回接触（无碰撞时也为空列表）。
    Q_INVOKABLE QVariantList setJointsAndDetect(const QVariantMap& values);

    // ------------------------------------------------------------------
    // 驱动器控制接口
    // ------------------------------------------------------------------
    // 仿真运行时（simulationRunning=true），应通过 ctrl 控制驱动器而非直接
    // 写 qpos。例如 position 伺服：ctrl = 目标关节角(rad)；velocity 伺服：
    // ctrl = 目标速度。setControl/setControls 在 sim.mtx 锁内直接写入
    // d->ctrl 并标记 pending 刷新。
    //
    // ⚠ 执行器 id ≠ ctrl 下标：MuJoCo 3.11 起一个执行器可占多个 ctrl 分量
    // （<pid> 的 pos/vel/ff、<orientation> 的 3/4 个输入等），此时
    // actuatorCount() < controlCount()。单值接口只对单输入执行器有效，
    // 多输入执行器请用 controlVector/setControlVector（或整体平铺的
    // controls/setControls）。

    // 返回驱动器（actuator）个数；场景未加载时返回 0。
    Q_INVOKABLE int actuatorCount() const;
    // 返回控制分量总数（mjModel::nu）；场景未加载时返回 0。
    // 所有执行器均为单输入时等于 actuatorCount()。
    Q_INVOKABLE int controlCount() const;
    // 返回第 index 个驱动器占用的控制分量个数（单输入执行器为 1）。
    Q_INVOKABLE int actuatorControlCount(int index) const;
    // 返回第 index 个驱动器各控制分量的输入名（如 "pos"/"vel"/"ff"）。
    Q_INVOKABLE QStringList actuatorInputNames(int index) const;
    // 返回第 index 个驱动器的固有属性；index 越界返回空结构。
    Q_INVOKABLE ActuatorInfo actuatorInfo(int index) const;
    // 按名称查找驱动器下标（-1 表示未找到）。
    Q_INVOKABLE int actuatorIndex(const QString& name) const;
    // 读取第 index 个驱动器的当前 ctrl 值；场景未加载/越界/多输入执行器返回 NaN。
    Q_INVOKABLE double control(int index) const;
    // 设置第 index 个驱动器的 ctrl 值；返回是否成功写入
    // （多输入执行器会被拒绝，详见 setControlVector）。
    Q_INVOKABLE bool setControl(int index, double value);
    // 按名称设置 ctrl 值；返回是否找到并写入。
    Q_INVOKABLE bool setControlByName(const QString& name, double value);
    // 读取第 index 个驱动器的全部控制分量（按 ctrladr 连续排列）。
    Q_INVOKABLE QVariantList controlVector(int index) const;
    // 写入第 index 个驱动器的全部控制分量；values 长度须等于
    // actuatorControlCount(index)（单输入执行器即长度 1）。
    Q_INVOKABLE bool setControlVector(int index, const QVariantList& values);
    // 以 QVariantList 读取全部平铺 ctrl 分量（长度 = controlCount() = mjModel::nu）。
    Q_INVOKABLE QVariantList controls() const;
    // 批量设置平铺 ctrl 分量；values 长度须与 controlCount() 一致。
    // 返回是否成功写入（false = 场景未加载或长度不匹配）。
    Q_INVOKABLE bool setControls(const QVariantList& values);

    Q_INVOKABLE bool toggleSimulationRunning();
    Q_INVOKABLE bool stepSimulationForward();
    Q_INVOKABLE bool stepSimulationBackward();

    // 仿真回放：跳转到历史缓冲中的某个回放位置。
    //   scrubIndex：0=最新(实时)，负值=向历史回退的步数；范围 [-historyDepth, 0]，
    //   越界自动夹取。调用会暂停仿真（若正在运行）。返回是否成功应用。
    //   随后调用 setSimulationRunning(true)（点击“播放”）会把回放位置复位到最新点继续仿真。
    Q_INVOKABLE bool seekHistory(int scrubIndex);


    // 全量物理复位（mj_resetData + mj_forward）：
    //   关节位置 → qpos0，关节速度 → 0，执行器/控制 → act0/0，
    //   外力 → 0，接触 → 清空，时间/能量 → 归零。
    Q_INVOKABLE bool resetSimulation();
    // 复位到指定初始状态：先做与 resetSimulation() 等价的全量复位，随后在同一
    // sim.mtx 锁内原子覆盖 jointValues 指定的关节 qpos（key=关节名，value=弧度）
    // 与 controlValues 指定的执行器 ctrl（key=执行器名，value=控制量）。位置伺服
    // 须同时给 qpos 与对应 ctrl 才能保持在该姿态，否则会被伺服拉回 0。空 map 时
    // 等价于 resetSimulation()。
    Q_INVOKABLE bool resetSimulationToState(const QVariantMap& jointValues,
                                            const QVariantMap& controlValues = QVariantMap());
    Q_INVOKABLE bool zeroControls();
    Q_INVOKABLE bool setKeyframeIndex(int index);
    Q_INVOKABLE bool loadKeyframe();
    Q_INVOKABLE bool saveKeyframe();
    Q_INVOKABLE bool setControlNoise(double scale, double rate);
    Q_INVOKABLE bool setRealTimeSpeedIndex(int index);
    Q_INVOKABLE bool speedUpSimulation();
    Q_INVOKABLE bool slowDownSimulation();

    Q_INVOKABLE bool setFreeCamera();
    Q_INVOKABLE bool setTrackingCamera(int bodyId = -1);

    // 读取/恢复抽象相机的完整状态（视角、注视点、投影类型等），用于场景切换后
    // 保持与上次相同的观看角度。QML 中 CameraState 是普通 JS 对象，可序列化保存。
    Q_INVOKABLE CameraState cameraState();
    // 设置相机状态。若 cameraTransitionDuration > 0，从当前视角平滑过渡到目标
    // 视角（缓入缓出）；设为 0 则立即跳转。
    Q_INVOKABLE bool setCameraState(const CameraState& state);
    // 恢复抽象相机到默认状态（与场景首次加载时一致），如有活跃过渡则取消并立即跳转。
    Q_INVOKABLE bool resetCameraToDefault();

    // 相机过渡时长（毫秒），默认 0 表示立即跳转无过渡。
    // 设为 500 时 setCameraState 会执行 500ms 平滑过渡。
    int cameraTransitionDuration() const { return m_cameraTransitionDuration.load(); }
    Q_INVOKABLE void setCameraTransitionDuration(int ms);

    // 切换正交/透视投影。orthographic=true 为正交投影，false 为透视投影。
    // 修改立即生效，会触发渲染更新。
    bool orthographicCamera();
    Q_INVOKABLE bool setOrthographicCamera(bool orthographic);
    Q_INVOKABLE bool setFixedCamera(int cameraIndex);
    Q_INVOKABLE bool cycleFixedCamera(int direction = 1);
    Q_INVOKABLE bool alignView();

    Q_INVOKABLE bool setFrameVisualization(int frame);
    Q_INVOKABLE bool cycleFrameVisualization();

    // 设置场景中物体的标签显示模式（对应 mjOption::label）。
    // label 取值为 mjtLabel 枚举（定义于 mujoco/mjvisualize.h）：
    //   mjLABEL_NONE        = 0   — 不显示任何标签
    //   mjLABEL_BODY              — 显示 body 名称
    //   mjLABEL_JOINT             — 显示 joint 名称
    //   mjLABEL_GEOM              — 显示 geom 名称
    //   mjLABEL_SITE              — 显示 site 名称
    //   mjLABEL_CAMERA            — 显示 camera 名称
    //   mjLABEL_LIGHT             — 显示 light 名称
    //   mjLABEL_TENDON            — 显示 tendon 名称
    //   mjLABEL_ACTUATOR          — 显示 actuator 名称
    //   mjLABEL_CONSTRAINT        — 显示 constraint 名称
    //   mjLABEL_FLEX              — 显示 flex 名称
    //   mjLABEL_SKIN              — 显示 skin 名称
    //   mjLABEL_SELECTION         — 显示当前选中对象名称
    //   mjLABEL_SELPNT            — 显示选中点坐标
    //   mjLABEL_CONTACTPOINT      — 显示接触点信息
    //   mjLABEL_CONTACTFORCE      — 显示接触力大小
    //   mjLABEL_ISLAND            — 显示约束岛 ID
    // 返回值：label 合法且模拟已加载时返回 true，否则返回 false（不做任何修改）。
    Q_INVOKABLE bool setLabelVisualization(int label);
    Q_INVOKABLE bool cycleLabelVisualization();

    Q_INVOKABLE bool setVisualizationFlag(int flag, bool enabled);
    Q_INVOKABLE bool setRenderingFlag(int flag, bool enabled);
    Q_INVOKABLE bool setGeomGroupVisible(int group, bool visible);
    Q_INVOKABLE bool setSiteGroupVisible(int group, bool visible);
    Q_INVOKABLE bool setJointGroupVisible(int group, bool visible);
    Q_INVOKABLE bool setTendonGroupVisible(int group, bool visible);
    Q_INVOKABLE bool setActuatorGroupVisible(int group, bool visible);
    Q_INVOKABLE bool setFlexGroupVisible(int group, bool visible);
    Q_INVOKABLE bool setSkinGroupVisible(int group, bool visible);

    Q_INVOKABLE bool setPhysicsDisableFlag(int disableBit, bool disabled);
    Q_INVOKABLE bool setPhysicsEnableFlag(int enableBit, bool enabled);
    Q_INVOKABLE bool setActuatorGroupEnabled(int group, bool enabled);

    // ------------------------------------------------------------------
    // 碰撞检测查询接口
    // ------------------------------------------------------------------

    // 返回当前接触快照中的接触数量。
    int contactCount() const;
    // 返回快照中第 index 个接触的详细信息；越界时返回默认构造值。
    Q_INVOKABLE ContactInfo  contact(int index) const;
    // 以 QVariantList 形式返回全部接触快照，供 QML 中遍历使用。
    Q_INVOKABLE QVariantList contacts() const;

    // 线程安全地访问仿真数据（在 sim.mtx 锁内执行 callback）。
    // callback 在物理/渲染线程之外的调用线程中执行，持锁期间
    // 可安全读写 mjModel / mjData，但不可长时间阻塞或在内部
    // 调用任何会再次加锁 sim.mtx 的方法。
    // 若仿真尚未就绪（m / d 为空），callback 不会被调用。
    void withSimulation(std::function<void(const mjModel*, mjData*)> callback) const;
    void withMutableSimulation(std::function<void(mjModel*, mjData*)> callback);

    // ------------------------------------------------------------------
    // 仿真时钟（单调）——让脚本按仿真时间而不是墙钟推进
    // 见 docs/superpowers/specs/2026-09-15-simulation-clock-design.md
    // ------------------------------------------------------------------
    // 单调仿真时间（秒）= Σ 每次 mj_step 当时的 opt.timestep。只增不减
    //（回放 scrub / resetSimulation / 场景重载都不回退）。线程安全。
    Q_INVOKABLE double simulationSeconds() const { return m_simSeconds.load(); }

    // 时钟是否在推进：仿真处于运行状态且模型已加载。线程安全。
    Q_INVOKABLE bool simulationClockActive() const;

    // 阻塞当前线程直到仿真时间到达 targetSeconds，或 abort() 返回 true，或超时。
    // 返回 true = 已到达；false = 超时/中止（调用方决定退化墙钟还是报错）。
    // ⚠️ 只能在后台线程调用（不得在 GUI 线程调用）；内部自行加/放 sim.mtx，
    //    因此调用方**不得**持锁，也不得在 withSimulation 回调里调用它。
    bool waitUntilSimulationSeconds(double targetSeconds, int timeoutMs,
                                    const std::function<bool()> &abort);

    // 当前 qpos 快照（nq 个 double），一次性加锁读取。用于确定性指纹日志。
    Q_INVOKABLE QVariantList qposSnapshot() const;

    // 判断当前仿真是否已"停稳"：所有关节速度趋零，且被驱动关节的 qpos 已收敛到
    // ctrl 目标（position 伺服的目标位）。用于脚本停止后等待机械臂追到最终位姿
    // 再停仿真——伺服是目标位，物理要若干步才能追上，立刻停会差"一点点"。
    // posTol 为被驱动关节位置误差容差（弧度，默认 1e-3）；velTol 为关节速度容差
    // （弧度/秒，默认 1e-2）。场景未加载 / 无关节时返回 true（无物可等）。线程安全。
    Q_INVOKABLE bool isSettled(double posTol = 1e-3, double velTol = 1e-2) const;

    // 请求仿真在"停稳"后自动停止：脚本/手动停止时不要立即停仿真，而是保持运行，
    // 待机械臂追到最终位姿（见 isSettled）再停——position 伺服 ctrl 是目标位，
    // 物理需若干步才能追上，立刻停会差"一点点"。需连续保持 stableMs **仿真**毫秒
    //（时间窗口取单调仿真时钟，见 2026-09-15 spec）才真正停；
    // timeoutMs 为安全超时（被障碍卡住无法到位时兜底，0 表示不超时）。tolerances
    // 含义同 isSettled。逐帧在渲染线程锁内判定，停稳后自动置 run=0 并发
    // simulationRunningChanged。线程安全，可从任意线程调用；再次调用会重置计时。
    Q_INVOKABLE void stopWhenSettled(double posTol = 5e-3, double velTol = 1e-2,
                                     int stableMs = 150, int timeoutMs = 6000);
    // 取消尚未完成的 stopWhenSettled 等待（不改变当前运行状态）。线程安全。
    Q_INVOKABLE void cancelStopWhenSettled();

    // 给 Renderer 在 Quick 渲染线程读取的快照
    unsigned int currentSourceTexture() const;
    QSize        currentSourceSize() const;

    // Quick 渲染线程：采样完共享纹理后调用，解除 mujoco 渲染线程的等待。
    void notifyFrameConsumed();

    // IMujocoHost
    void onFrameRendered() override;
    void onSetTitle(const QString& title) override;
    void onToggleFullscreen() override;
    void onRenderOverlay(unsigned int targetFbo, int viewWidth, int viewHeight) override;

public:
    bool simulationRunning() const { return m_simulationRunning.load(); }
    Q_INVOKABLE void setSimulationRunning(bool running);

    bool helpVisible() const { return m_helpVisible.load(); }
    bool infoVisible() const { return m_infoVisible.load(); }
    bool profilerVisible() const { return m_profilerVisible.load(); }
    bool sensorVisible() const { return m_sensorVisible.load(); }
    bool pauseUpdateEnabled() const { return m_pauseUpdateEnabled.load(); }
    bool fullscreenRequested() const { return m_fullscreenRequested.load(); }
    bool vSyncEnabled() const { return m_vSyncEnabled.load(); }
    bool busyWaitEnabled() const { return m_busyWaitEnabled.load(); }
    bool leftUiVisible() const { return m_leftUiVisible.load(); }
    bool rightUiVisible() const { return m_rightUiVisible.load(); }
    bool statusOverlayVisible() const { return m_statusOverlayVisible.load(); }
    QString statusOverlayText() const { return m_statusOverlayText; }
    QString modelTitle() const { return m_modelTitle; }

    // 仿真回放（历史缓冲）读取接口——值由 onFrameRendered 每帧同步、变化时发信号。
    int historyCapacity() const { return m_historyCapacity; }       // 最多可回退的快照步数 (= nhistory-1)
    int historyDepth() const { return m_historyDepth.load(); }      // 当前已记录、可回退的步数 (0..historyCapacity)
    int historyScrubIndex() const { return m_historyScrubIndex; }   // 当前回放位置：0=最新，负=回退步数

    Q_INVOKABLE void setHelpVisible(bool visible);
    Q_INVOKABLE void setInfoVisible(bool visible);
    Q_INVOKABLE void setProfilerVisible(bool visible);
    Q_INVOKABLE void setSensorVisible(bool visible);
    Q_INVOKABLE void setPauseUpdateEnabled(bool enabled);
    Q_INVOKABLE void setFullscreenRequested(bool enabled);
    Q_INVOKABLE void setVSyncEnabled(bool enabled);
    Q_INVOKABLE void setBusyWaitEnabled(bool enabled);
    Q_INVOKABLE void setLeftUiVisible(bool visible);
    Q_INVOKABLE void setRightUiVisible(bool visible);
    Q_INVOKABLE void setStatusOverlayVisible(bool visible);

signals:
    void xmlPathChanged();
    void simulationRunningChanged();
    void helpVisibleChanged();
    void infoVisibleChanged();
    void profilerVisibleChanged();
    void sensorVisibleChanged();
    void pauseUpdateEnabledChanged();
    void fullscreenRequestedChanged();
    void orthographicCameraChanged();
    void vSyncEnabledChanged();
    void busyWaitEnabledChanged();
    void leftUiVisibleChanged();
    void rightUiVisibleChanged();
    void statusOverlayVisibleChanged();
    void statusOverlayTextChanged();
    void modelTitleChanged();
    // 当前接触快照发生实际变动时发出。
    void contactsChanged();
    void cameraTransitionDurationChanged();
    // 仿真回放状态变化通知
    void historyCapacityChanged();
    void historyDepthChanged();
    void historyScrubIndexChanged();
    // 场景区域被鼠标按下时发出（任意键）。
    void mousePressed();

    // 拖动示教 gizmo 状态/事件
    void gizmoVisibleChanged();
    void gizmoDraggingChanged();
    void gizmoToolAlignedChanged();
    void gizmoConstantScreenSizeChanged();
    void gizmoScreenSizePxChanged();
    void gizmoAlwaysOnTopChanged();
    // 表面吸附：开关 / 阈值变化。
    void gizmoSnapEnabledChanged();
    void gizmoSnapAlwaysOnChanged();
    void gizmoSnapThresholdChanged();
    // TCP 位置（tcpPosition）变化：值真的变了才发。
    void tcpPositionChanged();
    // 关节值的角度单位（jointValuesDegrees）变化。
    void jointValuesDegreesChanged();
    // 实时关节值（jointNames / jointValues）变化 —— 名字或值没变不发（静止时不刷 UI）。
    void jointValuesChanged();
    // 拖动 gizmo 时连续发出目标 TCP 世界位姿（位置单位：米；姿态：世界系四元数）。
    void gizmoPoseEdited(const QVector3D& position, const QQuaternion& orientation);
    // 拖动附加轴 / 变位机 gizmo 时连续发出（关节名 + 新 qpos）。已直接写入 qpos，
    // 此信号仅供上层观察（不需要做逆解）。
    void additionalAxisEdited(const QString& jointName, double value);

    // 场景加载结果通知
    void sceneLoaded(const QString& source);
    void sceneLoadFailed(const QString& reason);

protected:
    void mousePressEvent(QMouseEvent*) override;
    void mouseReleaseEvent(QMouseEvent*) override;
    void mouseMoveEvent(QMouseEvent*) override;
    void hoverMoveEvent(QHoverEvent*) override;
    void wheelEvent(QWheelEvent*) override;
    void keyPressEvent(QKeyEvent*) override;
    void keyReleaseEvent(QKeyEvent*) override;
#if (QT_VERSION >= QT_VERSION_CHECK(6,0,0))
    void geometryChange(const QRectF& newGeo, const QRectF& oldGeo) override;
#else
    void geometryChanged(const QRectF& newGeo, const QRectF& oldGeo) override;
#endif
    void itemChange(ItemChange, const ItemChangeData&) override;

private:
    void renderThreadMain();
    void physicsThreadMain();
    // 在持有 m_sim->mtx 前提下：记录一帧历史快照后，把可回退深度 +1（上限 nhistory-1）。
    void bumpHistoryDepth(const mujoco::Simulate& sim);
    void updateGeometryToAdapter();
    void requestRenderUpdate();
    // isSettled 的无锁内核（调用方须已持 m_sim->mtx）。
    static bool isSettledLocked(const mjModel* m, mjData* d, double posTol, double velTol);
    // 记一步仿真：累加单调时钟。调用方通常已持 sim.mtx（burst 内 / 单步内）。
    void noteSimStep(const mjModel* m);
    void applyBooleanPropertiesTo(mujoco::Simulate& sim);
    bool withSimulateLocked(const std::function<void(mujoco::Simulate&)>& callback);
    bool setVisualGroupVisible(unsigned char* groups, int group, bool visible);
    int  qtMouseButtonToInternal(int btn) const;
    int  qtKeyToMjui(int key) const;
    void updateModifiersFrom(int qtMods);

    // 启动后端 (GL context + 渲染/物理线程)。幂等：已启动时直接返回 true。
    bool ensureBackendStarted();
    // 设置最近一次错误信息 (线程安全)。
    void setLastError(const QString& err);
    bool ensureUserSceneLocked(mujoco::Simulate& sim);
    QVariantList addPrimitiveRequests(const QVariantList& types,
                                      const QVariantList& positions,
                                      const QVariantList& sizes,
                                      double mass,
                                      bool freeJoint,
                                      const QString& namePrefix,
                                      bool useExactSingleName);
    QVariantList addStaticObstacleRequests(const QVariantList& types,
                                           const QVariantList& positions,
                                           const QVariantList& sizes,
                                           const QVariantList& rgba,
                                           int contype,
                                           int conaffinity,
                                           const QString& namePrefix,
                                           bool useExactSingleName);

    QString m_xmlPath;

    QOpenGLContext*    m_ctx     = nullptr;
    QOffscreenSurface* m_surface = nullptr;

    std::unique_ptr<mujoco::Simulate>           m_sim;
    std::unique_ptr<mjqt::QtPlatformUIAdapter>  m_adapter;
    mjqt::QtPlatformUIAdapter*                  m_adapterRaw = nullptr;
    mjvScene*                                   m_userScene = nullptr;
    mjSpec*                                     m_editSpec = nullptr;

    std::thread       m_renderThread;
    std::thread       m_physicsThread;
    std::atomic<bool> m_running {false};

    std::atomic<bool> m_simulationRunning {true};

    // ── 仿真时钟（单调）──────────────────────────────────────────
    //  m_simSteps   —— 每次 mj_step 之后 +1（物理线程 burst / stepSimulationForward）
    //  m_simSeconds —— 每次步进累加当时的 opt.timestep
    //  m_simClockCv —— 与 m_sim->mtx 配对的唤醒源：burst 结束、释放锁**之前** notify_all()。
    //                  等待方必须用它精确唤醒，不要用 msleep 轮询（Windows 定时器粒度
    //                  约 15.6ms，会把样本发晚 → 伺服多收敛 → 把墙钟抖动又引回来）。
    // 两者只增不减；单写者 = 物理线程（以及 GUI 线程的单步），读写用原子即可。
    std::atomic<qint64>         m_simSteps {0};
    std::atomic<double>         m_simSeconds {0.0};
    std::condition_variable_any m_simClockCv;

    // stopWhenSettled 等待状态（受 m_sim->mtx 保护，渲染线程每帧在 onFrameRendered 判定）
    struct SettleStop {
        bool   active    = false;
        double posTol    = 5e-3;
        double velTol    = 1e-2;
        qint64 stableMs  = 150;
        qint64 timeoutMs = 6000;
        qint64 armMs     = 0;    // 起始等待时刻（单调**仿真**毫秒）
        qint64 settledMs = -1;   // 连续停稳的起始时刻（仿真毫秒），-1=当前未停稳
    } m_settleStop;

    std::atomic<bool> m_helpVisible {false};
    std::atomic<bool> m_infoVisible {false};
    std::atomic<bool> m_profilerVisible {false};
    std::atomic<bool> m_sensorVisible {false};
    std::atomic<bool> m_pauseUpdateEnabled {false};
    std::atomic<bool> m_fullscreenRequested {false};
    std::atomic<bool> m_vSyncEnabled {false};
    std::atomic<bool> m_busyWaitEnabled {false};
    std::atomic<bool> m_leftUiVisible {true};
    std::atomic<bool> m_rightUiVisible {true};
    std::atomic<bool> m_statusOverlayVisible {true};

    QString           m_statusOverlayText;
    QString           m_modelTitle;

    // 仿真回放（历史滚动缓冲）状态：
    //   m_historyDepth        —— 已记录、可回退的快照步数（物理线程写、多线程读，原子）。
    //   m_historyCapacity     —— nhistory-1，最多可回退步数（GUI 线程缓存，onFrameRendered 同步）。
    //   m_historyScrubIndex   —— 当前回放位置缓存（GUI 线程缓存，onFrameRendered 同步）。
    //   m_historyDepthEmitted —— historyDepthChanged 去抖用的上次发射值（GUI 线程）。
    // 深度只在明确的复位/加载点清零（resetSimulation / resetSimulationToState / 场景加载），
    // 不用 d->time 回退判定——回放会倒带 time（mjSTATE_INTEGRATION 含 mjSTATE_TIME）。
    std::atomic<int>  m_historyDepth {0};
    int               m_historyCapacity = 0;
    int               m_historyScrubIndex = 0;
    int               m_historyDepthEmitted = 0;

    std::mutex        m_pendingMtx;
    QString           m_pendingFile;      // 磁盘路径（loadScene 使用）
    QByteArray        m_pendingData;      // 内存缓冲（loadSceneFromData 使用，非空时优先）
    QString           m_pendingFormat;    // 内存缓冲格式："xml" / "mjb"
    std::atomic<bool> m_hasPendingLoad {false};

    mutable std::mutex m_errorMtx;
    QString            m_lastError;

    // 接触快照：由 onFrameRendered() 在主线程按需更新，contactCount()/contact()/contacts() 读取。
    // 仅在主线程访问，无需额外锁。
    QList<ContactInfo> m_contactSnapshot;

    // ------------------------------------------------------------------
    // 相机过渡状态（setCameraState 平滑过渡）
    // ------------------------------------------------------------------
    // 从主线程 setCameraState 写入（持 m_sim->mtx），渲染线程 onFrameRendered
    // 读取并应用插值（同样持 m_sim->mtx），因此无需额外锁。
    struct CameraTransitionState {
        bool        active = false;
        CameraState start;
        CameraState target;
        std::chrono::steady_clock::time_point startTime;
        int         durationMs = 500;
    };
    CameraTransitionState   m_camTransition;
    std::atomic<int>        m_cameraTransitionDuration {0};

    // 在 m_sim->mtx 锁内调用：若过渡活跃则按流逝时间插值写入 sim.cam。
    void applyCameraTransitionLocked(mujoco::Simulate& sim);

    // ------------------------------------------------------------------
    // 轨迹（尾迹）状态
    // ------------------------------------------------------------------
    // m_userScene 的 geoms 排布约定：
    //   [0, m_staticVisualGeomCount)             → addVisualPrimitive 添加的静态几何
    //   [m_staticVisualGeomCount, m_userScene->ngeom)
    //                                            → 胶囊轨迹（useLine=false，每次重建）
    // 所有 m_trajectories / m_staticVisualGeomCount 的读写必须在持有 m_sim->mtx
    // 的前提下进行（与 m_userScene 一致）。点云和 useLine=true 的轨迹都不占用
    // user_scn，走独立 GPU 叠加层（点云 GL_POINTS，轨迹 GL_LINES）。
    struct TrajectoryState {
        int       id = -1;
        int       maxPoints = 256;
        float     width = 2.0f;
        QVector4D rgba {1.0f, 0.85f, 0.2f, 1.0f};
        bool      useLine = true;
        bool      visible = true;
        int       trackedBodyId = -1;
        int       trackedSiteId = -1;
        QString   trackedSiteName;
        // trackedSiteName 的解析结果对哪个模型 / 哪一版名字缓存有效：
        // 模型重编译或重加载后 site id 可能变，靠它判断是否需要重新 mj_name2id。
        const mjModel* trackedSiteModel = nullptr;
        int            trackedSiteGen   = -1;
        double    minDistance = 0.0;
        // 每个采样点携带一个“抬笔”标记：gapBefore==true 表示不与上一个点连线，
        // 用于把非连续的采样段（如工艺开→关之间的移动）断开，避免跨段的假连线。
        struct TrajPoint {
            QVector3D pos;
            bool      gapBefore = false;
        };
        std::deque<TrajPoint> points;
        // 待处理的抬笔标记：下一个入队的点会被标为 gapBefore，随后清除。
        bool      pendingGap = false;

        // useLine=true 的顶点缓存：每段 2 个顶点，xyz / rgba 按顶点扁平。
        // 追加点且环形队列没丢点时**就地追加**（O(1)，与这条轨迹的长度无关）；
        // 丢点 / 改颜色 / 改容量等把 lineDirty 置 true，由
        // rebuildTrajectoryLineBuffersLocked() 整条重建（O(本轨迹点数)）。
        // 用 shared_ptr 持有：渲染快照只引用它，顶点更新不需要拷贝。
        std::shared_ptr<std::vector<float>> lineXyz  = std::make_shared<std::vector<float>>();
        std::shared_ptr<std::vector<float>> lineRgba = std::make_shared<std::vector<float>>();
        bool lineDirty = true;
    };

    int                          m_staticVisualGeomCount = 0;
    std::vector<TrajectoryState> m_trajectories;
    int                          m_nextTrajectoryId = 1;

    // useLine=true 的轨迹线段渲染快照：每条 visible 轨迹一项，只持有顶点缓存的
    // shared_ptr（不拷贝顶点）。顶点数据由各轨迹的 lineXyz/lineRgba 持有，
    // 追加点时在锁内就地更新 → 每次 append 不再重建整份顶点数组。
    // 生产者：rebuildTrajectoryGeomsLocked / publishTrajectoryLinesLocked
    //（持 m_trajLineMtx + m_sim->mtx），消费者：渲染线程 onRenderOverlay。
    struct TrajLineBatch {
        int   trajectoryId = -1;
        float widthPx      = 1.0f;
        std::shared_ptr<const std::vector<float>> xyz;    // 每顶点 3 float
        std::shared_ptr<const std::vector<float>> rgba;   // 每顶点 4 float
    };
    std::vector<TrajLineBatch> m_trajLineBatches;
    mutable std::mutex         m_trajLineMtx;

    // 拖动示教 gizmo：状态 + 几何 + 命中 + 拖动数学都在 DragTeachGizmo（见该类）。
    // 本类只做编排：持 m_sim->mtx 后驱动它、用 scn 相机构造 viewProj 传进去、把它的
    // 叠加层线段交给渲染线程画、并把 QML 属性/信号转接过去。
    DragTeachGizmo m_gizmo;
    // 附加轴 / 变位机 gizmo（单自由度关节，拖动直接改 qpos，不做逆解）。显示跟随 m_gizmo。
    AxisGizmo      m_axisGizmo;

    // 表面吸附：Ctrl 状态（吸附的瞬时触发键）与最近一次 gizmo 拖动鼠标位置
    //（拖动中按下/松开 Ctrl 但不移动鼠标时，用它立刻重算一次吸附）。
    bool    m_gizmoSnapCtrlDown = false;
    QPointF m_lastGizmoMousePos;

    // 3D 场景视口缓存（MuJoCo UI 侧栏 inset 后的 uistate.rect[3]），单位 = FBO 设备像素。
    // 只在渲染线程写（refreshSceneViewportCache，uistate 的写入线程），GUI 线程只读
    //（gizmo 命中/读数 → buildGizmoCameraLocked），从而避免跨线程直接读 m_sim->uistate。
    // m_fullVpW <= 0 表示"尚未缓存" → 调用方回退为整幅。
    std::atomic<int> m_fullVpW  {0};
    std::atomic<int> m_sceneVpX {0};
    std::atomic<int> m_sceneVpY {0};
    std::atomic<int> m_sceneVpW {0};
    std::atomic<int> m_sceneVpH {0};

    // 最近一次采样到的 TCP 世界坐标（米）。渲染线程在 onFrameRendered 里锁内采样，
    // 经 queued lambda 送到 GUI 线程后写到这（tcpPosition 属性直接读它）。
    QVector3D   m_gizmoPosWorld;
    // 实时关节值：最近一次锁内采样结果（GUI 线程持有；名字只在模型变化时变，值每帧刷新）。
    QStringList     m_jointNames;
    QVector<int>    m_jointTypes;
    QVector<double> m_jointValues;
    // 关节值的角度单位（true=度 / false=弧度）。
    bool        m_jointValuesDegrees = true;

    // ------------------------------------------------------------------
    // 对象名字缓存（只在持有 m_sim->mtx 时访问；实际使用方是渲染线程）
    // ------------------------------------------------------------------
    // onFrameRendered() 每帧都要给接触点/关节/跟踪 site 取名字。mj_id2name 本身只是
    // 一次二分查找，但把结果 QString::fromUtf8 一遍会分配内存 —— 接触点多时每帧
    // 成百上千次分配，而且是在持锁期间做（会挤占物理线程）。这里按 id 缓存 QString：
    // 几何体/body 名字**懒解析**（isNull = 未解析），关节面板的名字/类型/qpos 地址
    // 在模型变化时一次算好，之后每帧只更新数值。
    // 有效性：m_nameCacheDirty（加载 / mj_recompile / 关闭场景时置位）或 mjModel
    // 指针变化时整体重建。m_nameCacheGen 每次重建 +1，供轨迹的 site id 缓存判断失效。
    struct ModelNameCache {
        const mjModel*       model = nullptr;
        std::vector<QString> geom;   // 按 geom id（懒解析；isNull 表示未解析）
        std::vector<QString> body;   // 按 body id（同上）
        QStringList          panelNames;   // 只含 hinge/slide（面板顺序）
        QVector<int>         panelTypes;
        QVector<int>         panelQposAdr;
        // gizmo 跟踪 site 的解析缓存（名字变化时重解析）。
        QString              siteName;
        int                  siteId = -1;
        int                  gen    = 0;
    };
    mutable ModelNameCache m_nameCache;
    mutable bool           m_nameCacheDirty = true;

    // 模型变化时（加载 / 重编译 / 关闭场景）调用：下一帧整体重建名字缓存。
    void invalidateNameCache();
    // 以下四个都要求在持 m_sim->mtx 时调用。
    void ensureNameCacheLocked(const mjModel* m) const;
    const QString& cachedGeomNameLocked(const mjModel* m, int geomId) const;
    const QString& cachedBodyNameLocked(const mjModel* m, int bodyId) const;
    int  resolveSiteIdLocked(const mjModel* m, const QString& siteName) const;
    // 与文件内的无缓存版本语义一致，只是名字走缓存（onFrameRendered 专用）。
    QList<ContactInfo> buildContactSnapshotLocked(mjModel* m, mjData* d) const;

    // ------------------------------------------------------------------
    // 点云状态（GPU GL_POINTS 叠加层）
    // ------------------------------------------------------------------
    // CPU 侧存扁平 float 缓冲（positions xyz / colors rgba），由 GUI 线程的
    // setter 写入并置 dirty；渲染线程在 onRenderOverlay() 里按 dirty 上传到
    // PointCloudRenderer 的 VBO 并绘制。所有访问受 m_pointCloudMtx 保护（与
    // m_sim->mtx 独立，因为渲染发生在 SwapBuffers，不持 sim 锁）。
    struct PointCloudState {
        int       id = -1;
        int       style = 0;             // PointCloudStyle
        float     pointSize = 3.0f;      // Pixel: 像素；其余: 世界半径(米)
        QVector4D rgba {0.2f, 0.8f, 1.0f, 1.0f}; // 统一颜色（无逐点颜色时）
        bool      visible = true;
        std::vector<float> positions;    // xyz 扁平
        std::vector<float> colors;       // rgba 扁平；空 => 用 rgba
        bool      dirtyPositions = true;
        bool      dirtyColors = true;
        // 地面倒影：启用后额外画一遍关于 z=reflectionPlaneZ 平面的镜像点云，
        // 透明度乘以 reflectionIntensity，叠加在带反射率的地面上。
        bool      groundReflection = false;
        float     reflectionPlaneZ = 0.0f;
        float     reflectionIntensity = 0.35f;
    };

    mutable std::mutex             m_pointCloudMtx;
    std::vector<PointCloudState>   m_pointClouds;
    int                            m_nextPointCloudId = 1;
    std::unique_ptr<PointCloudRenderer> m_pointRenderer; // 仅渲染线程触碰其 GL 资源

    // 查找 cloudId 对应的状态（须持 m_pointCloudMtx），未找到返回 nullptr。
    PointCloudState*       findPointCloud(int cloudId);
    const PointCloudState* findPointCloud(int cloudId) const;

    // ------------------------------------------------------------------
    // 碰撞点标记（固定像素圆点 overlay，闪烁，不吃深度测试）
    // ------------------------------------------------------------------
    // 物理线程在 mj_step/mj_forward 之后（持 sim.mtx）按 d->contact 采样，
    // 每对碰撞 body 取穿透最深处一个点，写入 m_contactMarkerPts（扁平 xyz，
    // m_contactMarkerMtx 保护）。渲染线程在 onRenderOverlay() 里只取一次
    // shared_ptr 快照（O(1)，不再整份拷贝数据），用固定像素圆点画在最前面
    //（always-on-top）；闪烁相位用墙钟（steady_clock），这样仿真暂停时标记仍
    // 继续闪。采样上限防止异常接触爆量。
    static constexpr int kMaxContactMarkers = 256;
    // 物理线程调用（须持 sim.mtx）：按当前 d->contact 刷新标记点集。
    void sampleContactMarkersLocked(const mjModel* m, const mjData* d);

    std::atomic<bool>   m_contactMarkersEnabled {false};
    std::atomic<int>    m_contactMarkerMode {0};             // ContactMarkerMode
    std::atomic<int>    m_contactMarkerBlinkMilliHz {2500}; // 闪烁频率（mHz，2.5Hz）
    mutable std::mutex  m_contactMarkerMtx;
    // 不可变快照：生产者整份替换（make_shared），消费者只拷贝指针。
    std::shared_ptr<const std::vector<float>> m_contactMarkerPts;   // xyz 扁平
    float               m_contactMarkerSizePx = 12.0f;
    QVector4D           m_contactMarkerFill    {1.0f, 0.95f, 0.15f, 1.0f}; // 亮黄
    QVector4D           m_contactMarkerOutline {0.1f, 0.1f, 0.1f, 1.0f};   // 近黑描边


    // ------------------------------------------------------------------
    // 整场景描边（线稿叠加）
    // 物理线程在 mj_step/mj_forward 之后（持 sim.mtx）采样每个 geom 的世界位姿，
    // 发布不可变的 m_outlineSamples 快照（m_outlineMtx 保护，索引 = geomId）；
    // 渲染线程只取一次 shared_ptr，再按 scn.geoms 的可见集过滤后交给
    // OutlineRenderer 画进自建 G-buffer。
    // ------------------------------------------------------------------
    // 物理线程调用（须持 sim.mtx）：按当前 mjModel/mjData 刷新 geom 位姿快照。
    void sampleOutlineGeomsLocked(const mjModel* m, const mjData* d);

    std::atomic<bool>   m_outlineEnabled {false};
    mutable std::mutex  m_outlineMtx;
    // 不可变快照：生产者整份替换（make_shared），消费者只拷贝指针。
    std::shared_ptr<const std::vector<OutlineGeomSample>> m_outlineSamples;
    QVector4D           m_outlineColor {0.0f, 0.0f, 0.0f, 1.0f};
    float               m_outlineWidthPx = 1.2f;
    bool                m_outlineCreases = true;
    float               m_outlineCreaseAngleDeg = 60.0f;
    float               m_outlineDepthThreshold = 0.02f;
    std::unique_ptr<OutlineRenderer> m_outlineRenderer;  // 仅渲染线程触碰其 GL 资源


    // 必须在 m_sim->mtx 锁内调用：把 m_userScene 尾部的轨迹段全部重建
    //（末尾再让 m_gizmo.rebuildGeoms 追加 gizmo 段并写 ngeom）。
    // useLine=true 的轨迹只有 lineDirty 的才重建顶点，其余直接复用（O(轨迹条数)）。
    void rebuildTrajectoryGeomsLocked();

    // --- 以下三个额外要求持 m_trajLineMtx（渲染线程同时在读这些顶点）------------
    // 从 points 整条重建一条轨迹的顶点缓存（O(本轨迹点数)）。
    void rebuildTrajectoryLineBuffersLocked(TrajectoryState& t);
    // 刷新渲染快照（只拷贝 shared_ptr，O(轨迹条数)）。
    void publishTrajectoryLinesLocked();
    // 追加一个点并尽量就地更新顶点缓存；返回 false 表示调用方需要整条重建。
    bool appendTrajectoryPointLocked(TrajectoryState& t, const QVector3D& p);
    // 渲染线程专用（uistate 只在该线程被写）：把 3D 场景视口 rect[3] 从 m_sim->uistate
    // 刷新进下面的原子缓存，供 GUI 线程只读复用。
    void refreshSceneViewportCache();
    // 在 m_sim->mtx 锁内调用：3D 场景在 FBO 里的实际视口（MuJoCo UI 左右侧栏会把
    // 场景挤到中间，见 simulate.cc::UiLayout 的 uistate.rect[3]），换算到 item 逻辑
    // 像素、GL 约定（原点在左下）。读的是渲染线程刷新的原子缓存；拿不到时回退为
    // 整幅 (0, 0, width(), height())。
    void gizmoSceneViewportLocked(float& x, float& y, float& w, float& h) const;
    // 在 m_sim->mtx 锁内调用：由 scn 相机构造 view*proj 矩阵（视口取场景矩形，
    // 不是整幅 width()/height()），并输出世界相机位置。返回 false 表示相机/尺寸不可用。
    // 与 render_gl3.c 的 setView() 对齐：左右边界按 frustum_top/bottom × 场景宽高比展开
    //（mjvGLCamera::frustum_width 注释就是 "not used for rendering"），并叠加
    // scn.translate/rotate/scale 这个场景变换（enabletransform 打开时）；若场景被
    // MuJoCo UI 侧栏 inset，再叠加"场景视口 → 整幅"的裁剪空间变换。
    bool buildGizmoCameraLocked(QMatrix4x4& viewProj, QVector3D& camPos) const;
    // 必须在 m_sim->mtx 锁内调用：采样跟踪 site 的当前世界位置（米）。只要模型加载
    // 就成功（不依赖 gizmo 可见性 / 位姿缓存）。返回 false = 场景未加载。
    bool sampleTrackedSiteLocked(QVector3D& worldPos) const;
    // 必须在 m_sim->mtx 锁内调用：采样关节名/类型/当前 qpos
    //（原始单位：rad / m）。返回 false 表示场景未加载（三个输出清空）。
    bool sampleJointValuesLocked(QStringList& names, QVector<int>& types,
                                QVector<double>& values) const;
    // 处理场景鼠标：命中 gizmo 手柄则消费事件并返回 true（不转发给相机/MuJoCo）。
    bool gizmoHandleMousePress(const QPointF& pos);
    bool gizmoHandleMouseMove(const QPointF& pos);
    bool gizmoHandleMouseRelease();
    void gizmoUpdateHover(const QPointF& pos);
    // 必须在 m_sim->mtx 锁内调用：按当前 m, d 采样所有自动跟踪的轨迹。
    void sampleTrackedTrajectoriesLocked(const mjModel* m, const mjData* d);
    // 查找 trajectoryId 对应的状态，未找到返回 nullptr。
    TrajectoryState*       findTrajectory(int trajectoryId);
    const TrajectoryState* findTrajectory(int trajectoryId) const;

    // ------------------------------------------------------------------
    // 外部窄阶段碰撞接入状态
    // ------------------------------------------------------------------
    // filter / provider 由 setExternalNarrowPhase 写入；安装/卸载受 sim.mtx
    // 保护，安装期间仅由物理线程读取，未卸载前不可修改。
    ExternalPairFilter    m_extPairFilter;
    ExternalNarrowPhaseFn m_extNarrowPhase;

    // 装进 mjCOLLISIONFUNC[mjGEOM_MESH][mjGEOM_MESH] 的跳板（C 函数指针签名）。
    // MuJoCo 3.9 起窄相位回调收 mjPreContact*（不再是 mjContact*）。
    static int externalMeshCollisionThunk(const mjModel* m, mjData* d,
                                          mjPreContact* con, int g1, int g2,
                                          double margin);
    // 按传入的 mjModel* 在 s_narrowPhaseHosts 中反查对应实例；找不到返回 nullptr。
    static MujocoQuickItem* hostForModel(const mjModel* m);
    // 所有已安装外部窄阶段的实例。mjCOLLISIONFUNC 是进程级全局表，只 patch
    // 一次；跳板按传入的 mjModel* 在此表中匹配到对应实例，支持多实例并存。
    static std::vector<MujocoQuickItem*> s_narrowPhaseHosts;
    // 保护 s_narrowPhaseHosts / s_origMeshCollisionFn 的全局锁（跳板与安装/卸载
    // 可能来自不同实例的不同线程）。
    static std::mutex                    s_narrowPhaseMutex;
    // 被替换前的原始 mesh×mesh 碰撞函数（mjfCollision），最后一个实例卸载时恢复。
    static void*                         s_origMeshCollisionFn;
};
