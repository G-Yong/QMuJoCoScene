#include "MujocoQuickItem.h"
#include "MujocoQuickItemHelpers.h"
#include "QtPlatformUIAdapter.h"
#include "PointCloudRenderer.h"
#include "OutlineRenderer.h"

#include "simulate.h"
#include <mujoco/mujoco.h>
#include <mujoco/mjui.h>

#include <QOpenGLContext>
#include <QOffscreenSurface>
#include <QOpenGLFramebufferObject>
#include <QOpenGLExtraFunctions>
#include <QSurfaceFormat>
#include <QQuickWindow>
#include <QMouseEvent>
#include <QHoverEvent>
#include <QKeyEvent>
#include <QWheelEvent>
#include <QGuiApplication>
#include <QScreen>
#include <QDebug>
#include <QMetaObject>
#include <QThread>
#include <QVector2D>
#include <QMatrix3x3>
#include <QtMath>
#include <QSGSimpleTextureNode>
#include <QFileInfo>
#include <QDir>
#include <QPainter>
#include <QImage>
#include <QFont>
#include <QFontDatabase>
#include <QFontMetricsF>
#include <QStringList>
#include <QQuickItem>

#include <chrono>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <limits>
#include <unordered_map>
#include <vector>

namespace {
constexpr double  syncMisalign       = 0.1;
constexpr double  simRefreshFraction = 0.7;
constexpr int     kErrorLength       = 1024;
using Seconds = std::chrono::duration<double>;
// ROBOTSIM_CLOCK_DEBUG=1 时，物理线程每 60 次循环打印一次单调仿真时钟（诊断用）
const bool kSimClockDebug = qEnvironmentVariableIsSet("ROBOTSIM_CLOCK_DEBUG");
} // namespace

// 把辅助函数 / 结构暴露给本翻译单元（包括下面的 static 自由函数与
// MujocoQuickItem 成员函数实现）。
using namespace mqi_detail;

// ===========================================================================
// 执行器 ↔ 控制分量映射
//
// MuJoCo 3.11 起一个执行器可以占用多个 ctrl 分量（<pid> 的 pos/vel/ff、
// <orientation> 的 3 或 4 个输入、<dcmotor> 的 voltage 等），此时
//     m->nactuator（执行器个数） != m->nu（控制分量总数）
// **执行器 id 不再等于 ctrl 下标**。任何 d->ctrl[...] 访问都必须经
// actuator_ctrladr / actuator_ctrlnum 换算，否则一旦引入多输入执行器就会
// 静默写错分量。
//
// 同理 actuator_gear / actuator_length* 是 **按力输出编号**（nout）存的，
// 多输出执行器（orientation，outnum = 3）要用 actuator_outadr 定位。
//
// 本文件统一约定：
//   - 形如 actuatorId / actuatorIndex 的参数 = mjModel::nactuator 下标；
//   - 形如 ctrlIndex / addr        的参数 = mjModel::nu 下标（平铺控制向量）。
// ===========================================================================

// 执行器 → 第一个控制分量的下标；越界返回 -1。
static inline int actuatorCtrlAddr(const mjModel* m, int actuatorId) {
    return (m && actuatorId >= 0 && actuatorId < m->nactuator)
               ? m->actuator_ctrladr[actuatorId] : -1;
}

// 执行器占用的控制分量个数（单输入执行器为 1）；越界返回 0。
static inline int actuatorCtrlNum(const mjModel* m, int actuatorId) {
    return (m && actuatorId >= 0 && actuatorId < m->nactuator)
               ? m->actuator_ctrlnum[actuatorId] : 0;
}

// 执行器 → 第一个力输出的下标（actuator_gear 等 nout 数组的索引）；越界返回 -1。
static inline int actuatorOutAddr(const mjModel* m, int actuatorId) {
    return (m && actuatorId >= 0 && actuatorId < m->nactuator)
               ? m->actuator_outadr[actuatorId] : -1;
}

// 载入模型后检查是否存在多输入执行器：这类执行器只能用多值接口操作，
// 单值接口（setControl / control / resetSimulationToState 的 controlValues）
// 会拒绝写入。这里在载入时主动报一次，避免运行时出现"静默写错分量"。
static void warnOnMultiInputActuators(const mjModel* m, const char* where)
{
    if (!m) return;
    QStringList multi;
    for (int i = 0; i < m->nactuator; ++i) {
        const int n = m->actuator_ctrlnum[i];
        if (n == 1) continue;
        const char* raw = mj_id2name(m, mjOBJ_ACTUATOR, i);
        multi << QStringLiteral("%1(ctrlnum=%2)")
                     .arg(raw ? QString::fromUtf8(raw) : QString::number(i))
                     .arg(n);
    }
    if (!multi.isEmpty()) {
        qWarning().noquote()
            << "MujocoQuickItem[" << (where ? where : "?")
            << "]: 检测到多输入执行器（一个执行器占多个 ctrl 分量），"
               "单值接口 setControl/control 对它们无效，请改用 "
               "setControlVector/controlVector："
            << multi.join(QStringLiteral(", "));
    }
}

// 前向声明（定义在文件后段）：锁内把控制值写穿到 d->ctrl。
// 注意参数含义 —— ctrlIndex 是 **nu 下标**（平铺控制向量），
// actuatorId 是 **nactuator 下标**（执行器）。
static inline bool applyControlAtCtrlIndex(mujoco::Simulate& sim, int ctrlIndex, double value);
static inline bool applyActuatorControl(mujoco::Simulate& sim, int actuatorId, double value);

// 缓入缓出函数（cubic ease-in-out），用于相机过渡。
static float easeInOutCubic(float t) {
    return t < 0.5f ? 4.0f * t * t * t
                     : 1.0f - std::pow(-2.0f * t + 2.0f, 3.0f) / 2.0f;
}

// gizmo 的纯数学辅助 + 尺寸常量 + 状态/几何/命中/拖动，已剥离到 DragTeachGizmo。
// 这里只保留编排：见本类的 gizmoHandle*/buildGizmoCameraLocked/sampleTrackedSiteLocked。

// ===========================================================================
// MujocoFboRenderer：Qt Quick scenegraph 渲染线程
// ===========================================================================
namespace {
class MujocoFboRenderer : public QQuickFramebufferObject::Renderer {
public:
    explicit MujocoFboRenderer() = default;

    QOpenGLFramebufferObject* createFramebufferObject(const QSize& size) override {
        QOpenGLFramebufferObjectFormat fmt;
        // 我们只需要颜色 attachment：blit 不需要深度 / 模板，
        // 去掉可以节省大窗口下的显存带宽。
        fmt.setAttachment(QOpenGLFramebufferObject::NoAttachment);
        fmt.setSamples(0);
        return new QOpenGLFramebufferObject(size, fmt);
    }

    void synchronize(QQuickFramebufferObject* qitem) override {
        m_item = static_cast<MujocoQuickItem*>(qitem);
    }

    void render() override {
        if (!m_item) return;
        unsigned int srcTex = m_item->currentSourceTexture();
        QSize srcSize       = m_item->currentSourceSize();
        QOpenGLFramebufferObject* dst = framebufferObject();
        if (!dst) return;

        auto* glctx = QOpenGLContext::currentContext();
        if (!glctx) return;
        QOpenGLExtraFunctions* gl = glctx->extraFunctions();

        // 即便还没有源纹理，也至少把 Quick FBO 清成不透明背景，
        // 避免出现未定义内容
        gl->glViewport(0, 0, dst->width(), dst->height());
        gl->glClearColor(0.2f, 0.3f, 0.4f, 1.0f);
        gl->glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

        if (!srcTex || srcSize.isEmpty()) return;

        // 用一个临时 read FBO 把共享纹理 attach 上来，
        // blit 到 Quick 提供的 draw FBO
        if (!m_readFbo) {
            gl->glGenFramebuffers(1, &m_readFbo);
        }
        gl->glBindFramebuffer(GL_READ_FRAMEBUFFER, m_readFbo);
        gl->glFramebufferTexture2D(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                                   GL_TEXTURE_2D, srcTex, 0);
        gl->glBindFramebuffer(GL_DRAW_FRAMEBUFFER, dst->handle());
        gl->glBlitFramebuffer(0, 0, srcSize.width(), srcSize.height(),
                              0, 0, dst->width(), dst->height(),
                              GL_COLOR_BUFFER_BIT, GL_LINEAR);
        // 解绑，避免影响 Quick 后续状态
        gl->glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
        gl->glBindFramebuffer(GL_FRAMEBUFFER, dst->handle());
        m_item->window()->resetOpenGLState();

        // 告知 mujoco 渲染线程：共享纹理已被取走，可以生成下一帧。
        m_item->notifyFrameConsumed();
    }

    ~MujocoFboRenderer() override {
        if (m_readFbo && QOpenGLContext::currentContext()) {
            QOpenGLContext::currentContext()->extraFunctions()
                ->glDeleteFramebuffers(1, &m_readFbo);
        }
    }

private:
    MujocoQuickItem* m_item = nullptr;
    unsigned int     m_readFbo = 0;
};
} // namespace

// ===========================================================================
// MujocoQuickItem
// ===========================================================================
MujocoQuickItem::MujocoQuickItem(QQuickItem* parent)
    : QQuickFramebufferObject(parent) {
    qRegisterMetaType<JointInfo>();
    qRegisterMetaType<ActuatorInfo>();
    qRegisterMetaType<SceneObjectInfo>();
    qRegisterMetaType<ContactInfo>();
    qRegisterMetaType<CameraState>();
    setMirrorVertically(true); // mjr 是 OpenGL bottom-up，Quick 绘制时翻一下
    setAcceptedMouseButtons(Qt::AllButtons);
    setAcceptHoverEvents(true);
    setFlag(ItemHasContents, true);
    setActiveFocusOnTab(true);
}

MujocoQuickItem::~MujocoQuickItem() {
    // 若本实例仍持有外部窄阶段接入，先注销（并在本实例是最后一个时
    // 恢复全局碰撞函数表），避免 closeScene 之后留下指向已析构实例的全局回调。
    setExternalNarrowPhase(nullptr, nullptr);
    closeScene();
}

QQuickFramebufferObject::Renderer* MujocoQuickItem::createRenderer() const {
    return new MujocoFboRenderer();
}

void MujocoQuickItem::setXmlPath(const QString& path) {
    if (m_xmlPath == path) return;
    m_xmlPath = path;
    emit xmlPathChanged();
    if (m_running.load()) loadScene(path);
}

unsigned int MujocoQuickItem::currentSourceTexture() const {
    return m_adapterRaw ? m_adapterRaw->offscreenColorTexture() : 0u;
}
QSize MujocoQuickItem::currentSourceSize() const {
    if (!m_adapterRaw) return {};
    return {m_adapterRaw->offscreenWidth(), m_adapterRaw->offscreenHeight()};
}

void MujocoQuickItem::notifyFrameConsumed() {
    if (m_adapterRaw) m_adapterRaw->NotifyConsumed();
}

// ----------------------------------------------------------------- 场景生命周期 ----
void MujocoQuickItem::setLastError(const QString& err) {
    std::lock_guard<std::mutex> lk(m_errorMtx);
    m_lastError = err;
}

QString MujocoQuickItem::lastError() const {
    std::lock_guard<std::mutex> lk(m_errorMtx);
    return m_lastError;
}

bool MujocoQuickItem::ensureBackendStarted() {
    if (m_running.exchange(true)) {
        return true; // 已启动
    }

    // 1) 离屏 surface（QWindow-less 渲染）
    m_surface = new QOffscreenSurface();
    QSurfaceFormat fmt = QSurfaceFormat::defaultFormat();
    if (fmt.majorVersion() < 3) {
        fmt.setVersion(3, 3);
        fmt.setProfile(QSurfaceFormat::CompatibilityProfile);
    }
    fmt.setDepthBufferSize(24);
    fmt.setStencilBufferSize(8);
    m_surface->setFormat(fmt);
    m_surface->create();

    // 2) GL context，必须 Qt 主线程创建；与 Qt Quick 共享 (Qt::AA_ShareOpenGLContexts)
    m_ctx = new QOpenGLContext();
    m_ctx->setFormat(fmt);
    m_ctx->setShareContext(QOpenGLContext::globalShareContext());
    if (!m_ctx->create()) {
        const QString err = QStringLiteral("GL context create failed");
        qWarning() << "MujocoQuickItem:" << err;
        setLastError(err);
        delete m_ctx; m_ctx = nullptr;
        if (m_surface) { m_surface->destroy(); delete m_surface; m_surface = nullptr; }
        m_running.store(false);
        return false;
    }

    // 推到渲染线程（通过先释放线程亲和性到 nullptr，再由渲染线程接手）
    m_ctx->moveToThread(nullptr);
    m_surface->moveToThread(nullptr);

    updateGeometryToAdapter();

    m_renderThread  = std::thread(&MujocoQuickItem::renderThreadMain,  this);
    m_physicsThread = std::thread(&MujocoQuickItem::physicsThreadMain, this);

    return true;
}

void MujocoQuickItem::closeScene() {
    if (!m_running.exchange(false)) return;

    if (m_sim) m_sim->exitrequest.store(1);
    if (m_adapterRaw) m_adapterRaw->PostClose();

    if (m_physicsThread.joinable()) m_physicsThread.join();
    if (m_renderThread.joinable())  m_renderThread.join();

    if (m_userScene) {
        mjv_freeScene(m_userScene);
        delete m_userScene;
        m_userScene = nullptr;
    }
    m_trajectories.clear();
    m_staticVisualGeomCount = 0;
    invalidateNameCache();   // 模型即将销毁：名字缓存（含 site id）全部失效
    {
        // 渲染线程已 join，这里清掉批量线段，避免下次加载前残留旧场景的轨迹。
        std::lock_guard<std::mutex> lk(m_trajLineMtx);
        m_trajLineBatches.clear();
    }
    {
        std::lock_guard<std::mutex> lk(m_pointCloudMtx);
        m_pointClouds.clear();
    }

    m_sim.reset();
    // 渲染线程退出前已把 m_ctx / m_surface 的线程亲和性释放为 nullptr，
    // 这里可以安全地从当前（主）线程拾起、销毁。
    if (m_ctx) {
        m_ctx->moveToThread(QThread::currentThread());
        delete m_ctx;
        m_ctx = nullptr;
    }
    if (m_surface) {
        m_surface->moveToThread(QThread::currentThread());
        m_surface->destroy();
        delete m_surface;
        m_surface = nullptr;
    }
    m_adapterRaw = nullptr;

    // 清理待加载请求
    {
        std::lock_guard<std::mutex> lk(m_pendingMtx);
        m_pendingFile.clear();
        m_pendingData.clear();
        m_pendingFormat.clear();
    }
    m_hasPendingLoad.store(false);
}

bool MujocoQuickItem::loadScene(const QString& filename) {
    QFileInfo checkFile(filename);
    if (filename.isEmpty() || !checkFile.exists() || !checkFile.isFile()) {
        const QString err = QStringLiteral("Scene file does not exist: %1").arg(filename);
        qWarning() << "MujocoQuickItem:" << err;
        setLastError(err);
        emit sceneLoadFailed(err);
        return false;
    }

    if (!ensureBackendStarted()) {
        emit sceneLoadFailed(lastError());
        return false;
    }

    {
        std::lock_guard<std::mutex> lk(m_pendingMtx);
        m_pendingFile = filename;
        m_pendingData.clear();
        m_pendingFormat.clear();
    }
    m_hasPendingLoad.store(true);
    return true;
}

bool MujocoQuickItem::loadSceneFromData(const QByteArray& data, const QString& format) {
    if (data.isEmpty()) {
        const QString err = QStringLiteral("Scene data is empty");
        qWarning() << "MujocoQuickItem:" << err;
        setLastError(err);
        emit sceneLoadFailed(err);
        return false;
    }

    QString suffix = format.trimmed().toLower();
    if (suffix.startsWith(QLatin1Char('.'))) suffix.remove(0, 1);
    if (suffix != QLatin1String("xml") && suffix != QLatin1String("mjb")) {
        const QString err = QStringLiteral("Unsupported scene format: %1 (expected 'xml' or 'mjb')").arg(format);
        qWarning() << "MujocoQuickItem:" << err;
        setLastError(err);
        emit sceneLoadFailed(err);
        return false;
    }

    if (!ensureBackendStarted()) {
        emit sceneLoadFailed(lastError());
        return false;
    }

    // 直接把缓冲交给物理线程，由它走 mj_parseXMLString / mj_loadModelBuffer。
    // 写入时清空 m_pendingFile，保证“内存”与“磁盘路径”两种请求互斥。
    {
        std::lock_guard<std::mutex> lk(m_pendingMtx);
        m_pendingData   = data;
        m_pendingFormat = suffix;
        m_pendingFile.clear();
    }
    m_hasPendingLoad.store(true);
    return true;
}

bool MujocoQuickItem::loadSceneFromXml(const QString& xml) {
    return loadSceneFromData(xml.toUtf8(), QStringLiteral("xml"));
}

void MujocoQuickItem::withSimulation(std::function<void(const mjModel*, mjData*)> callback) const {
    if (!m_sim) return;
    std::unique_lock<std::recursive_mutex> lk(m_sim->mtx);
    if (!m_sim->m_ || !m_sim->d_) return;
    callback(m_sim->m_, m_sim->d_);
}

void MujocoQuickItem::withMutableSimulation(std::function<void(mjModel*, mjData*)> callback) {
    if (!m_sim) return;
    std::unique_lock<std::recursive_mutex> lk(m_sim->mtx);
    if (!m_sim->m_ || !m_sim->d_) return;
    callback(m_sim->m_, m_sim->d_);
    lk.unlock();
    requestRenderUpdate();
}

namespace {
qint64 mqiNowMs() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
} // namespace

bool MujocoQuickItem::isSettledLocked(const mjModel* m, mjData* d, double posTol, double velTol)
{
    // 所有关节速度趋零
    for (int i = 0; i < m->nv; ++i)
        if (std::abs(d->qvel[i]) > velTol) return false;
    // 被驱动关节位置收敛到 ctrl 目标（position 伺服：ctrl = gear * qpos）。
    // 按 **执行器**（nactuator）遍历，ctrl 分量经 ctrladr 定位、gear 经 outadr
    // 定位；多输入执行器（pid/orientation）没有单一的"位置目标"，跳过。
    for (int a = 0; a < m->nactuator; ++a) {
        if (m->actuator_trntype[a] != mjTRN_JOINT)
            continue;
        if (m->actuator_ctrlnum[a] != 1)
            continue;   // 多输入执行器：ctrl 不是单一位置目标
        const int jid = m->actuator_trnid[2 * a];
        if (jid < 0 || jid >= m->njnt)
            continue;
        const int type = m->jnt_type[jid];
        if (type != mjJNT_HINGE && type != mjJNT_SLIDE)
            continue;   // 只检查单自由度被驱动关节
        const double target = d->ctrl[m->actuator_ctrladr[a]];
        const double cur = d->qpos[m->jnt_qposadr[jid]] * m->actuator_gear[6 * m->actuator_outadr[a]];
        if (std::abs(cur - target) > posTol) return false;
    }
    return true;
}

bool MujocoQuickItem::simulationClockActive() const {
    if (!m_sim) return false;
    std::unique_lock<std::recursive_mutex> lk(m_sim->mtx);
    return m_sim->m_ != nullptr && m_sim->run != 0;
}

bool MujocoQuickItem::waitUntilSimulationSeconds(double targetSeconds, int timeoutMs,
                                                 const std::function<bool()> &abort)
{
    if (!m_sim) return true;   // 无仿真：当作已到达，调用方自然退化
    const auto deadline = std::chrono::steady_clock::now()
                        + std::chrono::milliseconds(timeoutMs > 0 ? timeoutMs : 0);
    // 首次加锁最多等一个 burst；锁内只做原子读与 abort 检查，等待时释放锁
    std::unique_lock<std::recursive_mutex> lk(m_sim->mtx);
    while (true) {
        if (abort && abort())                                     return false;
        if (m_simSeconds.load() >= targetSeconds)                  return true;
        if (timeoutMs > 0 && std::chrono::steady_clock::now() >= deadline) return false;
        // 20ms 只是给 abort() 一个有界响应；正常推进由物理线程 notify_all 唤醒
        m_simClockCv.wait_for(lk, std::chrono::milliseconds(20));
    }
}

QVariantList MujocoQuickItem::qposSnapshot() const {
    QVariantList out;
    if (!m_sim) return out;
    std::unique_lock<std::recursive_mutex> lk(m_sim->mtx);
    if (!m_sim->m_ || !m_sim->d_) return out;
    const int nq = m_sim->m_->nq;
    out.reserve(nq);
    for (int i = 0; i < nq; ++i) out.append(m_sim->d_->qpos[i]);
    return out;
}

void MujocoQuickItem::noteSimStep(const mjModel* m) {
    m_simSteps.fetch_add(1, std::memory_order_relaxed);
    // 单写者（物理线程 / 单步按钮），load+store 足够，且不依赖 C++20 的原子浮点算术
    m_simSeconds.store(m_simSeconds.load() + (m ? m->opt.timestep : 0.0));
}

bool MujocoQuickItem::isSettled(double posTol, double velTol) const
{
    bool settled = true;
    withSimulation([&](const mjModel* m, mjData* d) {
        settled = isSettledLocked(m, d, posTol, velTol);
    });
    return settled;
}

void MujocoQuickItem::stopWhenSettled(double posTol, double velTol, int stableMs, int timeoutMs)
{
    if (!m_sim) return;
    std::lock_guard<std::recursive_mutex> lk(m_sim->mtx);
    if (m_sim->run == 0) return;   // 已停则无需等待
    m_settleStop.active    = true;
    m_settleStop.posTol    = posTol;
    m_settleStop.velTol    = velTol;
    m_settleStop.stableMs  = stableMs;
    m_settleStop.timeoutMs = timeoutMs;
    m_settleStop.armMs     = static_cast<qint64>(m_simSeconds.load() * 1000.0);
    m_settleStop.settledMs = -1;
}

void MujocoQuickItem::cancelStopWhenSettled()
{
    if (!m_sim) return;
    std::lock_guard<std::recursive_mutex> lk(m_sim->mtx);
    m_settleStop.active    = false;
    m_settleStop.settledMs = -1;
}

void MujocoQuickItem::requestRenderUpdate() {
    if (QThread::currentThread() == thread()) {
        update();
    } else {
        QMetaObject::invokeMethod(this, "update", Qt::QueuedConnection);
    }
}

void MujocoQuickItem::applyBooleanPropertiesTo(mujoco::Simulate& sim) {
    sim.run = boolToInt(m_simulationRunning.load());
    sim.help = boolToInt(m_helpVisible.load());
    sim.info = boolToInt(m_infoVisible.load());
    sim.profiler = boolToInt(m_profilerVisible.load());
    sim.sensor = boolToInt(m_sensorVisible.load());
    sim.pause_update = boolToInt(m_pauseUpdateEnabled.load());
    sim.busywait = boolToInt(m_busyWaitEnabled.load());
    sim.ui0_enable = boolToInt(m_leftUiVisible.load());
    sim.ui1_enable = boolToInt(m_rightUiVisible.load());
    sim.status_overlay = boolToInt(m_statusOverlayVisible.load());

    const int fullscreen = boolToInt(m_fullscreenRequested.load());
    if (sim.fullscreen != fullscreen && sim.platform_ui) {
        sim.platform_ui->ToggleFullscreen();
    }
    sim.fullscreen = fullscreen;

    sim.vsync = boolToInt(m_vSyncEnabled.load());
    if (sim.platform_ui) sim.platform_ui->SetVSync(sim.vsync);

    sim.pending_.ui_update_simulation = true;
    sim.pending_.ui_update_rendering = true;
}

bool MujocoQuickItem::withSimulateLocked(const std::function<void(mujoco::Simulate&)>& callback) {
    if (!m_sim) return false;
    {
        std::unique_lock<std::recursive_mutex> lk(m_sim->mtx);
        callback(*m_sim);
    }
    requestRenderUpdate();
    return true;
}

bool MujocoQuickItem::ensureUserSceneLocked(mujoco::Simulate& sim) {
    if (!m_userScene) {
        m_userScene = new mjvScene;
        mjv_defaultScene(m_userScene);
        mjv_makeScene(nullptr, m_userScene, mujoco::Simulate::kMaxGeom);

        // mjv_makeScene 会把 flags 填成 MuJoCo 默认值（如 Cull Face=1）。而 simulate.cc
        // 的 user-scn 补丁会把 user_scn 的「flag 变化」回写进 scn.flags —— 若新建的
        // user_scn 与 scn.flags 不一致，就会把主线程刚设好的渲染 flag
        // （例如 mjRND_CULL_FACE=0）静默冲掉：setRenderingFlag() 返回 true 却不生效。
        // 这里新建时主动对齐两边（含 _prev_，避免被误判为「用户改了 flag」）。
        for (int i = 0; i < mjNRNDFLAG; ++i) {
            m_userScene->flags[i]        = sim.scn.flags[i];
            sim.user_scn_flags_prev_[i]  = sim.scn.flags[i];
        }
    }
    if (!m_userScene->geoms || m_userScene->maxgeom <= 0) {
        setLastError(QStringLiteral("Failed to create MuJoCo user scene"));
        return false;
    }
    sim.user_scn = m_userScene;
    return true;
}

void MujocoQuickItem::setSimulationRunning(bool running) {
    if (m_simulationRunning.exchange(running) == running) return;
    bool hideGizmo = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        sim.run = boolToInt(running);
        if (sim.run) {
            sim.scrub_index = 0;
            sim.pert.active = 0;
            // 仿真开始运行：自动隐藏拖动示教 gizmo。
            m_axisGizmo.setVisible(false);
            if (m_gizmo.setVisible(false)) {
                rebuildTrajectoryGeomsLocked();
                hideGizmo = true;
            }
        }
        sim.pending_.ui_update_simulation = true;
    });
    if (hideGizmo) emit gizmoVisibleChanged();
    emit simulationRunningChanged();
}

bool MujocoQuickItem::toggleSimulationRunning() {
    setSimulationRunning(!simulationRunning());
    return true;
}

bool MujocoQuickItem::stepSimulationForward() {
    bool applied = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        if (sim.is_passive_ || !sim.m_ || !sim.d_ || sim.run) return;
        if (sim.scrub_index < 0) {
            sim.scrub_index++;
            sim.pending_.load_from_history = true;
            sim.pending_.ui_update_simulation = true;
        } else {
            mj_step(sim.m_, sim.d_);
            noteSimStep(sim.m_);   // 保持时钟与物理同步（手动单步）
            sim.AddToHistory();
            bumpHistoryDepth(sim);
        }
        applied = true;
    });
    return applied;
}

bool MujocoQuickItem::stepSimulationBackward() {
    bool applied = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        if (sim.is_passive_ || !sim.m_) return;
        sim.run = 0;
        // 硬件下界 1-nhistory_，同时不得回退到尚未记录的区间（-historyDepth）。
        const int lower = mjMAX(1 - sim.nhistory_, -m_historyDepth.load());
        sim.scrub_index = mjMAX(sim.scrub_index - 1, lower);
        sim.pending_.load_from_history = true;
        sim.pending_.ui_update_simulation = true;
        applied = true;
    });
    if (applied && m_simulationRunning.exchange(false)) {
        emit simulationRunningChanged();
    }
    return applied;
}

bool MujocoQuickItem::seekHistory(int scrubIndex) {
    bool applied = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        if (sim.is_passive_ || !sim.m_) return;
        // 夹取到 [lower, 0]：lower 取硬件下界与已记录深度中更靠近 0 的一侧。
        const int lower = mjMAX(1 - sim.nhistory_, -m_historyDepth.load());
        int idx = scrubIndex;
        if (idx > 0)     idx = 0;
        if (idx < lower) idx = lower;
        sim.run = 0;
        sim.scrub_index = idx;
        sim.pending_.load_from_history = true;
        sim.pending_.ui_update_simulation = true;
        applied = true;
    });
    if (applied && m_simulationRunning.exchange(false)) {
        emit simulationRunningChanged();
    }
    return applied;
}

void MujocoQuickItem::bumpHistoryDepth(const mujoco::Simulate& sim) {
    const int cap = sim.nhistory_ > 0 ? sim.nhistory_ - 1 : 0;
    const int d = m_historyDepth.load();
    if (d < cap) m_historyDepth.store(d + 1);
}

bool MujocoQuickItem::resetSimulation() {
    bool applied = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        if (sim.is_passive_ || !sim.m_ || !sim.d_) return;
        sim.pending_.reset = true;
        sim.scrub_index = 0;
        m_historyDepth.store(0);
        applied = true;
    });
    return applied;
}

bool MujocoQuickItem::resetSimulationToState(const QVariantMap& jointValues,
                                             const QVariantMap& controlValues) {
    bool applied = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        if (sim.is_passive_ || !sim.m_ || !sim.d_) return;

        // 1) 全量物理复位（等价 resetSimulation 的 mj_resetData 语义）。
        mj_resetData(sim.m_, sim.d_);
        sim.scrub_index = 0;
        m_historyDepth.store(0);

        // 2) 同步 Simulate 的 qpos/ctrl 影子缓存，避免下一次 Sync 用旧缓存回写。
        //    这里按 **平铺 ctrl 分量**（nu）遍历，与 d_->ctrl 一一对应。
        resyncSimulateQposCaches(sim);
        const int nu = static_cast<int>(sim.m_->nu);
        for (int i = 0; i < nu; ++i)
            applyControlAtCtrlIndex(sim, i, sim.d_->ctrl[i]);

        // 3) 覆盖指定关节的 qpos（按名，仅 hinge/slide）。
        for (auto it = jointValues.cbegin(); it != jointValues.cend(); ++it) {
            const int id = mj_name2id(sim.m_, mjOBJ_JOINT, it.key().toUtf8().constData());
            if (!isValidIndex(id, static_cast<int>(sim.m_->njnt))) continue;
            const int type = sim.m_->jnt_type[id];
            if (type != mjJNT_SLIDE && type != mjJNT_HINGE) continue;
            setHingeJointValue(sim.m_, sim.d_, sim.qpos_, sim.qpos_prev_, id,
                               it.value().toDouble());
        }

        // 4) 覆盖指定执行器的 ctrl（按名），让位置伺服保持在目标姿态。
        //    名称解析出来的是 **执行器 id**（nactuator 下标），故走执行器接口；
        //    多输入执行器没有单一控制值，会被拒绝（需改用 setControlVector）。
        for (auto it = controlValues.cbegin(); it != controlValues.cend(); ++it) {
            const int id = mj_name2id(sim.m_, mjOBJ_ACTUATOR, it.key().toUtf8().constData());
            if (!isValidIndex(id, static_cast<int>(sim.m_->nactuator))) continue;
            applyActuatorControl(sim, id, it.value().toDouble());
        }

        // 5) 前向运动学刷新世界位姿，标记 UI 重绘。
        mj_forward(sim.m_, sim.d_);
        markUiRefresh(sim);
        applied = true;
    });
    return applied;
}

bool MujocoQuickItem::zeroControls() {
    bool applied = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        if (sim.is_passive_ || !sim.m_ || !sim.d_) return;
        // 用 mj_resetCtrl 求中性值（零；四元数输入复位成单位四元数而不是 0），
        // 并把结果同步进 staging(ctrl_/ctrl_prev_)——否则帧循环 Sync() 里
        // "ctrl_ != ctrl_prev_ 就回写 d_->ctrl" 的规则会把刚清零的结果覆盖回旧值。
        mj_resetCtrl(sim.m_, sim.d_);
        const int nu = static_cast<int>(sim.m_->nu);
        for (int i = 0; i < nu; ++i) {
            const double v = sim.d_->ctrl[i];
            if (i < static_cast<int>(sim.ctrl_.size())) sim.ctrl_[i] = v;
            if (static_cast<size_t>(i) < sim.ctrl_prev_.size()) sim.ctrl_prev_[i] = v;
        }
        sim.pending_.ui_update_ctrl = true;
        sim.pending_.ui_update_simulation = true;
        applied = true;
    });
    return applied;
}

bool MujocoQuickItem::setKeyframeIndex(int index) {
    bool applied = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        if (!sim.m_ || !isValidIndex(index, sim.nkey_)) return;
        sim.key = index;
        sim.pending_.ui_update_simulation = true;
        applied = true;
    });
    return applied;
}

bool MujocoQuickItem::loadKeyframe() {
    bool applied = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        if (sim.is_passive_ || !sim.m_ || !sim.d_ || !isValidIndex(sim.key, sim.nkey_)) return;
        sim.pending_.load_key = true;
        applied = true;
    });
    return applied;
}

bool MujocoQuickItem::saveKeyframe() {
    bool applied = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        if (sim.is_passive_ || !sim.m_ || !sim.d_ || !isValidIndex(sim.key, sim.nkey_)) return;
        sim.pending_.save_key = true;
        applied = true;
    });
    return applied;
}

bool MujocoQuickItem::saveSceneAsXml(const QString& filename) {
    bool saved = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        if (!sim.m_) {
            setLastError(QStringLiteral("Scene is not loaded"));
            return;
        }
        if (!m_editSpec) {
            setLastError(QStringLiteral("Current scene has no editable MuJoCo spec; load an XML scene before saving as XML"));
            return;
        }

        // 不能走 vendored Simulate 的 pending_.save_xml（即 mj_saveLastXML）：我们的加载
        // 路径是 mj_parseXML(+String) + mj_compile，没有登记「最后加载的 XML」，
        // mj_saveLastXML 会直接返回 "No XML model loaded"。这里改为：
        //   1) 把编译期模型上的运行时改动（拖动/摆放/缩放/新增物体）回写进 spec；
        //   2) 用 mj_saveXML 从 spec 写出（3.16 起 copyBack 会拒绝 spec 表达不了的改动，
        //      并给出元素名，比静默丢弃好）。
        // 直接改 m_editSpec 是有意的：copyBack 失败时不会拷贝任何值，成功后 spec 与
        // 模型保持一致（与 addPrimitive 的流程相同）。
        if (!mj_copyBack(m_editSpec, sim.m_)) {
            const char* specErr = mjs_getError(m_editSpec);
            const QString reason = specErr && specErr[0]
                ? QString::fromUtf8(specErr)
                : QStringLiteral("Failed to copy current model values back to MuJoCo spec");
            setLastError(reason);
            return;
        }

        char error[kErrorLength] = "";
        const QByteArray utf8Path = filename.toUtf8();
        // mj_saveXML 的约定是 0 = 成功、-1 = 失败（与 mj_saveLastXML 的 1/0 相反）。
        if (mj_saveXML(m_editSpec, utf8Path.constData(), error, sizeof(error)) != 0) {
            setLastError(error[0] ? QString::fromUtf8(error)
                                  : QStringLiteral("Failed to save scene XML"));
            return;
        }

        setLastError(QString());
        saved = true;
    });
    return saved;
}

bool MujocoQuickItem::saveSceneAsMjb(const QString& filename) {
    bool applied = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        if (!sim.m_) return;
        sim.pending_.save_mjb = filename.toStdString();
        applied = true;
    });
    return applied;
}

bool MujocoQuickItem::addPrimitive(PrimitiveType type,
                                   const QVector3D& position,
                                   const QVector3D& size,
                                   double mass,
                                   bool freeJoint,
                                   const QString& name) {
    QVariantList types;
    QVariantList positions;
    QVariantList sizes;
    types.append(static_cast<int>(type));
    positions.append(QVariant::fromValue(position));
    sizes.append(QVariant::fromValue(size));

    const QVariantList bodyIds = addPrimitiveRequests(types, positions, sizes,
                                                      mass, freeJoint, name, true);
    return !bodyIds.isEmpty();
}

QVariantList MujocoQuickItem::addPrimitives(const QVariantList& types,
                                            const QVariantList& positions,
                                            const QVariantList& sizes,
                                            double mass,
                                            bool freeJoint,
                                            const QString& namePrefix)
{
    return addPrimitiveRequests(types, positions, sizes,
                                mass, freeJoint, namePrefix, false);
}

QVariantList MujocoQuickItem::addPrimitiveRequests(const QVariantList& types,
                                                   const QVariantList& positions,
                                                   const QVariantList& sizes,
                                                   double mass,
                                                   bool freeJoint,
                                                   const QString& namePrefix,
                                                   bool useExactSingleName)
{
    std::vector<PrimitiveRequest> requests;
    QString error;
    const QString effectivePrefix = namePrefix.trimmed().isEmpty() ? QStringLiteral("primitive") : namePrefix.trimmed();
    if (!buildPrimitiveRequests(types, positions, sizes, QVariantList(),
                                QVector4D(0.2f, 0.6f, 0.9f, 1.0f),
                                effectivePrefix, &requests, &error)) {
        setLastError(error);
        return {};
    }
    if (useExactSingleName && requests.size() == 1) {
        requests[0].name = namePrefix.trimmed();
    }
    if (requests.empty()) {
        setLastError(QString());
        return {};
    }

    if (!m_sim) {
        setLastError(QStringLiteral("Scene is not loaded"));
        return {};
    }

    mjModel* modelForReload = nullptr;
    mjData* dataForReload = nullptr;
    QByteArray displayedFilename;
    std::vector<QString> addedBodyNames;
    QVariantList bodyIds;

    {
        std::unique_lock<std::recursive_mutex> lk(m_sim->mtx);
        if (!m_sim->m_ || !m_sim->d_) {
            setLastError(QStringLiteral("Scene is not loaded"));
            return {};
        }
        if (!m_editSpec) {
            setLastError(QStringLiteral("Current scene is not editable; load an XML scene before adding primitives"));
            return {};
        }

        mjSpec* spec = mj_copySpec(m_editSpec);
        if (!spec) {
            setLastError(QStringLiteral("Failed to copy MuJoCo spec"));
            return {};
        }

        if (!mj_copyBack(spec, m_sim->m_)) {
            // MuJoCo 3.16 起 copyBack 会拒绝“spec 表达不了”的运行时改动，并给出元素名。
            const char* specErr = mjs_getError(spec);
            const QString reason = specErr && specErr[0]
                ? QString::fromUtf8(specErr)
                : QStringLiteral("Failed to copy current model values back to MuJoCo spec");
            mj_deleteSpec(spec);
            setLastError(reason);
            return {};
        }

        mjsBody* world = mjs_findBody(spec, "world");
        if (!world) {
            mj_deleteSpec(spec);
            setLastError(QStringLiteral("Failed to find MuJoCo world body in spec"));
            return {};
        }

        addedBodyNames.reserve(requests.size());
        for (size_t i = 0; i < requests.size(); ++i) {
            const PrimitiveRequest& request = requests[i];
            const QString baseName = request.name.trimmed().isEmpty()
                ? QStringLiteral("primitive_%1").arg(m_sim->m_->nbody + static_cast<int>(i))
                : request.name;
            const QString bodyName = uniqueObjectName(m_sim->m_, addedBodyNames, mjOBJ_BODY, baseName);
            const QString geomName = uniqueObjectName(m_sim->m_, {}, mjOBJ_GEOM, bodyName + QStringLiteral("_geom"));

            mjsBody* body = mjs_addBody(world, nullptr);
            mjsGeom* geom = body ? mjs_addGeom(body, nullptr) : nullptr;
            if (!body || !geom) {
                mj_deleteSpec(spec);
                setLastError(QStringLiteral("Failed to add primitive body or geom"));
                return {};
            }

            const QByteArray bodyNameUtf8 = bodyName.toUtf8();
            const QByteArray geomNameUtf8 = geomName.toUtf8();
            mjs_setName(body->element, bodyNameUtf8.constData());
            mjs_setName(geom->element, geomNameUtf8.constData());

            copyVec3(body->pos, request.position);
            geom->type = static_cast<mjtGeom>(request.geomType);
            setPrimitiveSize(geom, request.geomType, request.size);
            if (mass > 0.0) geom->mass = mass;
            geom->rgba[0] = request.rgba.x();
            geom->rgba[1] = request.rgba.y();
            geom->rgba[2] = request.rgba.z();
            geom->rgba[3] = request.rgba.w();

            if (freeJoint && !mjs_addFreeJoint(body)) {
                mj_deleteSpec(spec);
                setLastError(QStringLiteral("Failed to add free joint to primitive body"));
                return {};
            }
            addedBodyNames.push_back(bodyName);
        }

        const int rc = mj_recompile(spec, nullptr, m_sim->m_, m_sim->d_);
        if (rc != 0) {
            const char* err = mjs_getError(spec);
            const QString reason = err && err[0]
                ? QString::fromUtf8(err)
                : QStringLiteral("Failed to recompile MuJoCo model after adding primitives");
            mj_deleteSpec(spec);
            setLastError(reason);
            return {};
        }

        mj_deleteSpec(m_editSpec);
        m_editSpec = spec;
        invalidateNameCache();   // 重编译可能新增 body/geom：名字缓存重建
        // mj_recompile 之后 sim.qpos_ / qpos_prev_ 仍然保持旧 nq 大小，
        // 必须立刻 resize 到新 nq 并从 d->qpos 同步：否则 Simulate::Sync()
        // 在 [old_nq, new_nq) 范围会读到越界内存（可能为 0），并把它写回
        // d->qpos，从而把刚加入的 free-joint body 的位置 "清零" 到原点。
        resyncSimulateQposCaches(*m_sim);
        for (size_t i = 0; i < addedBodyNames.size(); ++i) {
            const int addedBodyId = mj_name2id(m_sim->m_, mjOBJ_BODY, addedBodyNames[i].toUtf8().constData());
            bodyIds.append(addedBodyId);
            const int freeJointId = freeJointIndexForBody(m_sim->m_, addedBodyId);
            if (freeJointId >= 0) {
                setFreeJointPosition(m_sim->m_, m_sim->d_,
                                     m_sim->qpos_, m_sim->qpos_prev_,
                                     freeJointId, requests[i].position);
            }
        }
        mj_forward(m_sim->m_, m_sim->d_);
        markUiRefresh(*m_sim);
        modelForReload = m_sim->m_;
        dataForReload = m_sim->d_;
        displayedFilename = QByteArray(m_sim->filename);
    }

    if (modelForReload && dataForReload) {
        m_sim->Load(modelForReload, dataForReload, displayedFilename.constData());
    }
    setLastError(QString());
    requestRenderUpdate();
    return bodyIds;
}

int MujocoQuickItem::addVisualPrimitive(PrimitiveType type,
                                        const QVector3D& position,
                                        const QVector3D& size,
                                        const QVector4D& rgba) {
    const int geomType = primitiveGeomType(type);
    if (geomType == mjGEOM_NONE) {
        setLastError(QStringLiteral("Unsupported primitive type: %1").arg(primitiveTypeName(type)));
        return -1;
    }

    if (!m_sim) {
        setLastError(QStringLiteral("Scene is not loaded"));
        return -1;
    }

    int addedIndex = -1;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        if (!ensureUserSceneLocked(sim)) return;
        if (m_staticVisualGeomCount >= m_userScene->maxgeom) {
            setLastError(QStringLiteral("MuJoCo user scene geom buffer is full"));
            return;
        }

        mjtNum geomSize[3] = {};
        mjtNum geomPos[3] = {};
        const mjtNum identity[9] = {
            1.0, 0.0, 0.0,
            0.0, 1.0, 0.0,
            0.0, 0.0, 1.0
        };
        const float color[4] = {rgba.x(), rgba.y(), rgba.z(), rgba.w()};
        fillPrimitiveSize(geomSize, geomType, size);
        copyVec3(geomPos, position);

        addedIndex = m_staticVisualGeomCount++;
        mjv_initGeom(m_userScene->geoms + addedIndex,
                     geomType, geomSize, geomPos, identity, color);
        rebuildTrajectoryGeomsLocked();
        markUiRefresh(sim);
        setLastError(QString());
    });
    return addedIndex;
}

QVariantList MujocoQuickItem::addVisualPrimitives(const QVariantList& types,
                                                  const QVariantList& positions,
                                                  const QVariantList& sizes,
                                                  const QVariantList& rgba) {
    std::vector<PrimitiveRequest> requests;
    QString error;
    if (!buildPrimitiveRequests(types, positions, sizes, rgba,
                                QVector4D(0.2f, 0.6f, 0.9f, 1.0f),
                                QString(), &requests, &error)) {
        setLastError(error);
        return {};
    }
    if (requests.empty()) {
        setLastError(QString());
        return {};
    }

    if (!m_sim) {
        setLastError(QStringLiteral("Scene is not loaded"));
        return {};
    }

    QVariantList addedIndices;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        if (!ensureUserSceneLocked(sim)) return;
        if (requests.size() > static_cast<size_t>(m_userScene->maxgeom - m_staticVisualGeomCount)) {
            setLastError(QStringLiteral("MuJoCo user scene geom buffer is full"));
            return;
        }

        const mjtNum identity[9] = {
            1.0, 0.0, 0.0,
            0.0, 1.0, 0.0,
            0.0, 0.0, 1.0
        };
        for (const PrimitiveRequest& request : requests) {
            mjtNum geomSize[3] = {};
            mjtNum geomPos[3] = {};
            const float color[4] = {request.rgba.x(), request.rgba.y(), request.rgba.z(), request.rgba.w()};
            fillPrimitiveSize(geomSize, request.geomType, request.size);
            copyVec3(geomPos, request.position);

            const int addedIndex = m_staticVisualGeomCount++;
            mjv_initGeom(m_userScene->geoms + addedIndex,
                         request.geomType, geomSize, geomPos, identity, color);
            addedIndices.append(addedIndex);
        }
        rebuildTrajectoryGeomsLocked();
        markUiRefresh(sim);
        setLastError(QString());
    });
    return addedIndices;
}

int MujocoQuickItem::visualPrimitiveCount() const
{
    int count = 0;
    if (!m_sim) return count;
    std::unique_lock<std::recursive_mutex> lk(m_sim->mtx);
    count = m_staticVisualGeomCount;
    return count;
}

bool MujocoQuickItem::setVisualPrimitivePosition(int index, const QVector3D& position)
{
    bool applied = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        if (!m_userScene || index < 0 || index >= m_staticVisualGeomCount) return;
        copyVec3(m_userScene->geoms[index].pos, position);
        markUiRefresh(sim);
        applied = true;
    });
    return applied;
}

bool MujocoQuickItem::setVisualPrimitiveSize(int index, const QVector3D& size)
{
    bool applied = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        if (!m_userScene || index < 0 || index >= m_staticVisualGeomCount) return;
        fillPrimitiveSize(m_userScene->geoms[index].size,
                          m_userScene->geoms[index].type,
                          size);
        markUiRefresh(sim);
        applied = true;
    });
    return applied;
}

void MujocoQuickItem::clearVisualPrimitives()
{
    withSimulateLocked([&](mujoco::Simulate& sim) {
        if (!m_userScene) return;
        m_staticVisualGeomCount = 0;
        rebuildTrajectoryGeomsLocked();
        markUiRefresh(sim);
        setLastError(QString());
    });
}

// ===========================================================================
// 轨迹（尾迹）实现
// ===========================================================================

MujocoQuickItem::TrajectoryState* MujocoQuickItem::findTrajectory(int trajectoryId) {
    for (TrajectoryState& t : m_trajectories) {
        if (t.id == trajectoryId) return &t;
    }
    return nullptr;
}

const MujocoQuickItem::TrajectoryState* MujocoQuickItem::findTrajectory(int trajectoryId) const {
    for (const TrajectoryState& t : m_trajectories) {
        if (t.id == trajectoryId) return &t;
    }
    return nullptr;
}

// 整条重建一条轨迹的线段顶点缓存（O(本轨迹点数)）。要求持 m_trajLineMtx。
void MujocoQuickItem::rebuildTrajectoryLineBuffersLocked(TrajectoryState& t) {
    std::vector<float>& xyz  = *t.lineXyz;
    std::vector<float>& rgba = *t.lineRgba;
    xyz.clear();
    rgba.clear();
    const size_t n = t.points.size();
    if (n >= 2) {
        xyz.reserve((n - 1) * 6);
        rgba.reserve((n - 1) * 8);
        const float c[4] = {t.rgba.x(), t.rgba.y(), t.rgba.z(), t.rgba.w()};
        for (size_t i = 1; i < n; ++i) {
            if (t.points[i].gapBefore) continue;  // 抬笔：本段不连线
            const QVector3D& a = t.points[i - 1].pos;
            const QVector3D& b = t.points[i].pos;
            xyz.push_back(a.x()); xyz.push_back(a.y()); xyz.push_back(a.z());
            xyz.push_back(b.x()); xyz.push_back(b.y()); xyz.push_back(b.z());
            rgba.push_back(c[0]); rgba.push_back(c[1]); rgba.push_back(c[2]); rgba.push_back(c[3]);
            rgba.push_back(c[0]); rgba.push_back(c[1]); rgba.push_back(c[2]); rgba.push_back(c[3]);
        }
    }
    t.lineDirty = false;
}

// 刷新渲染快照：只拷贝 shared_ptr，不碰顶点数据。要求持 m_trajLineMtx。
void MujocoQuickItem::publishTrajectoryLinesLocked() {
    m_trajLineBatches.clear();
    for (const TrajectoryState& t : m_trajectories) {
        if (!t.useLine || !t.visible || !t.lineXyz || !t.lineRgba) continue;
        if (t.lineXyz->empty()) continue;   // 还没有线段，不用进快照
        m_trajLineBatches.push_back(TrajLineBatch{t.id, t.width, t.lineXyz, t.lineRgba});
    }
}

// 追加一个点：能就地追加 1 段就返回 true（O(1)）；否则返回 false 让调用方整条重建。
// 要求持 m_sim->mtx + m_trajLineMtx。
bool MujocoQuickItem::appendTrajectoryPointLocked(TrajectoryState& t, const QVector3D& p) {
    const bool gap = t.pendingGap;
    t.points.push_back({p, gap});
    t.pendingGap = false;
    bool dropped = false;
    while (static_cast<int>(t.points.size()) > t.maxPoints) {
        t.points.pop_front();
        dropped = true;
    }

    if (!t.useLine) {
        t.lineDirty = true;   // 胶囊：由 rebuildTrajectoryGeomsLocked 写 user_scn
        return false;
    }
    // 环形队列丢掉了最老的段 → 整份顶点偏移都要变，只能整条重建。
    if (dropped || t.lineDirty) {
        t.lineDirty = true;
        return false;
    }
    if (!gap && t.points.size() >= 2) {
        std::vector<float>& xyz  = *t.lineXyz;
        std::vector<float>& rgba = *t.lineRgba;
        const QVector3D& a = t.points[t.points.size() - 2].pos;
        const float c[4] = {t.rgba.x(), t.rgba.y(), t.rgba.z(), t.rgba.w()};
        xyz.push_back(a.x()); xyz.push_back(a.y()); xyz.push_back(a.z());
        xyz.push_back(p.x()); xyz.push_back(p.y()); xyz.push_back(p.z());
        rgba.push_back(c[0]); rgba.push_back(c[1]); rgba.push_back(c[2]); rgba.push_back(c[3]);
        rgba.push_back(c[0]); rgba.push_back(c[1]); rgba.push_back(c[2]); rgba.push_back(c[3]);
    }
    return true;
}

void MujocoQuickItem::rebuildTrajectoryGeomsLocked() {
    if (!m_userScene || !m_userScene->geoms) return;
    int g = m_staticVisualGeomCount;
    const int maxg = m_userScene->maxgeom;

    // useLine=true 的线段不进 user_scn：MuJoCo 的 GL 渲染器逐 geom 提交（每段一次
    // 固定管线绘制），开反射时还要再画一遍，成本随线段数线性增长。顶点按轨迹各自
    // 持有（追加点时就地更新），这里只重建 lineDirty 的，再刷新渲染快照。
    {
        std::lock_guard<std::mutex> lineLk(m_trajLineMtx);
        for (TrajectoryState& t : m_trajectories) {
            if (t.useLine) {
                if (t.visible && t.lineDirty)
                    rebuildTrajectoryLineBuffersLocked(t);
                continue;
            }

            // 胶囊：仍走 user_scn（要光照/阴影，段数一般不多）。
            if (!t.visible || t.points.size() < 2) continue;
            const float color[4] = {t.rgba.x(), t.rgba.y(), t.rgba.z(), t.rgba.w()};
            for (size_t i = 1; i < t.points.size(); ++i) {
                if (g >= maxg) break;
                if (t.points[i].gapBefore) continue;  // 抬笔：本段不连线
                mjvGeom* geom = &m_userScene->geoms[g];
                mjv_initGeom(geom, mjGEOM_CAPSULE, nullptr, nullptr, nullptr, color);
                mjtNum from[3] = { t.points[i-1].pos.x(), t.points[i-1].pos.y(), t.points[i-1].pos.z() };
                mjtNum to[3]   = { t.points[i].pos.x(),   t.points[i].pos.y(),   t.points[i].pos.z()   };
                mjv_connector(geom, mjGEOM_CAPSULE, t.width, from, to);
                ++g;
            }
            if (g >= maxg) break;
        }
        publishTrajectoryLinesLocked();
    }

    // gizmo 段紧跟轨迹段之后：主 gizmo 写 user_scn / 收集叠加层，返回新 ngeom；
    // 附加轴 gizmo 再接在其后。
    const int afterMain = m_gizmo.rebuildGeoms(m_userScene, g);
    m_userScene->ngeom = m_axisGizmo.rebuildGeoms(m_userScene, afterMain);
}

void MujocoQuickItem::refreshSceneViewportCache() {
    // 渲染线程专用：uistate 只在该线程被写（UiModify / OnWindowResize 都经 adapter
    // 事件队列在 PollEvents 里执行，SetWindowGeometry 只存原子量）。
    int fullW = 0, sx = 0, sy = 0, sw = 0, sh = 0;
    if (m_sim) {
        const mjuiState& st = m_sim->uistate;
        if (st.nrect > 0 && st.rect[0].width > 0 && st.rect[0].height > 0) {
            fullW = st.rect[0].width;
            sx = 0; sy = 0; sw = fullW; sh = st.rect[0].height;
            if (st.nrect > 3 && st.rect[3].width > 0 && st.rect[3].height > 0) {
                sx = st.rect[3].left;
                sy = st.rect[3].bottom;
                sw = st.rect[3].width;
                sh = st.rect[3].height;
            }
        }
    }
    m_fullVpW .store(fullW, std::memory_order_relaxed);
    m_sceneVpX.store(sx,    std::memory_order_relaxed);
    m_sceneVpY.store(sy,    std::memory_order_relaxed);
    m_sceneVpW.store(sw,    std::memory_order_relaxed);
    m_sceneVpH.store(sh,    std::memory_order_relaxed);
}

void MujocoQuickItem::gizmoSceneViewportLocked(float& x, float& y,
                                               float& w, float& h) const {
    x = 0.0f; y = 0.0f; w = float(width()); h = float(height());
    // 场景视口由渲染线程缓存在原子量里（refreshSceneViewportCache），这里只读，
    // 避免 GUI 线程直接读 m_sim->uistate。尚未缓存（全 0）→ 保持整幅回退。
    const int fullW = m_fullVpW .load(std::memory_order_relaxed);
    const int sw    = m_sceneVpW.load(std::memory_order_relaxed);
    const int sh    = m_sceneVpH.load(std::memory_order_relaxed);
    if (fullW <= 0 || sw <= 0 || sh <= 0) return;
    // 设备像素 → item 逻辑像素（= 逻辑宽度 / 帧缓冲宽度）。
    const float s = float(width()) / float(fullW);
    x = float(m_sceneVpX.load(std::memory_order_relaxed)) * s;
    y = float(m_sceneVpY.load(std::memory_order_relaxed)) * s;   // GL 约定：原点在左下
    w = float(sw) * s;
    h = float(sh) * s;
}

bool MujocoQuickItem::buildGizmoCameraLocked(QMatrix4x4& viewProj, QVector3D& camPos) const {
    if (!m_sim) return false;
    const float w = float(width());
    const float h = float(height());
    if (w <= 1.0f || h <= 1.0f) return false;
    const mjvScene& scn = m_sim->scn;
    mjvGLCamera cam = mjv_averageCamera(&scn.camera[0], &scn.camera[1]);
    const QVector3D pos(cam.pos[0], cam.pos[1], cam.pos[2]);
    const QVector3D fwd(cam.forward[0], cam.forward[1], cam.forward[2]);
    const QVector3D up(cam.up[0], cam.up[1], cam.up[2]);
    if (fwd.lengthSquared() < 1e-12f) return false;

    QMatrix4x4 view;
    view.lookAt(pos, pos + fwd, up);
    // 场景变换（MuJoCo UI 的 Translate / Rotate / Scale，即 scn.translate/rotate/scale）：
    // render_gl3.c 的 setView() 会把它接在 view 之后，PointCloudRenderer 里也是这么复刻的。
    // **不接上的话，用户一旋转/缩放场景，这套投影就和实际渲染错位** —— 表现就是 gizmo
    // 被渲染在变换后的位置、大小随场景旋转乱变，而命中测试/读数还按未变换的算。
    // enabletransform 默认关闭，此时三个变换都是单位量，接上是恒等。
    if (scn.enabletransform) {
        view.translate(scn.translate[0], scn.translate[1], scn.translate[2]);
        view.rotate(QQuaternion(scn.rotate[0], scn.rotate[1], scn.rotate[2], scn.rotate[3]));
        view.scale(scn.scale);
    }

    // 3D 场景在 FBO 里的实际视口（MuJoCo UI 左右侧栏存在时会 inset）：投影按它的
    // 宽高比构造，再叠加"场景视口 → 整幅"的裁剪空间变换，使屏幕投影（命中/读数/
    // 恒定尺寸）与 mjr_render / 点云叠加层逐像素一致。
    float sx = 0.0f, sy = 0.0f, sw = w, sh = h;
    gizmoSceneViewportLocked(sx, sy, sw, sh);

    const float top = cam.frustum_top;
    const float bottom = cam.frustum_bottom;
    const float halfW = PointCloudRenderer::projectionHalfWidth(
        cam.frustum_width, bottom, top, sw, sh);
    const float left = cam.frustum_center - halfW;
    const float right = cam.frustum_center + halfW;

    QMatrix4x4 proj;
    if (cam.orthographic)
        proj.ortho(left, right, bottom, top, cam.frustum_near, cam.frustum_far);
    else
        proj.frustum(left, right, bottom, top, cam.frustum_near, cam.frustum_far);

    viewProj = PointCloudRenderer::viewportInsetMatrix(sx, sy, sw, sh, w, h) * proj * view;
    camPos = pos;
    return true;
}

// ===========================================================================
// 对象名字缓存（每帧采样用，见头文件 ModelNameCache 的说明）
// ===========================================================================
namespace {
const QString& emptyNameRef() { static const QString s; return s; }
} // namespace

void MujocoQuickItem::invalidateNameCache() {
    // 在持 m_sim->mtx 时调用（加载 / mj_recompile / 关闭场景），下一帧整体重建。
    m_nameCacheDirty = true;
}

void MujocoQuickItem::ensureNameCacheLocked(const mjModel* m) const {
    ModelNameCache& c = m_nameCache;
    if (!m_nameCacheDirty && c.model == m) return;

    m_nameCacheDirty = false;
    c.model = m;
    c.gen  += 1;              // 让依赖名字缓存的派生缓存（轨迹 site id）失效
    c.geom.clear();
    c.body.clear();
    c.panelNames.clear();
    c.panelTypes.clear();
    c.panelQposAdr.clear();
    c.siteName.clear();
    c.siteId = -1;
    if (!m) return;

    // 几何体/body 名字懒解析：只按 id 占位，不立刻为每个对象造 QString。
    c.geom.resize(static_cast<size_t>(m->ngeom));
    c.body.resize(static_cast<size_t>(m->nbody));

    // 关节面板只显示单自由度关节；名字 / 类型 / qpos 地址一次算好，
    // 之后每帧只更新数值（不再重复 mj_id2name + QString::fromUtf8）。
    for (int i = 0; i < m->njnt; ++i) {
        const int type = m->jnt_type[i];
        if (type != mjJNT_HINGE && type != mjJNT_SLIDE) continue;
        const char* raw = mj_id2name(m, mjOBJ_JOINT, i);
        c.panelNames.append(raw && raw[0] ? QString::fromUtf8(raw)
                                          : QStringLiteral("joint_%1").arg(i));
        c.panelTypes.append(type);
        c.panelQposAdr.append(m->jnt_qposadr[i]);
    }
}

const QString& MujocoQuickItem::cachedGeomNameLocked(const mjModel* m, int geomId) const {
    if (!m || geomId < 0 || geomId >= m->ngeom
        || geomId >= static_cast<int>(m_nameCache.geom.size()))
        return emptyNameRef();
    QString& s = m_nameCache.geom[static_cast<size_t>(geomId)];
    if (s.isNull()) {   // 未解析（有效 id 一定会被填成真名或 "#id"，不会是空串）
        const char* n = mj_id2name(m, mjOBJ_GEOM, geomId);
        s = (n && n[0] != '\0') ? QString::fromUtf8(n)
                                : QStringLiteral("#%1").arg(geomId);
    }
    return s;
}

const QString& MujocoQuickItem::cachedBodyNameLocked(const mjModel* m, int bodyId) const {
    if (!m || bodyId < 0 || bodyId >= m->nbody
        || bodyId >= static_cast<int>(m_nameCache.body.size()))
        return emptyNameRef();
    QString& s = m_nameCache.body[static_cast<size_t>(bodyId)];
    if (s.isNull()) {
        const char* n = mj_id2name(m, mjOBJ_BODY, bodyId);
        s = (n && n[0] != '\0') ? QString::fromUtf8(n)
                                : QStringLiteral("#%1").arg(bodyId);
    }
    return s;
}

int MujocoQuickItem::resolveSiteIdLocked(const mjModel* m, const QString& siteName) const {
    if (!m) return -1;
    ModelNameCache& c = m_nameCache;
    if (c.siteName != siteName) {
        c.siteName = siteName;
        c.siteId = siteName.isEmpty()
            ? -1
            : mj_name2id(m, mjOBJ_SITE, siteName.toUtf8().constData());
    }
    return (c.siteId >= 0 && c.siteId < m->nsite) ? c.siteId : -1;
}

bool MujocoQuickItem::sampleTrackedSiteLocked(QVector3D& worldPos) const {
    if (!m_sim || !m_sim->m_ || !m_sim->d_) return false;
    // 跟踪 site（默认 "tcp"）的当前世界位置。直接读 mjData，不依赖 gizmo 可见性，
    // 所以仿真运行中（gizmo 自动隐藏）外部照样能拿到实时 TCP 位置。
    // site id 按名字缓存，模型变化时由 ensureNameCacheLocked 复位。
    ensureNameCacheLocked(m_sim->m_);
    const int sid = resolveSiteIdLocked(m_sim->m_, m_gizmo.trackedSite());
    if (sid < 0) return false;
    const mjtNum* xp = m_sim->d_->site_xpos + 3 * sid;
    worldPos = QVector3D(float(xp[0]), float(xp[1]), float(xp[2]));
    return true;
}

// ===========================================================================
// 实时关节值采样
// ===========================================================================
bool MujocoQuickItem::sampleJointValuesLocked(QStringList& names,
                                                QVector<int>& types,
                                                QVector<double>& values) const {
    names.clear();
    types.clear();
    values.clear();
    if (!m_sim || !m_sim->m_ || !m_sim->d_) return false;
    ensureNameCacheLocked(m_sim->m_);
    const ModelNameCache& c = m_nameCache;
    // 名字 / 类型是模型级常量：COW 共享缓存里的 QStringList，不再每帧 fromUtf8。
    names = c.panelNames;
    types = c.panelTypes;
    const int n = c.panelQposAdr.size();
    values.resize(n);
    const mjtNum* qpos = m_sim->d_->qpos;
    for (int i = 0; i < n; ++i)
        values[i] = qpos[c.panelQposAdr[i]];
    return true;
}

void MujocoQuickItem::setJointValuesDegrees(bool deg) {
    if (m_jointValuesDegrees == deg) return;
    m_jointValuesDegrees = deg;
    // 值的单位变了 —— 通知绑定方（jointValues / jointValueByName 的返回值都跟着变）。
    emit jointValuesChanged();
    emit jointValuesDegreesChanged();
}

// 把内部缓存的原始值换算成对外暴露的值：hinge 按单位开关换算（度/弧度），
// slide 恒为米。
static double exposedJointValue(int type, double raw, bool degrees) {
    if (type == mjJNT_SLIDE || !degrees) return raw;
    return qRadiansToDegrees(raw);
}

QStringList MujocoQuickItem::jointNames() const {
    // GUI 线程缓存（渲染线程每帧采样 → queued 到 GUI 线程），直接读，无需加锁。
    return m_jointNames;
}

QVariantList MujocoQuickItem::jointValues() const {
    QVariantList out;
    out.reserve(m_jointValues.size());
    for (int i = 0; i < m_jointValues.size(); ++i) {
        const int type = (i < m_jointTypes.size()) ? m_jointTypes.at(i) : mjJNT_HINGE;
        out.append(exposedJointValue(type, m_jointValues.at(i), m_jointValuesDegrees));
    }
    return out;
}

double MujocoQuickItem::jointValueByName(const QString& name) const {
    for (int i = 0; i < m_jointNames.size(); ++i) {
        if (m_jointNames.at(i) != name) continue;
        if (i >= m_jointValues.size()) break;
        const int type = (i < m_jointTypes.size()) ? m_jointTypes.at(i) : mjJNT_HINGE;
        return exposedJointValue(type, m_jointValues.at(i), m_jointValuesDegrees);
    }
    return qQNaN();
}

// --------------------------------------------------------------- 公共 API ----
void MujocoQuickItem::setGizmoVisible(bool visible) {
    bool changed = false;
    if (m_sim) {
        std::unique_lock<std::recursive_mutex> lk(m_sim->mtx);
        // 附加轴 gizmo 的显示跟随主 gizmo。
        m_axisGizmo.setVisible(visible);
        if (m_gizmo.setVisible(visible)) {
            changed = true;
            if (visible && m_sim->m_ && m_sim->d_) {
                m_gizmo.updatePoseFromSite(m_sim->m_, m_sim->d_);
                m_axisGizmo.updateFromData(m_sim->m_, m_sim->d_);
                // 恒定屏幕尺寸：先把生效尺寸算对再重建 geom，否则第一帧是旧大小。
                QMatrix4x4 vp; QVector3D camPos;
                if (buildGizmoCameraLocked(vp, camPos)) {
                    m_gizmo.updateEffectiveSize(vp, camPos, float(width()), float(height()));
                    m_axisGizmo.updateEffectiveSizes(vp, camPos, float(width()), float(height()));
                }
            }
            rebuildTrajectoryGeomsLocked();
        }
    } else if (m_gizmo.setVisible(visible)) {
        m_axisGizmo.setVisible(visible);
        changed = true;
    }
    if (changed) {
        requestRenderUpdate();
        emit gizmoVisibleChanged();
    }
}

void MujocoQuickItem::setAdditionalAxes(const QStringList& jointNames) {
    std::vector<QString> names;
    names.reserve(jointNames.size());
    for (const QString& n : jointNames) names.push_back(n);
    if (m_sim) {
        std::unique_lock<std::recursive_mutex> lk(m_sim->mtx);
        m_axisGizmo.setJointNames(names);
        m_axisGizmo.setVisible(m_gizmo.visible());
        m_axisGizmo.setAlwaysOnTop(m_gizmo.alwaysOnTop());
        if (m_sim->m_ && m_sim->d_) {
            m_axisGizmo.updateFromData(m_sim->m_, m_sim->d_);
            QMatrix4x4 vp; QVector3D camPos;
            if (buildGizmoCameraLocked(vp, camPos))
                m_axisGizmo.updateEffectiveSizes(vp, camPos, float(width()), float(height()));
        }
        rebuildTrajectoryGeomsLocked();
    } else {
        m_axisGizmo.setJointNames(names);
    }
    requestRenderUpdate();
}

void MujocoQuickItem::setGizmoToolAligned(bool aligned) {
    bool changed = false;
    if (m_sim) {
        std::unique_lock<std::recursive_mutex> lk(m_sim->mtx);
        if (m_gizmo.setToolAligned(aligned)) {
            changed = true;
            rebuildTrajectoryGeomsLocked();
        }
    } else {
        changed = m_gizmo.setToolAligned(aligned);
    }
    if (changed) { requestRenderUpdate(); emit gizmoToolAlignedChanged(); }
}

void MujocoQuickItem::setGizmoTrackedSite(const QString& siteName) {
    if (m_sim) {
        std::unique_lock<std::recursive_mutex> lk(m_sim->mtx);
        if (!m_gizmo.setTrackedSite(siteName)) return;
        if (m_gizmo.visible() && m_sim->m_ && m_sim->d_)
            m_gizmo.updatePoseFromSite(m_sim->m_, m_sim->d_);
        rebuildTrajectoryGeomsLocked();
    } else {
        m_gizmo.setTrackedSite(siteName);
    }
    requestRenderUpdate();
}

void MujocoQuickItem::setGizmoSize(double worldSize) {
    if (m_sim) {
        std::unique_lock<std::recursive_mutex> lk(m_sim->mtx);
        m_gizmo.setWorldSize(float(worldSize));
        rebuildTrajectoryGeomsLocked();
    } else {
        m_gizmo.setWorldSize(float(worldSize));
    }
    requestRenderUpdate();
}

void MujocoQuickItem::setGizmoConstantScreenSize(bool on) {
    if (!m_gizmo.setConstantScreenSize(on)) return;
    if (m_sim) {
        std::unique_lock<std::recursive_mutex> lk(m_sim->mtx);
        QMatrix4x4 vp; QVector3D camPos;
        const bool sizeChanged = buildGizmoCameraLocked(vp, camPos)
            && m_gizmo.updateEffectiveSize(vp, camPos, float(width()), float(height()));
        if (sizeChanged) rebuildTrajectoryGeomsLocked();
    }
    requestRenderUpdate();
    emit gizmoConstantScreenSizeChanged();
}

void MujocoQuickItem::setGizmoScreenSizePx(double px) {
    if (!m_gizmo.setScreenSizePx(px)) return;
    if (m_sim) {
        std::unique_lock<std::recursive_mutex> lk(m_sim->mtx);
        QMatrix4x4 vp; QVector3D camPos;
        const bool sizeChanged = buildGizmoCameraLocked(vp, camPos)
            && m_gizmo.updateEffectiveSize(vp, camPos, float(width()), float(height()));
        if (sizeChanged) rebuildTrajectoryGeomsLocked();
    }
    requestRenderUpdate();
    emit gizmoScreenSizePxChanged();
}

void MujocoQuickItem::setGizmoAlwaysOnTop(bool on) {
    if (!m_gizmo.setAlwaysOnTop(on)) return;
    m_axisGizmo.setAlwaysOnTop(on);   // 附加轴 gizmo 跟随
    // 切换后重建：on→线段挪到 overlay 且撤出 user_scn，off→反之。
    if (m_sim) {
        std::unique_lock<std::recursive_mutex> lk(m_sim->mtx);
        rebuildTrajectoryGeomsLocked();
    }
    requestRenderUpdate();
    emit gizmoAlwaysOnTopChanged();
}

void MujocoQuickItem::setGizmoSnapEnabled(bool on) {
    if (!m_gizmo.setSnapEnabled(on)) return;
    if (m_sim) {
        std::unique_lock<std::recursive_mutex> lk(m_sim->mtx);
        rebuildTrajectoryGeomsLocked();
    }
    requestRenderUpdate();
    emit gizmoSnapEnabledChanged();
}

void MujocoQuickItem::setGizmoSnapAlwaysOn(bool on) {
    if (!m_gizmo.setSnapAlwaysOn(on)) return;
    if (m_sim) {
        std::unique_lock<std::recursive_mutex> lk(m_sim->mtx);
        rebuildTrajectoryGeomsLocked();
    }
    requestRenderUpdate();
    emit gizmoSnapAlwaysOnChanged();
}

void MujocoQuickItem::setGizmoSnapThreshold(double meters) {
    if (!m_gizmo.setSnapThreshold(meters)) return;
    emit gizmoSnapThresholdChanged();
}

QString MujocoQuickItem::snapSelfTest() const {
    return SurfaceSnapper::selfTest();
}

void MujocoQuickItem::reportGizmoEditSolvable(bool solvable) {
    if (!m_sim) return;
    bool needRebuild = false;
    {
        std::unique_lock<std::recursive_mutex> lk(m_sim->mtx);
        needRebuild = m_gizmo.reportSolvable(solvable);
        if (needRebuild) rebuildTrajectoryGeomsLocked();
    }
    if (needRebuild) requestRenderUpdate();
}

bool MujocoQuickItem::setTcpPosition(const QVector3D& position) {
    if (!m_sim) return false;
    QQuaternion ori;
    bool haveOri = false;
    {
        std::unique_lock<std::recursive_mutex> lk(m_sim->mtx);
        // 姿态沿用 tracked site 的当前世界姿态：直接采 site_xmat，不依赖 gizmo
        // 可见性/位姿缓存，避免仿真运行中拿到陈旧值。本接口只设位置，姿态不变。
        if (m_sim->m_ && m_sim->d_) {
            const QByteArray nm = m_gizmo.trackedSite().toUtf8();
            const int sid = mj_name2id(m_sim->m_, mjOBJ_SITE, nm.constData());
            if (sid >= 0 && sid < m_sim->m_->nsite) {
                const mjtNum* xm = m_sim->d_->site_xmat + 9 * sid;
                float rot[9];
                for (int i = 0; i < 9; ++i) rot[i] = float(xm[i]);   // site_xmat 行主序
                ori = QQuaternion::fromRotationMatrix(QMatrix3x3(rot));
                haveOri = true;
            }
        }
        if (!haveOri && m_gizmo.poseValid()) {
            ori = m_gizmo.ori();
            haveOri = true;
        }
    }
    if (!haveOri) return false;
    // 与拖动 gizmo 完全同一条路：把目标世界位姿送出去，由上层 IK 反解并写关节。
    emit gizmoPoseEdited(position, ori);
    requestRenderUpdate();
    return true;
}

// -------------------------------------------------------------- 交互处理 ----
bool MujocoQuickItem::gizmoHandleMousePress(const QPointF& pos) {
    if (!m_sim) return false;
    m_lastGizmoMousePos = pos;
    bool consumed = false;
    {
        std::unique_lock<std::recursive_mutex> lk(m_sim->mtx);
        if (!m_gizmo.visible()) return false;
        QMatrix4x4 vp; QVector3D camPos;
        if (!buildGizmoCameraLocked(vp, camPos)) return false;
        // 先试主 gizmo（TCP），未命中再试附加轴 gizmo。
        if (m_gizmo.poseValid() && m_gizmo.press(pos, vp, float(width()), float(height()))) {
            rebuildTrajectoryGeomsLocked();
            consumed = true;
        } else if (m_axisGizmo.press(pos, vp, float(width()), float(height()))) {
            rebuildTrajectoryGeomsLocked();
            consumed = true;
        }
    }
    if (consumed) {
        requestRenderUpdate();
        emit gizmoDraggingChanged();
    }
    return consumed;
}

bool MujocoQuickItem::gizmoHandleMouseMove(const QPointF& pos) {
    if (!m_sim) return false;
    m_lastGizmoMousePos = pos;
    QVector3D emitPos; QQuaternion emitOri; bool doEmit = false;
    QString axisJoint; double axisValue = 0.0; bool axisEmit = false;
    {
        std::unique_lock<std::recursive_mutex> lk(m_sim->mtx);
        QMatrix4x4 vp; QVector3D camPos;
        if (m_gizmo.dragging()) {
            if (!buildGizmoCameraLocked(vp, camPos)) { m_gizmo.setLastMouse(pos); return true; }
            // Ctrl 按住（或“吸附常开”）时把位置吸附到最近表面；姿态不变。
            const bool snapActive = m_gizmo.snapEnabled() &&
                                    (m_gizmo.snapAlwaysOn() || m_gizmoSnapCtrlDown);
            bool poseEdited = false;
            m_gizmo.move(pos, vp, camPos, float(width()), float(height()),
                         m_sim->m_, m_sim->d_, snapActive,
                         emitPos, emitOri, poseEdited);
            rebuildTrajectoryGeomsLocked();
            doEmit = poseEdited;
        } else if (m_axisGizmo.dragging()) {
            if (!buildGizmoCameraLocked(vp, camPos)) { m_axisGizmo.setLastMouse(pos); return true; }
            bool edited = false;
            m_axisGizmo.move(pos, vp, camPos, float(width()), float(height()),
                             axisJoint, axisValue, edited);
            if (edited && m_sim->m_ && m_sim->d_) {
                // 附加轴：直接写该关节 qpos（不做逆解），mj_forward 让 gizmo/几何跟上。
                const int id = mj_name2id(m_sim->m_, mjOBJ_JOINT, axisJoint.toUtf8().constData());
                if (id >= 0 && id < m_sim->m_->njnt) {
                    setHingeJointValue(m_sim->m_, m_sim->d_, m_sim->qpos_, m_sim->qpos_prev_,
                                       id, axisValue);
                    mj_forward(m_sim->m_, m_sim->d_);
                    markUiRefresh(*m_sim);
                    m_axisGizmo.updateFromData(m_sim->m_, m_sim->d_);
                }
            }
            rebuildTrajectoryGeomsLocked();
            axisEmit = edited;
        } else {
            return false;
        }
    }
    if (doEmit) {
        // 上层在此槽内同步做 IK 并回调 reportGizmoEditSolvable()。
        emit gizmoPoseEdited(emitPos, emitOri);
        requestRenderUpdate();
    }
    if (axisEmit) {
        emit additionalAxisEdited(axisJoint, axisValue);
        requestRenderUpdate();
    }
    return true;
}

bool MujocoQuickItem::gizmoHandleMouseRelease() {
    if (!m_sim) return false;
    bool wasDragging = false;
    {
        std::unique_lock<std::recursive_mutex> lk(m_sim->mtx);
        const bool a = m_gizmo.release();
        const bool b = m_axisGizmo.release();
        if (!a && !b) return false;
        wasDragging = true;
        rebuildTrajectoryGeomsLocked();
    }
    requestRenderUpdate();
    emit gizmoDraggingChanged();
    return wasDragging;
}

void MujocoQuickItem::gizmoUpdateHover(const QPointF& pos) {
    if (!m_sim) return;
    bool changed = false;
    {
        std::unique_lock<std::recursive_mutex> lk(m_sim->mtx);
        QMatrix4x4 vp; QVector3D camPos;
        if (!buildGizmoCameraLocked(vp, camPos)) return;  // 无相机：保持当前高亮不变
        const bool a = m_gizmo.updateHover(pos, vp, float(width()), float(height()));
        const bool b = m_axisGizmo.updateHover(pos, vp, float(width()), float(height()));
        changed = a || b;
        if (changed) rebuildTrajectoryGeomsLocked();
    }
    if (changed) requestRenderUpdate();
}


// ===========================================================================
// 点云实现（GPU GL_POINTS 叠加层）
// ===========================================================================
// CPU 侧只维护扁平 float 缓冲与样式/颜色等参数（受 m_pointCloudMtx 保护）；
// 真正的 GPU 上传与绘制在渲染线程的 onRenderOverlay() 中完成。

MujocoQuickItem::PointCloudState* MujocoQuickItem::findPointCloud(int cloudId) {
    for (PointCloudState& pc : m_pointClouds) {
        if (pc.id == cloudId) return &pc;
    }
    return nullptr;
}

const MujocoQuickItem::PointCloudState* MujocoQuickItem::findPointCloud(int cloudId) const {
    for (const PointCloudState& pc : m_pointClouds) {
        if (pc.id == cloudId) return &pc;
    }
    return nullptr;
}

int MujocoQuickItem::addPointCloud(const QVariant& points,
                                   float pointSize,
                                   PointCloudStyle style,
                                   const QVector4D& rgba) {
    std::vector<QVector3D> parsed;
    if (!variantToPointList(points, &parsed)) {
        setLastError(QStringLiteral("Invalid point cloud data"));
        return -1;
    }
    if (pointSize <= 0.0f)
        pointSize = (style == PointStylePixel) ? 3.0f : 0.01f;

    int newId = -1;
    {
        std::lock_guard<std::mutex> lk(m_pointCloudMtx);
        PointCloudState pc;
        pc.id        = m_nextPointCloudId++;
        pc.style     = static_cast<int>(style);
        pc.pointSize = pointSize;
        pc.rgba      = rgba;
        pc.positions.reserve(parsed.size() * 3);
        for (const QVector3D& p : parsed) {
            pc.positions.push_back(p.x());
            pc.positions.push_back(p.y());
            pc.positions.push_back(p.z());
        }
        newId = pc.id;
        m_pointClouds.push_back(std::move(pc));
    }
    setLastError(QString());
    requestRenderUpdate();
    return newId;
}

void MujocoQuickItem::setPointCloudData(int cloudId,
                                        const QVector<float>& positions,
                                        const QVector<float>& colors) {
    if (positions.size() % 3 != 0) {
        setLastError(QStringLiteral("Point cloud positions size must be a multiple of 3"));
        return;
    }
    const int count = positions.size() / 3;
    if (!colors.isEmpty() && colors.size() != count * 4) {
        setLastError(QStringLiteral("Point cloud colors size (%1) must be point count*4 (%2)")
                     .arg(colors.size()).arg(count * 4));
        return;
    }
    std::lock_guard<std::mutex> lk(m_pointCloudMtx);
    PointCloudState* pc = findPointCloud(cloudId);
    if (!pc) return;
    pc->positions.assign(positions.begin(), positions.end());
    pc->colors.assign(colors.begin(), colors.end());
    pc->dirtyPositions = true;
    pc->dirtyColors = true;
    setLastError(QString());
    requestRenderUpdate();
}

bool MujocoQuickItem::removePointCloud(int cloudId) {
    bool removed = false;
    {
        std::lock_guard<std::mutex> lk(m_pointCloudMtx);
        for (auto it = m_pointClouds.begin(); it != m_pointClouds.end(); ++it) {
            if (it->id == cloudId) {
                m_pointClouds.erase(it);
                removed = true;
                break;
            }
        }
    }
    if (removed) requestRenderUpdate();
    return removed;
}

void MujocoQuickItem::clearPointClouds() {
    {
        std::lock_guard<std::mutex> lk(m_pointCloudMtx);
        if (m_pointClouds.empty()) return;
        m_pointClouds.clear();
    }
    requestRenderUpdate();
}

bool MujocoQuickItem::updatePointCloudPoints(int cloudId, const QVariant& points) {
    std::vector<QVector3D> parsed;
    if (!variantToPointList(points, &parsed)) {
        setLastError(QStringLiteral("Invalid point cloud data"));
        return false;
    }
    std::lock_guard<std::mutex> lk(m_pointCloudMtx);
    PointCloudState* pc = findPointCloud(cloudId);
    if (!pc) return false;
    pc->positions.resize(parsed.size() * 3);
    for (size_t i = 0; i < parsed.size(); ++i) {
        pc->positions[3 * i + 0] = parsed[i].x();
        pc->positions[3 * i + 1] = parsed[i].y();
        pc->positions[3 * i + 2] = parsed[i].z();
    }
    // 点数变化时旧的逐点颜色不再匹配，回退到统一颜色。
    if (pc->colors.size() != parsed.size() * 4) {
        pc->colors.clear();
        pc->dirtyColors = true;
    }
    pc->dirtyPositions = true;
    setLastError(QString());
    requestRenderUpdate();
    return true;
}

bool MujocoQuickItem::setPointCloudColors(int cloudId, const QVariant& colors) {
    std::vector<QVector4D> parsed;
    if (!variantToColorList(colors, &parsed)) {
        setLastError(QStringLiteral("Invalid point cloud colors"));
        return false;
    }
    std::lock_guard<std::mutex> lk(m_pointCloudMtx);
    PointCloudState* pc = findPointCloud(cloudId);
    if (!pc) return false;
    const size_t pointCount = pc->positions.size() / 3;
    if (!parsed.empty() && parsed.size() != pointCount) {
        setLastError(QStringLiteral("Point cloud color count (%1) does not match point count (%2)")
                     .arg(parsed.size()).arg(pointCount));
        return false;
    }
    pc->colors.resize(parsed.size() * 4);
    for (size_t i = 0; i < parsed.size(); ++i) {
        pc->colors[4 * i + 0] = parsed[i].x();
        pc->colors[4 * i + 1] = parsed[i].y();
        pc->colors[4 * i + 2] = parsed[i].z();
        pc->colors[4 * i + 3] = parsed[i].w();
    }
    pc->dirtyColors = true;
    setLastError(QString());
    requestRenderUpdate();
    return true;
}

bool MujocoQuickItem::setPointCloudVisible(int cloudId, bool visible) {
    std::lock_guard<std::mutex> lk(m_pointCloudMtx);
    PointCloudState* pc = findPointCloud(cloudId);
    if (!pc) return false;
    pc->visible = visible;
    requestRenderUpdate();
    return true;
}

bool MujocoQuickItem::setPointCloudColor(int cloudId, const QVector4D& rgba) {
    std::lock_guard<std::mutex> lk(m_pointCloudMtx);
    PointCloudState* pc = findPointCloud(cloudId);
    if (!pc) return false;
    pc->rgba = rgba;
    requestRenderUpdate();
    return true;
}

bool MujocoQuickItem::setPointCloudPointSize(int cloudId, float pointSize) {
    if (pointSize <= 0.0f) pointSize = 1.0f;
    std::lock_guard<std::mutex> lk(m_pointCloudMtx);
    PointCloudState* pc = findPointCloud(cloudId);
    if (!pc) return false;
    pc->pointSize = pointSize;
    requestRenderUpdate();
    return true;
}

bool MujocoQuickItem::setPointCloudStyle(int cloudId, PointCloudStyle style) {
    std::lock_guard<std::mutex> lk(m_pointCloudMtx);
    PointCloudState* pc = findPointCloud(cloudId);
    if (!pc) return false;
    pc->style = static_cast<int>(style);
    requestRenderUpdate();
    return true;
}

bool MujocoQuickItem::setPointCloudGroundReflection(int cloudId, bool enable,
                                                    float planeZ, float intensity) {
    std::lock_guard<std::mutex> lk(m_pointCloudMtx);
    PointCloudState* pc = findPointCloud(cloudId);
    if (!pc) return false;
    pc->groundReflection    = enable;
    pc->reflectionPlaneZ    = planeZ;
    pc->reflectionIntensity = std::clamp(intensity, 0.0f, 1.0f);
    requestRenderUpdate();
    return true;
}

int MujocoQuickItem::pointCloudCount() const {
    std::lock_guard<std::mutex> lk(m_pointCloudMtx);
    return static_cast<int>(m_pointClouds.size());
}

int MujocoQuickItem::pointCloudPointCount(int cloudId) const {
    std::lock_guard<std::mutex> lk(m_pointCloudMtx);
    const PointCloudState* pc = findPointCloud(cloudId);
    return pc ? static_cast<int>(pc->positions.size() / 3) : 0;
}

QVector<QVector3D> MujocoQuickItem::pointCloudPointsRaw(int cloudId) const {
    QVector<QVector3D> result;
    std::lock_guard<std::mutex> lk(m_pointCloudMtx);
    const PointCloudState* pc = findPointCloud(cloudId);
    if (!pc) return result;
    const size_t n = pc->positions.size() / 3;
    result.reserve(static_cast<int>(n));
    for (size_t i = 0; i < n; ++i) {
        result.append(QVector3D(pc->positions[3 * i + 0],
                                pc->positions[3 * i + 1],
                                pc->positions[3 * i + 2]));
    }
    return result;
}

QVariantList MujocoQuickItem::pointCloudPoints(int cloudId) const {
    QVariantList result;
    const QVector<QVector3D> points = pointCloudPointsRaw(cloudId);
    result.reserve(points.size());
    for (const QVector3D& p : points) result.append(QVariant::fromValue(p));
    return result;
}

// ---------------------------------------------------------------------------
// 碰撞点标记（固定像素圆点 overlay，闪烁）
// ---------------------------------------------------------------------------

void MujocoQuickItem::setContactMarkersEnabled(bool enabled) {
    if (m_contactMarkersEnabled.exchange(enabled) == enabled) return;
    if (!enabled) {
        // 关闭时立即清空当前标记，避免残留最后一帧的点。
        std::lock_guard<std::mutex> lk(m_contactMarkerMtx);
        m_contactMarkerPts.reset();
    }
}

bool MujocoQuickItem::contactMarkersEnabled() const {
    return m_contactMarkersEnabled.load();
}

void MujocoQuickItem::setContactMarkerMode(ContactMarkerMode mode) {
    m_contactMarkerMode.store(static_cast<int>(mode));
}

MujocoQuickItem::ContactMarkerMode MujocoQuickItem::contactMarkerMode() const {
    return static_cast<ContactMarkerMode>(m_contactMarkerMode.load());
}

void MujocoQuickItem::setContactMarkerSize(float pixelDiameter) {
    std::lock_guard<std::mutex> lk(m_contactMarkerMtx);
    m_contactMarkerSizePx = pixelDiameter > 0.0f ? pixelDiameter : 1.0f;
}

void MujocoQuickItem::setContactMarkerColors(const QVector4D& fill, const QVector4D& outline) {
    std::lock_guard<std::mutex> lk(m_contactMarkerMtx);
    m_contactMarkerFill = fill;
    m_contactMarkerOutline = outline;
}

void MujocoQuickItem::setContactMarkerBlink(float hz) {
    // 以 mHz 存进原子量，渲染线程读。hz<=0 => 0 => 常亮。
    m_contactMarkerBlinkMilliHz.store(hz > 0.0f ? static_cast<int>(hz * 1000.0f) : 0);
}

int MujocoQuickItem::contactMarkerCount() const {
    std::lock_guard<std::mutex> lk(m_contactMarkerMtx);
    return m_contactMarkerPts ? static_cast<int>(m_contactMarkerPts->size() / 3) : 0;
}

// ---------------------------------------------------------------------------
// 整场景描边（线稿叠加）
// ---------------------------------------------------------------------------

void MujocoQuickItem::setOutlineEnabled(bool enabled) {
    m_outlineEnabled.store(enabled);
}

bool MujocoQuickItem::outlineEnabled() const {
    return m_outlineEnabled.load();
}

void MujocoQuickItem::setOutlineColor(const QVector4D& rgba) {
    std::lock_guard<std::mutex> lk(m_outlineMtx);
    m_outlineColor = rgba;
}

QVector4D MujocoQuickItem::outlineColor() const {
    std::lock_guard<std::mutex> lk(m_outlineMtx);
    return m_outlineColor;
}

void MujocoQuickItem::setOutlineWidthPx(float px) {
    std::lock_guard<std::mutex> lk(m_outlineMtx);
    m_outlineWidthPx = qBound(1.0f, px, 8.0f);
}

float MujocoQuickItem::outlineWidthPx() const {
    std::lock_guard<std::mutex> lk(m_outlineMtx);
    return m_outlineWidthPx;
}

void MujocoQuickItem::setOutlineCreasesEnabled(bool enabled) {
    std::lock_guard<std::mutex> lk(m_outlineMtx);
    m_outlineCreases = enabled;
}

bool MujocoQuickItem::outlineCreasesEnabled() const {
    std::lock_guard<std::mutex> lk(m_outlineMtx);
    return m_outlineCreases;
}

void MujocoQuickItem::setOutlineCreaseAngleDeg(float deg) {
    std::lock_guard<std::mutex> lk(m_outlineMtx);
    m_outlineCreaseAngleDeg = qBound(1.0f, deg, 179.0f);
}

float MujocoQuickItem::outlineCreaseAngleDeg() const {
    std::lock_guard<std::mutex> lk(m_outlineMtx);
    return m_outlineCreaseAngleDeg;
}

void MujocoQuickItem::setOutlineDepthThreshold(float rel) {
    std::lock_guard<std::mutex> lk(m_outlineMtx);
    m_outlineDepthThreshold = qBound(1e-4f, rel, 1.0f);
}

float MujocoQuickItem::outlineDepthThreshold() const {
    std::lock_guard<std::mutex> lk(m_outlineMtx);
    return m_outlineDepthThreshold;
}

// 物理线程（持 sim.mtx）：按当前 d->contact 刷新标记点集。
// 两种模式（m_contactMarkerMode）：单点 = 每对碰撞 body 取穿透最深处一个点；
// 多点 = 画出所有穿透接触点。两者口径一致：仅计穿透接触（dist<0）、被求解器
// 激活（exclude==0 且 efc_address>=0）、跳过 world body(id 0)。coal 注入的
// 接触也在同一张表里，自然一并计入。采样上限防止异常接触爆量。
void MujocoQuickItem::sampleContactMarkersLocked(const mjModel* m, const mjData* d) {
    if (!m_contactMarkersEnabled.load()) {
        std::lock_guard<std::mutex> lk(m_contactMarkerMtx);
        m_contactMarkerPts.reset();   // 关掉时清空快照（渲染线程下一帧就不画了）
        return;
    }
    if (!m || !d) return;

    const bool allPoints = (m_contactMarkerMode.load() == ContactMarkerAllPoints);

    // 单点模式：(bodyA,bodyB) 归一化为 key → 该对目前最深接触的 (dist, pos)。
    struct Deepest { double dist; float pos[3]; };
    std::unordered_map<long long, Deepest> best;
    std::vector<float> pts;
    if (allPoints)
        pts.reserve(static_cast<size_t>(d->ncon) * 3);
    else
        best.reserve(static_cast<size_t>(d->ncon));

    for (int i = 0; i < d->ncon; ++i) {
        const mjContact& c = d->contact[i];
        if (c.exclude != 0 || c.efc_address < 0) continue;  // 未激活
        if (c.dist >= 0) continue;                           // 非穿透
        const int b0 = (c.geom[0] >= 0) ? m->geom_bodyid[c.geom[0]] : -1;
        const int b1 = (c.geom[1] >= 0) ? m->geom_bodyid[c.geom[1]] : -1;
        if (b0 <= 0 && b1 <= 0) continue;                    // 两边都是 world/无效

        if (allPoints) {
            if (static_cast<int>(pts.size() / 3) >= kMaxContactMarkers) break;
            pts.push_back(static_cast<float>(c.pos[0]));
            pts.push_back(static_cast<float>(c.pos[1]));
            pts.push_back(static_cast<float>(c.pos[2]));
            continue;
        }

        const int lo = std::min(b0, b1);
        const int hi = std::max(b0, b1);
        const long long key = (static_cast<long long>(lo) << 32) ^ static_cast<unsigned>(hi);
        auto it = best.find(key);
        if (it == best.end() || c.dist < it->second.dist) {
            Deepest dd;
            dd.dist = c.dist;
            dd.pos[0] = static_cast<float>(c.pos[0]);
            dd.pos[1] = static_cast<float>(c.pos[1]);
            dd.pos[2] = static_cast<float>(c.pos[2]);
            best[key] = dd;
        }
    }

    if (!allPoints) {
        pts.reserve(best.size() * 3);
        for (const auto& kv : best) {
            if (static_cast<int>(pts.size() / 3) >= kMaxContactMarkers) break;
            pts.push_back(kv.second.pos[0]);
            pts.push_back(kv.second.pos[1]);
            pts.push_back(kv.second.pos[2]);
        }
    }

    std::lock_guard<std::mutex> lk(m_contactMarkerMtx);
    // 发布不可变快照（move 进 make_shared：顶点缓冲不复制，只多一次控制块分配）。
    m_contactMarkerPts = std::make_shared<std::vector<float>>(std::move(pts));
}

// 物理线程（持 sim.mtx）：刷新每个 geom 的世界位姿快照，供渲染线程的描边
// G-buffer 使用。几何类型/尺寸/mesh id 是编译期属性，一并拷进来，渲染线程
// 就只需要读 mesh 顶点数组（mjModel 在渲染线程本来就可读，mjr_render 也这么做）。
void MujocoQuickItem::sampleOutlineGeomsLocked(const mjModel* m, const mjData* d) {
    if (!m_outlineEnabled.load()) return;
    if (!m || !d) return;

    std::vector<OutlineGeomSample> samples(static_cast<size_t>(std::max(0, static_cast<int>(m->ngeom))));
    for (int g = 0; g < static_cast<int>(m->ngeom); ++g) {
        OutlineGeomSample& s = samples[static_cast<size_t>(g)];
        s.geomId   = g;
        s.geomType = m->geom_type[g];
        s.meshId   = (s.geomType == mjGEOM_MESH) ? m->geom_dataid[g] : -1;
        for (int k = 0; k < 3; ++k) {
            s.size[k] = static_cast<float>(m->geom_size[3 * g + k]);
            s.xpos[k] = static_cast<float>(d->geom_xpos[3 * g + k]);
        }
        for (int k = 0; k < 9; ++k)
            s.xmat[k] = static_cast<float>(d->geom_xmat[9 * g + k]);
    }

    std::lock_guard<std::mutex> lk(m_outlineMtx);
    // 发布不可变快照（move 进 make_shared：缓冲不复制，只多一次控制块分配）。
    m_outlineSamples = std::make_shared<std::vector<OutlineGeomSample>>(std::move(samples));
}

// 渲染线程：把点云用 GL_POINTS 画进 MuJoCo 离屏 FBO（共享深度，正确互遮挡），
// 并把 always-on-top 的 gizmo 线框用关掉深度的叠加层画在最前。
void MujocoQuickItem::onRenderOverlay(unsigned int targetFbo, int viewWidth, int viewHeight) {
    if (!m_sim || viewWidth <= 0 || viewHeight <= 0) return;

    struct DrawItem { int id; int style; float size; QVector4D color; bool visible;
                      bool reflect; float planeZ; float reflectIntensity; };
    std::vector<DrawItem> draws;
    std::vector<int> ids;
    bool anyVisible = false;
    {
        std::lock_guard<std::mutex> lk(m_pointCloudMtx);
        if (m_pointClouds.empty()) {
            if (m_pointRenderer) m_pointRenderer->retainOnly({});
        } else {
            if (!m_pointRenderer) m_pointRenderer.reset(new PointCloudRenderer());
            ids.reserve(m_pointClouds.size());
            draws.reserve(m_pointClouds.size());
            for (PointCloudState& pc : m_pointClouds) {
                ids.push_back(pc.id);
                if (pc.dirtyPositions) {
                    const int count = static_cast<int>(pc.positions.size() / 3);
                    m_pointRenderer->uploadPositions(pc.id, pc.positions.data(), count);
                    pc.dirtyPositions = false;
                }
                if (pc.dirtyColors) {
                    const int ccount = static_cast<int>(pc.colors.size() / 4);
                    m_pointRenderer->uploadColors(
                        pc.id, pc.colors.empty() ? nullptr : pc.colors.data(), ccount);
                    pc.dirtyColors = false;
                }
                draws.push_back({pc.id, pc.style, pc.pointSize, pc.rgba, pc.visible,
                                 pc.groundReflection, pc.reflectionPlaneZ,
                                 pc.reflectionIntensity});
                if (pc.visible && !pc.positions.empty()) anyVisible = true;
            }
            m_pointRenderer->retainOnly(ids);
        }
    }

    // gizmo always-on-top 线段（从 DragTeachGizmo 拷出一份，绘制时不持锁）。
    std::vector<DragTeachGizmo::LineBatch> gizmoLines;
    std::vector<AxisGizmo::LineBatch>      axisLines;
    if (m_gizmo.alwaysOnTop())
        gizmoLines = m_gizmo.overlayLinesCopy();
    if (m_axisGizmo.alwaysOnTop())
        axisLines = m_axisGizmo.overlayLinesCopy();

    // 碰撞点标记：只取一次不可变快照（O(1)，不再整份拷贝）+ 读样式；闪烁相位用
    // 墙钟（steady_clock），这样仿真暂停时标记仍继续闪。blinkMilliHz==0 => 常亮；
    // 否则半周期内不画。
    std::shared_ptr<const std::vector<float>> markerPts;
    float     markerSizePx = 0.0f;
    QVector4D markerFill, markerOutline;
    bool      markersOn = false;
    {
        std::lock_guard<std::mutex> lk(m_contactMarkerMtx);
        if (m_contactMarkersEnabled.load() && m_contactMarkerPts && !m_contactMarkerPts->empty()) {
            const int mHz = m_contactMarkerBlinkMilliHz.load();
            bool showPhase = true;
            if (mHz > 0) {
                const double t = std::chrono::duration<double>(
                    std::chrono::steady_clock::now().time_since_epoch()).count();
                const double period = 1000.0 / static_cast<double>(mHz);
                showPhase = std::fmod(t, period) < period * 0.5;  // 前半周期显示
            }
            if (showPhase) {
                markerPts = m_contactMarkerPts;   // 指针拷贝，不复制点集
                markerSizePx = m_contactMarkerSizePx;
                markerFill = m_contactMarkerFill;
                markerOutline = m_contactMarkerOutline;
                markersOn = true;
            }
        }
    }

    // 整场景描边：拷样式 + 取 geom 位姿快照（物理线程整份替换、这里只拷指针）。
    OutlineStyle outlineStyle;
    std::shared_ptr<const std::vector<OutlineGeomSample>> outlineSamples;
    bool outlineOn = m_outlineEnabled.load(std::memory_order_relaxed);
    if (outlineOn) {
        std::lock_guard<std::mutex> lk(m_outlineMtx);
        outlineStyle.color = m_outlineColor;
        outlineStyle.widthPx = m_outlineWidthPx;
        outlineStyle.creases = m_outlineCreases;
        outlineStyle.creaseAngleDeg = m_outlineCreaseAngleDeg;
        outlineStyle.depthThreshold = m_outlineDepthThreshold;
        outlineSamples = m_outlineSamples;   // O(1)
    }
    outlineOn = outlineOn && outlineSamples && !outlineSamples->empty();

    // 轨迹线段（useLine=true）：顶点按轨迹各自持有。只查一下有没有内容，真正绘制在
    // beginFrame 之后。放在这个判断之前，否则只有轨迹时会被提前 return 掉。
    bool anyTrajLines = false;
    {
        std::lock_guard<std::mutex> lk(m_trajLineMtx);
        for (const TrajLineBatch& b : m_trajLineBatches) {
            if (b.xyz && !b.xyz->empty()) { anyTrajLines = true; break; }
        }
    }

    if (!anyVisible && gizmoLines.empty() && axisLines.empty() &&
        !markersOn && !outlineOn && !anyTrajLines)
        return;
    if (!m_pointRenderer) m_pointRenderer.reset(new PointCloudRenderer());

    // 相机：与 mjr_render 的 setView 一致，mono 取 camera[0]/camera[1] 的平均。
    const mjvScene& scn = m_sim->scn;
    mjvGLCamera cam = mjv_averageCamera(&scn.camera[0], &scn.camera[1]);

    // 3D 场景在离屏 FBO 里的实际视口：MuJoCo UI 左右侧栏存在时会被 inset
    //（simulate.cc::UiLayout 的 uistate.rect[3]）。叠加层必须按同一视口投影，
    // 否则 gizmo/点云会相对场景整体偏移一个侧栏宽度（辅助线在 user_scn 里由
    // mjr_render 画，所以不受影响 —— 这正是当初看起来"只有 gizmo 偏了"的原因）。
    // 顺手刷新缓存，供 GUI 线程的 gizmo 命中/读数（buildGizmoCameraLocked）复用。
    refreshSceneViewportCache();
    int sceneX = 0, sceneY = 0, sceneW = viewWidth, sceneH = viewHeight;
    if (const int cw = m_sceneVpW.load(std::memory_order_relaxed),
                 ch = m_sceneVpH.load(std::memory_order_relaxed);
        cw > 0 && ch > 0) {
        sceneX = m_sceneVpX.load(std::memory_order_relaxed);
        sceneY = m_sceneVpY.load(std::memory_order_relaxed);
        sceneW = cw;
        sceneH = ch;
    }
    // 叠加层共用相机（点云 / 描边 / 命中测试同一套矩阵，避免各自跑偏）。
    const OverlayCamera overlayCam = buildOverlayCamera(
        viewWidth, viewHeight, sceneX, sceneY, sceneW, sceneH,
        cam.pos, cam.forward, cam.up,
        cam.frustum_center, cam.frustum_width, cam.frustum_bottom, cam.frustum_top,
        cam.frustum_near, cam.frustum_far, cam.orthographic != 0,
        scn.enabletransform != 0, scn.translate, scn.rotate, scn.scale,
        PointCloudRenderer::clipControlSupported());

    // 描边第一步：把可见 geom 的法线/深度画进自建 G-buffer。放在点云之前，
    // 因为它是独立 FBO + 独立状态；线本身在点云之后合成。
    if (outlineOn) {
        const mjModel* outlineModel = m_sim->m_;
        std::vector<unsigned char> visibleGeom;
        if (outlineModel) {
            const int ngeom = static_cast<int>(outlineModel->ngeom);
            visibleGeom.assign(static_cast<size_t>(std::max(0, ngeom)), 0);
            for (int i = 0; i < scn.ngeom; ++i) {
                const mjvGeom& g = scn.geoms[i];
                // user_scn 图元（点云/轨迹/gizmo）的 objtype 是 mjOBJ_UNKNOWN，
                // 这里只保留真实 geom，避免给点云和辅助线描边。
                if (g.objtype != mjOBJ_GEOM || g.objid < 0 || g.objid >= ngeom)
                    continue;
                visibleGeom[static_cast<size_t>(g.objid)] = 1;
            }
        }
        if (!m_outlineRenderer) m_outlineRenderer.reset(new OutlineRenderer());
        m_outlineRenderer->buildGeometry(overlayCam, outlineModel,
                                         *outlineSamples, visibleGeom);
    }

    m_pointRenderer->beginFrame(
        targetFbo, viewWidth, viewHeight,
        sceneX, sceneY, sceneW, sceneH,
        cam.pos, cam.forward, cam.up,
        cam.frustum_center, cam.frustum_width, cam.frustum_bottom, cam.frustum_top,
        cam.frustum_near, cam.frustum_far, cam.orthographic != 0,
        scn.enabletransform != 0, scn.translate, scn.rotate, scn.scale);
    // 先画倒影，再画实点云盖在上面。
    // 跟随 MuJoCo 的 mjRND_REFLECTION 标志：场景 UI 关闭 "Reflections" 时
    // 同步不渲染点云倒影，与 MuJoCo 内置几何反射的开关保持一致。
    const bool mujocoReflectionOn = (scn.flags[mjRND_REFLECTION] != 0);
    if (mujocoReflectionOn) {
        for (const DrawItem& it : draws) {
            if (!it.visible || !it.reflect) continue;
            m_pointRenderer->drawCloudReflected(it.id, it.style, it.size, it.color,
                                                it.planeZ, it.reflectIntensity);
        }
    }
    for (const DrawItem& it : draws) {
        if (!it.visible) continue;
        m_pointRenderer->drawCloud(it.id, it.style, it.size, it.color);
    }
    // 描边第二步：全屏边缘检测 → 把线混合到场景上。位置在点云之后、
    // 接触点标记与 gizmo 之前（UI 类叠加层保持在最上层）。
    if (outlineOn) {
        if (!m_outlineRenderer) m_outlineRenderer.reset(new OutlineRenderer());
        m_outlineRenderer->composite(targetFbo, overlayCam, outlineStyle);
    }
    // 轨迹线段（useLine=true）：与场景/点云共用深度缓冲 → 正确互遮挡；每条轨迹
    // 一次 GL_LINES（线段数再多也只增加顶点数，不增加 draw call）。
    // 放在点云之后画，避免写进深度缓冲影响点云倒影的遮挡深度（倒影里不画轨迹）。
    // 整段持锁：追加点会在 GUI 线程就地改这些顶点数组。
    if (anyTrajLines) {
        std::lock_guard<std::mutex> lk(m_trajLineMtx);
        for (const TrajLineBatch& b : m_trajLineBatches) {
            if (!b.xyz || !b.rgba || b.xyz->empty() || b.rgba->empty()) continue;
            m_pointRenderer->drawLines(b.xyz->data(), b.rgba->data(),
                                       static_cast<int>(b.xyz->size() / 3),
                                       b.widthPx, /*depthTest=*/true);
        }
    }
    // 碰撞点标记：点云之后、gizmo 之前；固定像素圆点、关深度（always-on-top）。
    if (markersOn && markerPts) {
        m_pointRenderer->drawMarkers(markerPts->data(),
                                     static_cast<int>(markerPts->size() / 3),
                                     markerSizePx, markerFill, markerOutline,
                                     /*depthTest=*/false);
    }
    // gizmo 最后画、且关掉深度测试 → 永远盖在场景（含点云）之上。
    for (const DragTeachGizmo::LineBatch& b : gizmoLines) {
        m_pointRenderer->drawLines(b.xyz.data(), b.rgba.data(),
                                   static_cast<int>(b.xyz.size() / 3),
                                   b.widthPx, /*depthTest=*/false);
    }
    for (const AxisGizmo::LineBatch& b : axisLines) {
        m_pointRenderer->drawLines(b.xyz.data(), b.rgba.data(),
                                   static_cast<int>(b.xyz.size() / 3),
                                   b.widthPx, /*depthTest=*/false);
    }
    m_pointRenderer->endFrame();
}

void MujocoQuickItem::sampleTrackedTrajectoriesLocked(const mjModel* m, const mjData* d) {
    if (!m || !d) return;
    ensureNameCacheLocked(m);
    bool anyIncremental   = false;
    bool needFullRebuild  = false;
    for (TrajectoryState& t : m_trajectories) {
        // 站点（site）优先于 body：若设置了 site，则解析其当前 id；否则使用
        // trackedBodyId。id 只在模型 / 名字缓存变化后重解析（每帧 toUtf8 会分配）。
        QVector3D p;
        bool have = false;
        if (!t.trackedSiteName.isEmpty()) {
            if (t.trackedSiteModel != m || t.trackedSiteGen != m_nameCache.gen) {
                t.trackedSiteId    = mj_name2id(m, mjOBJ_SITE,
                                                t.trackedSiteName.toUtf8().constData());
                t.trackedSiteModel = m;
                t.trackedSiteGen   = m_nameCache.gen;
            }
            if (t.trackedSiteId >= 0 && t.trackedSiteId < m->nsite) {
                const mjtNum* xp = d->site_xpos + 3 * t.trackedSiteId;
                p = QVector3D(float(xp[0]), float(xp[1]), float(xp[2]));
                have = true;
            }
        } else if (t.trackedBodyId >= 0 && t.trackedBodyId < m->nbody) {
            const mjtNum* xp = d->xpos + 3 * t.trackedBodyId;
            p = QVector3D(float(xp[0]), float(xp[1]), float(xp[2]));
            have = true;
        }
        if (!have) continue;
        // 即使 minDistance==0 也过滤掉与上一个采样点完全相同的点：
        // 否则在仿真暂停 / 物体静止时，每帧都会 push 一个重复点并触发
        // 轨迹重建，与 Qt Quick / mujoco 渲染线程的帧节拍互相挤压导致掉到 ~30fps。
        if (!t.points.empty()) {
            const QVector3D& last = t.points.back().pos;
            const float dist = (p - last).length();
            const float minDist = std::max(float(t.minDistance), 1e-6f);
            if (dist < minDist) continue;
        }
        {
            std::lock_guard<std::mutex> lk(m_trajLineMtx);
            if (appendTrajectoryPointLocked(t, p))
                anyIncremental = true;
            else
                needFullRebuild = true;
        }
    }
    if (needFullRebuild) {
        rebuildTrajectoryGeomsLocked();      // 内部会重建 dirty 的并重新发布快照
    } else if (anyIncremental) {
        // 顶点已就地追加；快照里的 shared_ptr 指向同一 vector，内容自动可见。
        // 仍重新发布一次：轨迹可能刚从「无线段」变成「有线段」需要进快照。
        std::lock_guard<std::mutex> lk(m_trajLineMtx);
        publishTrajectoryLinesLocked();
    }
}

int MujocoQuickItem::addTrajectory(int maxPoints,
                                   float width,
                                   const QVector4D& rgba,
                                   bool useLine) {
    if (maxPoints < 2) maxPoints = 2;
    if (width <= 0.0f) width = 1.0f;
    if (!m_sim) {
        setLastError(QStringLiteral("Scene is not loaded"));
        return -1;
    }
    int newId = -1;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        if (!ensureUserSceneLocked(sim)) return;
        TrajectoryState t;
        t.id        = m_nextTrajectoryId++;
        t.maxPoints = maxPoints;
        t.width     = width;
        t.rgba      = rgba;
        t.useLine   = useLine;
        m_trajectories.push_back(std::move(t));
        newId = m_trajectories.back().id;
        rebuildTrajectoryGeomsLocked();
        markUiRefresh(sim);
        setLastError(QString());
    });
    return newId;
}

bool MujocoQuickItem::removeTrajectory(int trajectoryId) {
    bool removed = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        for (auto it = m_trajectories.begin(); it != m_trajectories.end(); ++it) {
            if (it->id == trajectoryId) {
                m_trajectories.erase(it);
                removed = true;
                break;
            }
        }
        if (removed) {
            rebuildTrajectoryGeomsLocked();
            markUiRefresh(sim);
        }
    });
    return removed;
}

void MujocoQuickItem::clearTrajectories() {
    withSimulateLocked([&](mujoco::Simulate& sim) {
        if (m_trajectories.empty()) return;
        m_trajectories.clear();
        rebuildTrajectoryGeomsLocked();
        markUiRefresh(sim);
    });
}

bool MujocoQuickItem::appendTrajectoryPoint(int trajectoryId, const QVector3D& point) {
    bool ok = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        TrajectoryState* t = findTrajectory(trajectoryId);
        if (!t) return;
        bool incremental = false;
        {
            std::lock_guard<std::mutex> lk(m_trajLineMtx);
            incremental = appendTrajectoryPointLocked(*t, point);
            if (incremental) publishTrajectoryLinesLocked();
        }
        // 丢点（环形队列满）/ 胶囊 / 缓存未建：整条重建一次。
        if (!incremental) rebuildTrajectoryGeomsLocked();
        markUiRefresh(sim);
        ok = true;
    });
    return ok;
}

bool MujocoQuickItem::breakTrajectory(int trajectoryId) {
    bool ok = false;
    withSimulateLocked([&](mujoco::Simulate&) {
        TrajectoryState* t = findTrajectory(trajectoryId);
        if (!t) return;
        t->pendingGap = true;
        ok = true;
    });
    return ok;
}

bool MujocoQuickItem::clearTrajectoryPoints(int trajectoryId) {
    bool ok = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        TrajectoryState* t = findTrajectory(trajectoryId);
        if (!t) return;
        if (!t->points.empty()) {
            t->points.clear();
            t->lineDirty = true;
            rebuildTrajectoryGeomsLocked();
            markUiRefresh(sim);
        }
        t->pendingGap = false;
        ok = true;
    });
    return ok;
}

int MujocoQuickItem::trajectoryCount() const {
    int n = 0;
    if (!m_sim) return n;
    std::unique_lock<std::recursive_mutex> lk(m_sim->mtx);
    n = static_cast<int>(m_trajectories.size());
    return n;
}

int MujocoQuickItem::trajectoryPointCount(int trajectoryId) const {
    int n = 0;
    if (!m_sim) return n;
    std::unique_lock<std::recursive_mutex> lk(m_sim->mtx);
    const TrajectoryState* t = findTrajectory(trajectoryId);
    if (t) n = static_cast<int>(t->points.size());
    return n;
}

bool MujocoQuickItem::setTrajectoryVisible(int trajectoryId, bool visible) {
    bool ok = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        TrajectoryState* t = findTrajectory(trajectoryId);
        if (!t) return;
        if (t->visible != visible) {
            t->visible = visible;
            rebuildTrajectoryGeomsLocked();
            markUiRefresh(sim);
        }
        ok = true;
    });
    return ok;
}

bool MujocoQuickItem::setTrajectoryColor(int trajectoryId, const QVector4D& rgba) {
    bool ok = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        TrajectoryState* t = findTrajectory(trajectoryId);
        if (!t) return;
        t->rgba = rgba;
        t->lineDirty = true;      // 顶点里烤了颜色，必须整条重建
        rebuildTrajectoryGeomsLocked();
        markUiRefresh(sim);
        ok = true;
    });
    return ok;
}

bool MujocoQuickItem::setTrajectoryWidth(int trajectoryId, float width) {
    if (width <= 0.0f) width = 1.0f;
    bool ok = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        TrajectoryState* t = findTrajectory(trajectoryId);
        if (!t) return;
        t->width = width;
        rebuildTrajectoryGeomsLocked();
        markUiRefresh(sim);
        ok = true;
    });
    return ok;
}

bool MujocoQuickItem::setTrajectoryMaxPoints(int trajectoryId, int maxPoints) {
    if (maxPoints < 2) maxPoints = 2;
    bool ok = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        TrajectoryState* t = findTrajectory(trajectoryId);
        if (!t) return;
        t->maxPoints = maxPoints;
        bool changed = false;
        while (static_cast<int>(t->points.size()) > t->maxPoints) {
            t->points.pop_front();
            changed = true;
        }
        if (changed) {
            t->lineDirty = true;  // 顶点随点集变化，整条重建
            rebuildTrajectoryGeomsLocked();
            markUiRefresh(sim);
        }
        ok = true;
    });
    return ok;
}

bool MujocoQuickItem::setTrajectoryTrackedBody(int trajectoryId,
                                               int bodyId,
                                               double minDistance) {
    bool ok = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        TrajectoryState* t = findTrajectory(trajectoryId);
        if (!t) return;
        // 设置 body 跟踪时清空 site 跟踪（互斥）。
        t->trackedSiteName.clear();
        t->trackedSiteId  = -1;
        t->trackedSiteModel = nullptr;
        t->trackedSiteGen   = -1;
        t->trackedBodyId  = bodyId;
        t->minDistance    = minDistance;
        ok = true;
    });
    return ok;
}

bool MujocoQuickItem::setTrajectoryTrackedSite(int trajectoryId,
                                               const QString& siteName,
                                               double minDistance) {
    bool ok = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        TrajectoryState* t = findTrajectory(trajectoryId);
        if (!t) return;
        t->trackedSiteName = siteName.trimmed();
        // 立即尝试解析一次 id（若失败留 -1，由 sample 时再重试）。
        if (!t->trackedSiteName.isEmpty() && sim.m_) {
            t->trackedSiteId = mj_name2id(sim.m_, mjOBJ_SITE,
                                          t->trackedSiteName.toUtf8().constData());
        } else {
            t->trackedSiteId = -1;
        }
        // 换 name 后 id 失效；下一帧采样时按新模型/新名字重解析一次。
        t->trackedSiteModel = nullptr;
        t->trackedSiteGen   = -1;
        t->trackedBodyId = -1;
        t->minDistance   = minDistance;
        ok = true;
    });
    return ok;
}

QStringList MujocoQuickItem::siteNames() const {
    QStringList names;
    if (!m_sim) return names;
    std::unique_lock<std::recursive_mutex> lk(m_sim->mtx);
    const mjModel* m = m_sim->m_;
    if (!m) return names;
    names.reserve(m->nsite);
    for (int i = 0; i < m->nsite; ++i) {
        const char* n = mj_id2name(m, mjOBJ_SITE, i);
        names.append(n ? QString::fromUtf8(n) : QString());
    }
    return names;
}

int MujocoQuickItem::addStaticObstacle(PrimitiveType type,
                                       const QVector3D& position,
                                       const QVector3D& size,
                                       const QVector4D& rgba,
                                       int contype,
                                       int conaffinity,
                                       const QString& name)
{
    QVariantList types;
    QVariantList positions;
    QVariantList sizes;
    QVariantList colors;
    types.append(static_cast<int>(type));
    positions.append(QVariant::fromValue(position));
    sizes.append(QVariant::fromValue(size));
    colors.append(QVariant::fromValue(rgba));

    const QVariantList bodyIds = addStaticObstacleRequests(types, positions, sizes, colors,
                                                           contype, conaffinity, name, true);
    return bodyIds.isEmpty() ? -1 : bodyIds.first().toInt();
}

QVariantList MujocoQuickItem::addStaticObstacles(const QVariantList& types,
                                                 const QVariantList& positions,
                                                 const QVariantList& sizes,
                                                 const QVariantList& rgba,
                                                 int contype,
                                                 int conaffinity,
                                                 const QString& namePrefix)
{
    return addStaticObstacleRequests(types, positions, sizes, rgba,
                                     contype, conaffinity, namePrefix, false);
}

QVariantList MujocoQuickItem::addStaticObstacleRequests(const QVariantList& types,
                                                        const QVariantList& positions,
                                                        const QVariantList& sizes,
                                                        const QVariantList& rgba,
                                                        int contype,
                                                        int conaffinity,
                                                        const QString& namePrefix,
                                                        bool useExactSingleName)
{
    std::vector<PrimitiveRequest> requests;
    QString error;
    const QString effectivePrefix = namePrefix.trimmed().isEmpty() ? QStringLiteral("obstacle") : namePrefix.trimmed();
    if (!buildPrimitiveRequests(types, positions, sizes, rgba,
                                QVector4D(0.9f, 0.25f, 0.15f, 0.8f),
                                effectivePrefix, &requests, &error)) {
        setLastError(error);
        return {};
    }
    if (useExactSingleName && requests.size() == 1) {
        requests[0].name = namePrefix.trimmed();
    }
    if (requests.empty()) {
        setLastError(QString());
        return {};
    }

    if (!m_sim) {
        setLastError(QStringLiteral("Scene is not loaded"));
        return {};
    }

    mjModel* modelForReload = nullptr;
    mjData* dataForReload = nullptr;
    QByteArray displayedFilename;
    std::vector<QString> addedBodyNames;
    QVariantList bodyIds;

    {
        std::unique_lock<std::recursive_mutex> lk(m_sim->mtx);
        if (!m_sim->m_ || !m_sim->d_) {
            setLastError(QStringLiteral("Scene is not loaded"));
            return {};
        }
        if (!m_editSpec) {
            setLastError(QStringLiteral("Current scene is not editable; load an XML scene before adding obstacles"));
            return {};
        }

        mjSpec* spec = mj_copySpec(m_editSpec);
        if (!spec) {
            setLastError(QStringLiteral("Failed to copy MuJoCo spec"));
            return {};
        }

        if (!mj_copyBack(spec, m_sim->m_)) {
            // MuJoCo 3.16 起 copyBack 会拒绝“spec 表达不了”的运行时改动，并给出元素名。
            const char* specErr = mjs_getError(spec);
            const QString reason = specErr && specErr[0]
                ? QString::fromUtf8(specErr)
                : QStringLiteral("Failed to copy current model values back to MuJoCo spec");
            mj_deleteSpec(spec);
            setLastError(reason);
            return {};
        }

        mjsBody* world = mjs_findBody(spec, "world");
        if (!world) {
            mj_deleteSpec(spec);
            setLastError(QStringLiteral("Failed to find MuJoCo world body in spec"));
            return {};
        }

        addedBodyNames.reserve(requests.size());
        for (size_t i = 0; i < requests.size(); ++i) {
            const PrimitiveRequest& request = requests[i];
            const QString baseName = request.name.trimmed().isEmpty()
                ? QStringLiteral("obstacle_%1").arg(m_sim->m_->nbody + static_cast<int>(i))
                : request.name;
            const QString bodyName = uniqueObjectName(m_sim->m_, addedBodyNames, mjOBJ_BODY, baseName);
            const QString geomName = uniqueObjectName(m_sim->m_, {}, mjOBJ_GEOM, bodyName + QStringLiteral("_geom"));

            mjsBody* body = mjs_addBody(world, nullptr);
            mjsGeom* geom = body ? mjs_addGeom(body, nullptr) : nullptr;
            if (!body || !geom) {
                mj_deleteSpec(spec);
                setLastError(QStringLiteral("Failed to add obstacle body or geom"));
                return {};
            }

            const QByteArray bodyNameUtf8 = bodyName.toUtf8();
            const QByteArray geomNameUtf8 = geomName.toUtf8();
            mjs_setName(body->element, bodyNameUtf8.constData());
            mjs_setName(geom->element, geomNameUtf8.constData());
            copyVec3(body->pos, request.position);
            geom->type = static_cast<mjtGeom>(request.geomType);
            setPrimitiveSize(geom, request.geomType, request.size);
            geom->mass = 0.0;
            geom->contype = contype;
            geom->conaffinity = conaffinity;
            geom->rgba[0] = request.rgba.x();
            geom->rgba[1] = request.rgba.y();
            geom->rgba[2] = request.rgba.z();
            geom->rgba[3] = request.rgba.w();
            addedBodyNames.push_back(bodyName);
        }

        const int rc = mj_recompile(spec, nullptr, m_sim->m_, m_sim->d_);
        if (rc != 0) {
            const char* err = mjs_getError(spec);
            const QString reason = err && err[0]
                ? QString::fromUtf8(err)
                : QStringLiteral("Failed to recompile MuJoCo model after adding obstacles");
            mj_deleteSpec(spec);
            setLastError(reason);
            return {};
        }

        mj_deleteSpec(m_editSpec);
        m_editSpec = spec;
        invalidateNameCache();   // 重编译可能新增 body/geom：名字缓存重建
        for (const QString& bodyName : addedBodyNames) {
            bodyIds.append(mj_name2id(m_sim->m_, mjOBJ_BODY, bodyName.toUtf8().constData()));
        }
        mj_forward(m_sim->m_, m_sim->d_);
        markUiRefresh(*m_sim);
        modelForReload = m_sim->m_;
        dataForReload = m_sim->d_;
        displayedFilename = QByteArray(m_sim->filename);
    }

    if (modelForReload && dataForReload) {
        m_sim->Load(modelForReload, dataForReload, displayedFilename.constData());
    }
    setLastError(QString());
    requestRenderUpdate();
    return bodyIds;
}

// ---------------------------------------------------------------------------
// 关节查询与控制
// ---------------------------------------------------------------------------

static constexpr int kJntQposDim[] = {7, 4, 1, 1}; // free, ball, slide, hinge
static const char* const kJntTypeName[] = {"free", "ball", "slide", "hinge"};

static SceneObjectInfo buildSceneObjectInfo(const mjModel* model, const mjData* data, int bodyId)
{
    SceneObjectInfo info;
    if (!model || !data || bodyId < 0 || bodyId >= model->nbody) return info;

    info.bodyId = bodyId;
    info.name = objectName(model, mjOBJ_BODY, bodyId);
    info.parentBodyId = model->body_parentid[bodyId];
    info.parentName = objectName(model, mjOBJ_BODY, info.parentBodyId);
    info.position = vectorFrom3(data->xpos + 3 * bodyId);
    info.localPosition = vectorFrom3(model->body_pos + 3 * bodyId);
    info.orientation = quaternionFrom4(data->xquat + 4 * bodyId);
    info.localOrientation = quaternionFrom4(model->body_quat + 4 * bodyId);
    info.mass = static_cast<double>(model->body_mass[bodyId]);
    info.jointCount = model->body_jntnum[bodyId];
    info.geomCount = model->body_geomnum[bodyId];
    info.movable = model->body_dofnum[bodyId] > 0;

    if (info.geomCount > 0) {
        const int geomId = model->body_geomadr[bodyId];
        info.firstGeomId = geomId;
        info.firstGeomName = objectName(model, mjOBJ_GEOM, geomId);
        info.firstGeomType = model->geom_type[geomId];
        info.firstGeomTypeName = geomTypeName(info.firstGeomType);
        info.firstGeomSize = vectorFrom3(model->geom_size + 3 * geomId);
        const float* rgba = model->geom_rgba + 4 * geomId;
        info.firstGeomRgba = QVector4D(rgba[0], rgba[1], rgba[2], rgba[3]);
        info.firstGeomContype    = model->geom_contype[geomId];
        info.firstGeomConaffinity = model->geom_conaffinity[geomId];
    }
    return info;
}

static bool setBodyGeomSize(mjModel* model, int bodyId, const QVector3D& size)
{
    if (!model || bodyId < 0 || bodyId >= model->nbody) return false;

    const int geomCount = model->body_geomnum[bodyId];
    const int firstGeom = model->body_geomadr[bodyId];
    if (geomCount <= 0 || firstGeom < 0) return false;

    const mjtNum sx = positiveOr(size.x(), 0.001);
    const mjtNum sy = positiveOr(size.y(), sx);
    const mjtNum sz = positiveOr(size.z(), sy);
    int written = 0;
    for (int i = 0; i < geomCount; ++i) {
        const int geomId = firstGeom + i;
        // mesh geom 的 size 是编译期从 mesh 资源算出的包围盒，不是可写属性。MuJoCo 3.16
        // 起改动它会让 mj_copyBack / mj_saveLastXML 直接报错（“the size of a mesh geom
        // was changed in the model”），所以这里跳过。
        if (model->geom_type[geomId] == mjGEOM_MESH) continue;
        mjtNum* geomSize = model->geom_size + 3 * geomId;
        geomSize[0] = sx;
        geomSize[1] = sy;
        geomSize[2] = sz;
        ++written;
    }
    return written > 0;
}

static bool scaleBodyGeoms(mjModel* model, int bodyId, const QVector3D& scale)
{
    if (!model || bodyId < 0 || bodyId >= model->nbody) return false;
    const int geomCount = model->body_geomnum[bodyId];
    const int firstGeom = model->body_geomadr[bodyId];
    if (geomCount <= 0 || firstGeom < 0) return false;

    const mjtNum sx = positiveOr(scale.x(), 1.0);
    const mjtNum sy = positiveOr(scale.y(), sx);
    const mjtNum sz = positiveOr(scale.z(), sy);
    int written = 0;
    for (int i = 0; i < geomCount; ++i) {
        const int geomId = firstGeom + i;
        // 同 setBodyGeomSize：mesh geom 的 size 由 mesh 资源决定，写脏会导致
        // MuJoCo 3.16 的 mj_copyBack / mj_saveLastXML 失败。
        if (model->geom_type[geomId] == mjGEOM_MESH) continue;
        mjtNum* geomSize = model->geom_size + 3 * geomId;
        geomSize[0] *= sx;
        geomSize[1] *= sy;
        geomSize[2] *= sz;
        ++written;
    }
    return written > 0;
}

int MujocoQuickItem::objectCount() const
{
    int count = 0;
    withSimulation([&](const mjModel* model, mjData*) {
        count = model->nbody;
    });
    return count;
}

SceneObjectInfo MujocoQuickItem::objectInfo(int index) const
{
    SceneObjectInfo result;
    withSimulation([&](const mjModel* model, mjData* data) {
        if (index < 0 || index >= model->nbody) return;
        result = buildSceneObjectInfo(model, data, index);
    });
    return result;
}

QVariantList MujocoQuickItem::objects() const
{
    QVariantList result;
    withSimulation([&](const mjModel* model, mjData* data) {
        result.reserve(model->nbody);
        for (int bodyId = 0; bodyId < model->nbody; ++bodyId) {
            result.append(QVariant::fromValue(buildSceneObjectInfo(model, data, bodyId)));
        }
    });
    return result;
}

bool MujocoQuickItem::setObjectPosition(int bodyId, const QVector3D& position)
{
    bool applied = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        if (!sim.m_ || !sim.d_ || bodyId < 0 || bodyId >= sim.m_->nbody) return;

        const int freeJointId = freeJointIndexForBody(sim.m_, bodyId);
        if (freeJointId >= 0) {
            setFreeJointPosition(sim.m_, sim.d_,
                                 sim.qpos_, sim.qpos_prev_,
                                 freeJointId, position);
        } else {
            setBodyLocalPositionFromWorld(sim.m_, sim.d_, bodyId, position);
            mj_setConst(sim.m_, sim.d_);
        }
        mj_forward(sim.m_, sim.d_);
        markUiRefresh(sim);
        applied = true;
    });
    return applied;
}

bool MujocoQuickItem::setObjectOrientation(int bodyId, const QQuaternion& orientation)
{
    bool applied = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        if (!sim.m_ || !sim.d_ || bodyId < 0 || bodyId >= sim.m_->nbody) return;

        const int freeJointId = freeJointIndexForBody(sim.m_, bodyId);
        if (freeJointId >= 0) {
            setFreeJointOrientation(sim.m_, sim.d_,
                                    sim.qpos_, sim.qpos_prev_,
                                    freeJointId, orientation);
        } else {
            setBodyLocalOrientationFromWorld(sim.m_, sim.d_, bodyId, orientation);
            mj_setConst(sim.m_, sim.d_);
        }
        mj_forward(sim.m_, sim.d_);
        markUiRefresh(sim);
        applied = true;
    });
    return applied;
}

bool MujocoQuickItem::setObjectPose(int bodyId,
                                    const QVector3D& position,
                                    const QQuaternion& orientation)
{
    bool applied = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        if (!sim.m_ || !sim.d_ || bodyId < 0 || bodyId >= sim.m_->nbody) return;

        const int freeJointId = freeJointIndexForBody(sim.m_, bodyId);
        if (freeJointId >= 0) {
            setFreeJointPosition(sim.m_, sim.d_,
                                 sim.qpos_, sim.qpos_prev_,
                                 freeJointId, position);
            setFreeJointOrientation(sim.m_, sim.d_,
                                    sim.qpos_, sim.qpos_prev_,
                                    freeJointId, orientation);
        } else {
            setBodyLocalPositionFromWorld(sim.m_, sim.d_, bodyId, position);
            setBodyLocalOrientationFromWorld(sim.m_, sim.d_, bodyId, orientation);
            mj_setConst(sim.m_, sim.d_);
        }
        mj_forward(sim.m_, sim.d_);
        markUiRefresh(sim);
        applied = true;
    });
    return applied;
}

bool MujocoQuickItem::setObjectLocalPosition(int bodyId, const QVector3D& localPosition)
{
    bool applied = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        if (!sim.m_ || !sim.d_ || bodyId < 0 || bodyId >= sim.m_->nbody) return;
        const int freeJointId = freeJointIndexForBody(sim.m_, bodyId);
        if (freeJointId >= 0) {
            // free joint body：仍走 qpos（free joint 的 pos 即局部于世界）
            setFreeJointPosition(sim.m_, sim.d_,
                                 sim.qpos_, sim.qpos_prev_,
                                 freeJointId, localPosition);
        } else {
            // 静态 body：直接写 model->body_pos，等同于 XML 的 pos 属性
            mjtNum* bodyPos = sim.m_->body_pos + 3 * bodyId;
            bodyPos[0] = static_cast<mjtNum>(localPosition.x());
            bodyPos[1] = static_cast<mjtNum>(localPosition.y());
            bodyPos[2] = static_cast<mjtNum>(localPosition.z());
            mj_setConst(sim.m_, sim.d_);
        }
        mj_forward(sim.m_, sim.d_);
        markUiRefresh(sim);
        applied = true;
    });
    return applied;
}

bool MujocoQuickItem::setObjectLocalPose(int bodyId,
                                         const QVector3D& localPosition,
                                         const QQuaternion& localOrientation)
{
    bool applied = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        if (!sim.m_ || !sim.d_ || bodyId < 0 || bodyId >= sim.m_->nbody) return;
        const int freeJointId = freeJointIndexForBody(sim.m_, bodyId);
        if (freeJointId >= 0) {
            setFreeJointPosition(sim.m_, sim.d_,
                                 sim.qpos_, sim.qpos_prev_,
                                 freeJointId, localPosition);
            setFreeJointOrientation(sim.m_, sim.d_,
                                    sim.qpos_, sim.qpos_prev_,
                                    freeJointId, localOrientation);
        } else {
            // 直接写 model->body_pos / body_quat（XML pos/quat 属性语义）
            mjtNum* bodyPos = sim.m_->body_pos + 3 * bodyId;
            bodyPos[0] = static_cast<mjtNum>(localPosition.x());
            bodyPos[1] = static_cast<mjtNum>(localPosition.y());
            bodyPos[2] = static_cast<mjtNum>(localPosition.z());
            mjtNum localQuat[4];
            quaternionToMj(localOrientation, localQuat);
            mju_normalize4(localQuat);
            mjtNum* bodyQuat = sim.m_->body_quat + 4 * bodyId;
            for (int i = 0; i < 4; ++i) bodyQuat[i] = localQuat[i];
            mj_setConst(sim.m_, sim.d_);
        }
        mj_forward(sim.m_, sim.d_);
        markUiRefresh(sim);
        applied = true;
    });
    return applied;
}

bool MujocoQuickItem::setObjectSize(int bodyId, const QVector3D& size)
{
    bool applied = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        if (!sim.m_ || !sim.d_) return;
        if (!setBodyGeomSize(sim.m_, bodyId, size)) return;
        mj_setConst(sim.m_, sim.d_);
        mj_forward(sim.m_, sim.d_);
        markUiRefresh(sim);
        applied = true;
    });
    return applied;
}

bool MujocoQuickItem::scaleObject(int bodyId, const QVector3D& scale)
{
    bool applied = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        if (!sim.m_ || !sim.d_) return;
        if (!scaleBodyGeoms(sim.m_, bodyId, scale)) return;
        mj_setConst(sim.m_, sim.d_);
        mj_forward(sim.m_, sim.d_);
        markUiRefresh(sim);
        applied = true;
    });
    return applied;
}

bool MujocoQuickItem::setObjectColor(int bodyId, const QVector4D& rgba)
{
    bool applied = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        mjModel* model = sim.m_;
        if (!model || bodyId < 0 || bodyId >= model->nbody) return;
        const int geomCount = model->body_geomnum[bodyId];
        const int firstGeom = model->body_geomadr[bodyId];
        if (geomCount <= 0 || firstGeom < 0) return;
        for (int i = 0; i < geomCount; ++i) {
            float* dst = model->geom_rgba + 4 * (firstGeom + i);
            dst[0] = rgba.x();
            dst[1] = rgba.y();
            dst[2] = rgba.z();
            dst[3] = rgba.w();
        }
        markUiRefresh(sim);
        applied = true;
    });
    return applied;
}

QVector<QVector4D> MujocoQuickItem::objectGeomColors(int bodyId) const
{
    QVector<QVector4D> result;
    withSimulation([&](const mjModel* model, mjData*) {
        if (!model || bodyId < 0 || bodyId >= model->nbody) return;
        const int geomCount = model->body_geomnum[bodyId];
        const int firstGeom = model->body_geomadr[bodyId];
        if (geomCount <= 0 || firstGeom < 0) return;
        result.reserve(geomCount);
        for (int i = 0; i < geomCount; ++i) {
            const float* src = model->geom_rgba + 4 * (firstGeom + i);
            result.append(QVector4D(src[0], src[1], src[2], src[3]));
        }
    });
    return result;
}

bool MujocoQuickItem::setObjectGeomColors(int bodyId, const QVector<QVector4D>& colors)
{
    if (colors.isEmpty()) return false;
    bool applied = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        mjModel* model = sim.m_;
        if (!model || bodyId < 0 || bodyId >= model->nbody) return;
        const int geomCount = model->body_geomnum[bodyId];
        const int firstGeom = model->body_geomadr[bodyId];
        if (geomCount <= 0 || firstGeom < 0) return;
        for (int i = 0; i < geomCount; ++i) {
            const QVector4D& c = colors[qMin(i, colors.size() - 1)];
            float* dst = model->geom_rgba + 4 * (firstGeom + i);
            dst[0] = c.x(); dst[1] = c.y(); dst[2] = c.z(); dst[3] = c.w();
        }
        markUiRefresh(sim);
        applied = true;
    });
    return applied;
}

bool MujocoQuickItem::setObjectContype(int bodyId, int contype)
{
    bool applied = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        mjModel* model = sim.m_;
        if (!model || bodyId < 0 || bodyId >= model->nbody) return;
        const int geomCount = model->body_geomnum[bodyId];
        const int firstGeom = model->body_geomadr[bodyId];
        if (geomCount <= 0 || firstGeom < 0) return;
        for (int i = 0; i < geomCount; ++i)
            model->geom_contype[firstGeom + i] = contype;
        applied = true;
    });
    return applied;
}

bool MujocoQuickItem::setObjectConaffinity(int bodyId, int conaffinity)
{
    bool applied = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        mjModel* model = sim.m_;
        if (!model || bodyId < 0 || bodyId >= model->nbody) return;
        const int geomCount = model->body_geomnum[bodyId];
        const int firstGeom = model->body_geomadr[bodyId];
        if (geomCount <= 0 || firstGeom < 0) return;
        for (int i = 0; i < geomCount; ++i)
            model->geom_conaffinity[firstGeom + i] = conaffinity;
        applied = true;
    });
    return applied;
}

int MujocoQuickItem::objectContype(int bodyId) const
{
    int result = 0;
    withSimulation([&](const mjModel* model, mjData*) {
        if (!model || bodyId < 0 || bodyId >= model->nbody) return;
        const int firstGeom = model->body_geomadr[bodyId];
        if (model->body_geomnum[bodyId] > 0 && firstGeom >= 0)
            result = model->geom_contype[firstGeom];
    });
    return result;
}

int MujocoQuickItem::objectConaffinity(int bodyId) const
{
    int result = 0;
    withSimulation([&](const mjModel* model, mjData*) {
        if (!model || bodyId < 0 || bodyId >= model->nbody) return;
        const int firstGeom = model->body_geomadr[bodyId];
        if (model->body_geomnum[bodyId] > 0 && firstGeom >= 0)
            result = model->geom_conaffinity[firstGeom];
    });
    return result;
}

BodyMeshData MujocoQuickItem::bodyCollisionMesh(int bodyId) const
{
    BodyMeshData result;
    withSimulation([&](const mjModel* model, mjData*) {
        if (!model || bodyId < 0 || bodyId >= model->nbody) return;
        const int geomCount = model->body_geomnum[bodyId];
        const int firstGeom = model->body_geomadr[bodyId];
        if (geomCount <= 0 || firstGeom < 0) return;

        for (int g = 0; g < geomCount; ++g) {
            const int geomId = firstGeom + g;
            if (model->geom_type[geomId] != mjGEOM_MESH) continue;
            const int meshId = model->geom_dataid[geomId];
            if (meshId < 0 || meshId >= model->nmesh) continue;

            const int vertAdr = model->mesh_vertadr[meshId];
            const int vertNum = model->mesh_vertnum[meshId];
            const int faceAdr = model->mesh_faceadr[meshId];
            const int faceNum = model->mesh_facenum[meshId];
            if (vertNum <= 0 || faceNum <= 0) continue;

            // geom 局部位姿（相对 body），把 mesh 顶点变换到 body 坐标系。
            const QVector3D geomPos = vectorFrom3(model->geom_pos + 3 * geomId);
            QQuaternion geomQuat = quaternionFrom4(model->geom_quat + 4 * geomId);
            geomQuat.normalize();

            const int base = result.vertices.size();
            result.vertices.reserve(base + vertNum);
            for (int v = 0; v < vertNum; ++v) {
                const float* mv = model->mesh_vert + 3 * (vertAdr + v);
                const QVector3D local(mv[0], mv[1], mv[2]);
                result.vertices.append(geomPos + geomQuat.rotatedVector(local));
            }
            result.indices.reserve(result.indices.size() + faceNum * 3);
            for (int f = 0; f < faceNum; ++f) {
                const int* face = model->mesh_face + 3 * (faceAdr + f);
                result.indices.append(base + face[0]);
                result.indices.append(base + face[1]);
                result.indices.append(base + face[2]);
            }
            result.valid = true;
        }
    });
    return result;
}

// ---------------------------------------------------------------------------
// 外部窄阶段碰撞接入
// ---------------------------------------------------------------------------
std::vector<MujocoQuickItem*> MujocoQuickItem::s_narrowPhaseHosts;
std::mutex                    MujocoQuickItem::s_narrowPhaseMutex;
void*                         MujocoQuickItem::s_origMeshCollisionFn = nullptr;

MujocoQuickItem* MujocoQuickItem::hostForModel(const mjModel* m)
{
    if (!m) return nullptr;
    std::lock_guard<std::mutex> lk(s_narrowPhaseMutex);
    for (MujocoQuickItem* h : s_narrowPhaseHosts) {
        // 每个实例拥有独立的 mjModel/mjData；当前正在碰撞的 m 唯一对应其中一个
        // 实例（即正在 step/forward 的那一个，必然存活）。
        if (h && h->m_sim && h->m_sim->m_ == m)
            return h;
    }
    return nullptr;
}

namespace {
// 返回 body 的第一个 mesh geom 的 geom id；无则 -1。用于多 geom body 去重：
// 一个 body 对只在其代表 mesh geom 对上计算一次外部碰撞。
int firstMeshGeomOfBody(const mjModel* m, int body)
{
    if (!m || body < 0 || body >= m->nbody) return -1;
    const int n   = m->body_geomnum[body];
    const int adr = m->body_geomadr[body];
    for (int i = 0; i < n; ++i) {
        const int g = adr + i;
        if (g >= 0 && g < m->ngeom && m->geom_type[g] == mjGEOM_MESH)
            return g;
    }
    return -1;
}
} // namespace

int MujocoQuickItem::externalMeshCollisionThunk(const mjModel* m, mjData* d,
                                                mjPreContact* con, int g1, int g2,
                                                double margin)
{
    // 全局表是进程级的，被 patch 后所有实例的 mesh×mesh 都会走到这里；
    // 按传入的 mjModel* 反查安装了外部窄阶段的对应实例，未安装或不匹配
    // 的实例回退到 MuJoCo 原始 mesh 碰撞。
    MujocoQuickItem* host = hostForModel(m);
    auto fallback = [&]() -> int {
        if (s_origMeshCollisionFn) {
            auto fn = reinterpret_cast<mjfCollision>(s_origMeshCollisionFn);
            return fn(m, d, con, g1, g2, margin);
        }
        return 0;
    };

    if (!host || !host->m_extPairFilter || !host->m_extNarrowPhase || !m || !d)
        return fallback();

    const int b1 = m->geom_bodyid[g1];
    const int b2 = m->geom_bodyid[g2];

    // 不归外部库接管的 body 对 → 回退到 MuJoCo 原始 mesh 碰撞。
    if (!host->m_extPairFilter(b1, b2))
        return fallback();

    // 去重：被接管的 body 对只在代表 mesh geom 对上计算一次，其余几何对返回
    // 0 个接触（已被代表对覆盖），不再回退到默认碰撞。
    if (g1 != firstMeshGeomOfBody(m, b1) || g2 != firstMeshGeomOfBody(m, b2))
        return 0;

    ExternalContactPoint buf[mjMAXCONPAIR];
    const int produced = host->m_extNarrowPhase(
        b1, d->xpos + 3 * b1, d->xmat + 9 * b1,
        b2, d->xpos + 3 * b2, d->xmat + 9 * b2,
        buf, mjMAXCONPAIR);

    int written = 0;
    for (int i = 0; i < produced && written < mjMAXCONPAIR; ++i) {
        // 只注入穿透 / 在 margin 内的接触；分离接触交给求解器无意义。
        if (buf[i].dist >= margin) continue;

        mjPreContact& c = con[written];
        // 近相位碰撞函数只需填 dist / pos / normal / tangent；friction / solref /
        // solimp / dim / geom / frame 等由 MuJoCo 的 mj_collideGeoms 在返回后补全。
        c.dist   = buf[i].dist;
        c.pos[0] = buf[i].pos[0];
        c.pos[1] = buf[i].pos[1];
        c.pos[2] = buf[i].pos[2];

        // 构造正交接触帧：row0 = 法向（geom[0]→geom[1]），row1/row2 = 切向。
        mjtNum nrm[3] = { buf[i].normal[0], buf[i].normal[1], buf[i].normal[2] };
        if (mju_normalize3(nrm) < mjMINVAL) continue; // 退化法向，丢弃

        mjtNum ref[3] = { 1, 0, 0 };
        if (std::fabs(nrm[0]) > 0.9) { ref[0] = 0; ref[1] = 1; ref[2] = 0; }
        const mjtNum dot = nrm[0]*ref[0] + nrm[1]*ref[1] + nrm[2]*ref[2];
        mjtNum t1[3] = { ref[0] - dot*nrm[0], ref[1] - dot*nrm[1], ref[2] - dot*nrm[2] };
        mju_normalize3(t1);

        // 3.9+ 的窄相位接口只交回 normal / tangent；第三行 frame[6..8]
        // 由 MuJoCo 的 mj_setContact 根据两者算出。
        c.normal[0]  = nrm[0]; c.normal[1]  = nrm[1]; c.normal[2]  = nrm[2];
        c.tangent[0] = t1[0];  c.tangent[1] = t1[1];  c.tangent[2] = t1[2];
        ++written;
    }
    return written;
}

void MujocoQuickItem::setExternalNarrowPhase(ExternalPairFilter filter,
                                             ExternalNarrowPhaseFn provider)
{
    auto apply = [&]() {
        if (filter && provider) {
            m_extPairFilter  = std::move(filter);
            m_extNarrowPhase = std::move(provider);
            std::lock_guard<std::mutex> lk(s_narrowPhaseMutex);
            // 注册本实例（去重）。
            if (std::find(s_narrowPhaseHosts.begin(), s_narrowPhaseHosts.end(), this)
                    == s_narrowPhaseHosts.end()) {
                s_narrowPhaseHosts.push_back(this);
            }
            // 第一个安装者负责 patch 全局表（只 patch 一次）。
            if (!s_origMeshCollisionFn) {
                s_origMeshCollisionFn =
                    reinterpret_cast<void*>(mjCOLLISIONFUNC[mjGEOM_MESH][mjGEOM_MESH]);
                mjCOLLISIONFUNC[mjGEOM_MESH][mjGEOM_MESH] =
                    reinterpret_cast<mjfCollision>(&MujocoQuickItem::externalMeshCollisionThunk);
            }
        } else {
            // 卸载：从注册表移除本实例；最后一个卸载者恢复原始 mesh 碰撞函数。
            m_extPairFilter  = nullptr;
            m_extNarrowPhase = nullptr;
            std::lock_guard<std::mutex> lk(s_narrowPhaseMutex);
            s_narrowPhaseHosts.erase(
                std::remove(s_narrowPhaseHosts.begin(), s_narrowPhaseHosts.end(), this),
                s_narrowPhaseHosts.end());
            if (s_narrowPhaseHosts.empty() && s_origMeshCollisionFn) {
                mjCOLLISIONFUNC[mjGEOM_MESH][mjGEOM_MESH] =
                    reinterpret_cast<mjfCollision>(s_origMeshCollisionFn);
                s_origMeshCollisionFn = nullptr;
            }
        }
    };

    // 安装/卸载必须与本实例物理线程串行：在 sim.mtx 锁内换入/换出。
    if (m_sim) {
        std::unique_lock<std::recursive_mutex> lk(m_sim->mtx);
        apply();
    } else {
        apply();
    }
}

bool MujocoQuickItem::externalNarrowPhaseInstalled() const
{
    std::lock_guard<std::mutex> lk(s_narrowPhaseMutex);
    return std::find(s_narrowPhaseHosts.begin(), s_narrowPhaseHosts.end(), this)
               != s_narrowPhaseHosts.end()
        && static_cast<bool>(m_extPairFilter)
        && static_cast<bool>(m_extNarrowPhase);
}


// 接触快照的公共实现：名字解析由 nameOf(objType, id) 提供。无缓存版本每次
// QString::fromUtf8（用于 setJointsAndDetect 这类偶发调用）；onFrameRendered 走
// buildContactSnapshotLocked()，名字从 ModelNameCache 取，不再每帧分配。
template <typename NameFn>
static QList<ContactInfo> buildContactSnapshotImpl(mjModel* m, mjData* d, NameFn nameOf)
{
    QList<ContactInfo> result;
    if (!m || !d || d->ncon <= 0) return result;
    result.reserve(d->ncon);

    for (int i = 0; i < d->ncon; ++i) {
        const mjContact& c = d->contact[i];
        ContactInfo info;
        info.geom0Id = c.geom[0];
        info.geom1Id = c.geom[1];
        info.body0Id = (c.geom[0] >= 0) ? m->geom_bodyid[c.geom[0]] : -1;
        info.body1Id = (c.geom[1] >= 0) ? m->geom_bodyid[c.geom[1]] : -1;
        info.geom0Name = nameOf(mjOBJ_GEOM, c.geom[0]);
        info.geom1Name = nameOf(mjOBJ_GEOM, c.geom[1]);
        info.body0Name = nameOf(mjOBJ_BODY, info.body0Id);
        info.body1Name = nameOf(mjOBJ_BODY, info.body1Id);
        info.dist        = static_cast<double>(c.dist);
        info.active      = (c.exclude == 0) && (c.efc_address >= 0);
        info.penetrating = (c.dist < 0);
        // 法向接触力（mj_contactForce 返回 6D 质心力，force[0] 为法向分量）
        mjtNum force[6] = {};
        mj_contactForce(m, d, i, force);
        info.normalForce = static_cast<double>(force[0]);
        info.position = QVector3D(static_cast<float>(c.pos[0]),
                                  static_cast<float>(c.pos[1]),
                                  static_cast<float>(c.pos[2]));
        // 接触帧首行为接触法向（row-major，3x3）
        info.normal = QVector3D(static_cast<float>(c.frame[0]),
                                static_cast<float>(c.frame[1]),
                                static_cast<float>(c.frame[2]));
        result.append(std::move(info));
    }
    return result;
}

static QList<ContactInfo> buildContactSnapshot(mjModel* m, mjData* d)
{
    auto nameOf = [m](int objType, int id) -> QString {
        if (id < 0) return QString();
        const char* n = mj_id2name(m, objType, id);
        return (n && n[0] != '\0') ? QString::fromUtf8(n)
                                   : QStringLiteral("#%1").arg(id);
    };
    return buildContactSnapshotImpl(m, d, nameOf);
}

QList<ContactInfo> MujocoQuickItem::buildContactSnapshotLocked(mjModel* m, mjData* d) const
{
    ensureNameCacheLocked(m);
    auto nameOf = [this, m](int objType, int id) -> QString {
        switch (objType) {
        case mjOBJ_GEOM: return cachedGeomNameLocked(m, id);
        case mjOBJ_BODY: return cachedBodyNameLocked(m, id);
        default:         return QString();
        }
    };
    return buildContactSnapshotImpl(m, d, nameOf);
}

static bool sameContactInfo(const ContactInfo& lhs, const ContactInfo& rhs)
{
    return lhs.geom0Id == rhs.geom0Id
        && lhs.geom1Id == rhs.geom1Id
        && lhs.body0Id == rhs.body0Id
        && lhs.body1Id == rhs.body1Id
        && lhs.geom0Name == rhs.geom0Name
        && lhs.geom1Name == rhs.geom1Name
        && lhs.body0Name == rhs.body0Name
        && lhs.body1Name == rhs.body1Name
        && lhs.dist == rhs.dist
        && lhs.active == rhs.active
        && lhs.penetrating == rhs.penetrating
        && lhs.normalForce == rhs.normalForce
        && lhs.position == rhs.position
        && lhs.normal == rhs.normal;
}

static bool sameContactSnapshot(const QList<ContactInfo>& lhs, const QList<ContactInfo>& rhs)
{
    if (lhs.size() != rhs.size()) return false;
    for (int i = 0; i < lhs.size(); ++i) {
        if (!sameContactInfo(lhs.at(i), rhs.at(i))) return false;
    }
    return true;
}

int MujocoQuickItem::jointCount() const
{
    int count = 0;
    withSimulation([&](const mjModel* m, mjData*) {
        count = static_cast<int>(m->njnt);
    });
    return count;
}

JointInfo MujocoQuickItem::jointInfo(int index) const
{
    JointInfo result;
    withSimulation([&](const mjModel* m, mjData*) {
        if (!isValidIndex(index, static_cast<int>(m->njnt))) return;
        int type = m->jnt_type[index];
        const char* rawName = mj_id2name(m, mjOBJ_JOINT, index);
        result.name      = rawName ? QString::fromUtf8(rawName)
                                   : QStringLiteral("joint_%1").arg(index);
        result.type      = type;
        result.typeName  = QString::fromLatin1(kJntTypeName[type]);
        result.qposDim   = kJntQposDim[type];
        result.limited   = (m->jnt_limited[index] != 0);
        result.rangeMin  = result.limited ? m->jnt_range[2 * index]     : 0.0;
        result.rangeMax  = result.limited ? m->jnt_range[2 * index + 1] : 0.0;
        result.stiffness = m->jnt_stiffness[index];
        result.qposadr   = m->jnt_qposadr[index];
    });
    return result;
}

int MujocoQuickItem::jointIndexByName(const QString& name) const
{
    int idx = -1;
    withSimulation([&](const mjModel* m, mjData*) {
        const int id = mj_name2id(m, mjOBJ_JOINT, name.toUtf8().constData());
        idx = (id >= 0 && id < static_cast<int>(m->njnt)) ? id : -1;
    });
    return idx;
}

QVariantList MujocoQuickItem::jointPosition(int index) const
{
    QVariantList result;
    withSimulation([&](const mjModel* m, mjData* d) {
        if (!isValidIndex(index, static_cast<int>(m->njnt))) return;
        int dim = kJntQposDim[m->jnt_type[index]];
        int adr = m->jnt_qposadr[index];
        for (int k = 0; k < dim; ++k)
            result.append(d->qpos[adr + k]);
    });
    return result;
}

bool MujocoQuickItem::setJointPosition(int index, const QVariantList& values)
{
    bool applied = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        if (!sim.m_ || !sim.d_) return;
        if (!isValidIndex(index, static_cast<int>(sim.m_->njnt))) return;
        int dim = kJntQposDim[sim.m_->jnt_type[index]];
        if (values.size() != dim) return;
        int adr = sim.m_->jnt_qposadr[index];
        for (int k = 0; k < dim; ++k)
            sim.qpos_[adr + k] = values[k].toDouble();
        applied = true;
    });
    return applied;
}

bool MujocoQuickItem::setJointValue(int index, double value)
{
    bool applied = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        if (!sim.m_ || !sim.d_) return;
        if (!isValidIndex(index, static_cast<int>(sim.m_->njnt))) return;
        int type = sim.m_->jnt_type[index];
        if (type != mjJNT_SLIDE && type != mjJNT_HINGE) return;
        sim.qpos_[sim.m_->jnt_qposadr[index]] = value;
        applied = true;
    });
    return applied;
}

bool MujocoQuickItem::setJointValueByName(const QString& name, double value)
{
    bool applied = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        if (!sim.m_ || !sim.d_) return;
        const int id = mj_name2id(sim.m_, mjOBJ_JOINT, name.toUtf8().constData());
        if (!isValidIndex(id, static_cast<int>(sim.m_->njnt))) return;
        int type = sim.m_->jnt_type[id];
        if (type != mjJNT_SLIDE && type != mjJNT_HINGE) return;
        sim.qpos_[sim.m_->jnt_qposadr[id]] = value;
        applied = true;
    });
    return applied;
}

bool MujocoQuickItem::setJointValueByNameSync(const QString& name, double value)
{
    bool applied = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        if (!sim.m_ || !sim.d_) return;
        const int id = mj_name2id(sim.m_, mjOBJ_JOINT, name.toUtf8().constData());
        if (!isValidIndex(id, static_cast<int>(sim.m_->njnt))) return;
        const int type = sim.m_->jnt_type[id];
        if (type != mjJNT_SLIDE && type != mjJNT_HINGE) return;
        setHingeJointValue(sim.m_, sim.d_, sim.qpos_, sim.qpos_prev_, id, value);
        mj_forward(sim.m_, sim.d_);
        markUiRefresh(sim);
        applied = true;
    });
    return applied;
}

bool MujocoQuickItem::setJointAnchorPos(int index, const QVector3D& pos)
{
    bool applied = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        if (!sim.m_ || !sim.d_) return;
        if (!isValidIndex(index, static_cast<int>(sim.m_->njnt))) return;
        int type = sim.m_->jnt_type[index];
        if (type == mjJNT_FREE) return;  // free joint pos 无意义
        mjtNum* jpos = sim.m_->jnt_pos + 3 * index;
        jpos[0] = static_cast<mjtNum>(pos.x());
        jpos[1] = static_cast<mjtNum>(pos.y());
        jpos[2] = static_cast<mjtNum>(pos.z());
        mj_forward(sim.m_, sim.d_);
        markUiRefresh(sim);
        applied = true;
    });
    return applied;
}

bool MujocoQuickItem::setJointAxis(int index, const QVector3D& axis)
{
    QVector3D n = axis.normalized();
    bool applied = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        if (!sim.m_ || !sim.d_) return;
        if (!isValidIndex(index, static_cast<int>(sim.m_->njnt))) return;
        int type = sim.m_->jnt_type[index];
        if (type != mjJNT_SLIDE && type != mjJNT_HINGE) return;  // free/ball 没有 axis
        mjtNum* jaxis = sim.m_->jnt_axis + 3 * index;
        jaxis[0] = static_cast<mjtNum>(n.x());
        jaxis[1] = static_cast<mjtNum>(n.y());
        jaxis[2] = static_cast<mjtNum>(n.z());
        mj_forward(sim.m_, sim.d_);
        markUiRefresh(sim);
        applied = true;
    });
    return applied;
}

QVariantList MujocoQuickItem::joints() const
{
    QVariantList result;
    withSimulation([&](const mjModel* m, mjData* d) {
        result.reserve(static_cast<int>(m->nq));
        for (int i = 0; i < static_cast<int>(m->nq); ++i)
            result.append(d->qpos[i]);
    });
    return result;
}

bool MujocoQuickItem::setJoints(const QVariantList& values)
{
    bool applied = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        if (!sim.m_ || !sim.d_) return;
        const int nq = static_cast<int>(sim.m_->nq);
        // 允许只传入部分关节值：只写入前 count 个 qpos，其余保持当前值不变。
        const int count = qMin(static_cast<int>(values.size()), nq);
        if (count <= 0) return;
        for (int i = 0; i < count; ++i)
            sim.qpos_[i] = values[i].toDouble();
        sim.pending_.ui_update_simulation = true;
        applied = true;
    });
    return applied;
}

QVariantList MujocoQuickItem::setJointsAndDetect(const QVariantMap& values)
{
    QVariantList result;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        if (!sim.m_ || !sim.d_) return;
        if (values.isEmpty()) return;
        bool anyWritten = false;
        for (auto it = values.cbegin(); it != values.cend(); ++it) {
            const int id = mj_name2id(sim.m_, mjOBJ_JOINT,
                                      it.key().toUtf8().constData());
            if (!isValidIndex(id, static_cast<int>(sim.m_->njnt))) continue;
            const int type = sim.m_->jnt_type[id];
            const int adr  = sim.m_->jnt_qposadr[id];
            const int dim  = kJntQposDim[type];
            if (dim == 1) {
                // hinge / slide：接受单个数值
                bool ok = false;
                const double v = it.value().toDouble(&ok);
                if (!ok) continue;
                sim.qpos_[adr] = v;
                sim.d_->qpos[adr] = v;
                anyWritten = true;
            } else {
                // ball (dim=4) / free (dim=7)：接受 QVariantList
                const QVariantList sub = it.value().toList();
                if (sub.size() != dim) continue;
                for (int k = 0; k < dim; ++k) {
                    const double v = sub[k].toDouble();
                    sim.qpos_[adr + k] = v;
                    sim.d_->qpos[adr + k] = v;
                }
                anyWritten = true;
            }
        }
        if (!anyWritten) return;
        mj_forward(sim.m_, sim.d_);
        QList<ContactInfo> contacts = buildContactSnapshot(sim.m_, sim.d_);
        result.reserve(contacts.size());
        for (const auto& c : contacts)
            result.append(QVariant::fromValue(c));
        QMetaObject::invokeMethod(this, [this, contacts = std::move(contacts)] {
            if (!sameContactSnapshot(m_contactSnapshot, contacts)) {
                m_contactSnapshot = contacts;
                emit contactsChanged();
            }
        }, Qt::QueuedConnection);
        sim.pending_.ui_update_simulation = true;
    });
    return result;
}

QVariantList MujocoQuickItem::setJointsAndDetect(const QVariantList& values)
{
    QVariantList result;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        if (!sim.m_ || !sim.d_) return;
        const int nq = static_cast<int>(sim.m_->nq);
        // 允许只传入部分关节值：只写入前 count 个 qpos，其余保持当前值不变。
        const int count = qMin(static_cast<int>(values.size()), nq);
        if (count <= 0) return;
        // 写入 qpos_ 和 d->qpos，确保 mj_forward 读取最新值
        for (int i = 0; i < count; ++i) {
            sim.qpos_[i] = values[i].toDouble();
            sim.d_->qpos[i] = sim.qpos_[i];
        }
        // 同步执行前向运动学：更新所有 body 世界位姿 + 碰撞检测
        mj_forward(sim.m_, sim.d_);
        // 构建接触快照
        QList<ContactInfo> contacts = buildContactSnapshot(sim.m_, sim.d_);
        result.reserve(contacts.size());
        for (const auto& c : contacts)
            result.append(QVariant::fromValue(c));
        // 异步推送快照到 GUI 线程，保持 contactCount()/contacts() 一致
        QMetaObject::invokeMethod(this, [this, contacts = std::move(contacts)] {
            if (!sameContactSnapshot(m_contactSnapshot, contacts)) {
                m_contactSnapshot = contacts;
                emit contactsChanged();
            }
        }, Qt::QueuedConnection);
        sim.pending_.ui_update_simulation = true;
    });
    return result;
}

// ---------------------------------------------------------------------------
// 驱动器控制接口
// ---------------------------------------------------------------------------

// 把 mjtTrn / mjtGain / mjtBias 转为可读字符串（下标必须与 mjtype.h 的枚举值一致）
static const char* const kTrnTypeName[]  = {"joint", "jointInParent", "sliderCrank", "tendon", "site", "body",
                                            "orientation"};
static const char* const kGainTypeName[] = {"fixed", "affine", "muscle", "dcmotor", "so3", "pid", "user"};
static const char* const kBiasTypeName[] = {"none", "affine", "muscle", "dcmotor", "so3", "user"};

int MujocoQuickItem::actuatorCount() const
{
    int count = 0;
    withSimulation([&](const mjModel* m, mjData*) {
        // 注意是 **执行器个数**（nactuator），不是控制分量数（nu）；
        // 多输入执行器（pid/orientation）存在时两者不相等，
        // 平铺控制向量的长度请用 controlCount()。
        count = static_cast<int>(m->nactuator);
    });
    return count;
}

int MujocoQuickItem::controlCount() const
{
    int count = 0;
    withSimulation([&](const mjModel* m, mjData*) {
        count = static_cast<int>(m->nu);
    });
    return count;
}

int MujocoQuickItem::actuatorControlCount(int index) const
{
    int count = 0;
    withSimulation([&](const mjModel* m, mjData*) {
        count = actuatorCtrlNum(m, index);
    });
    return count;
}

QStringList MujocoQuickItem::actuatorInputNames(int index) const
{
    QStringList names;
    withSimulation([&](const mjModel* m, mjData*) {
        const int n = actuatorCtrlNum(m, index);
        for (int i = 0; i < n; ++i) {
            const char* nm = mj_actuatorInputName(m, index, i);
            names << (nm ? QString::fromUtf8(nm) : QStringLiteral("#%1").arg(i));
        }
    });
    return names;
}

ActuatorInfo MujocoQuickItem::actuatorInfo(int index) const
{
    ActuatorInfo result;
    withSimulation([&](const mjModel* m, mjData*) {
        if (!isValidIndex(index, static_cast<int>(m->nactuator))) return;

        const char* rawName = mj_id2name(m, mjOBJ_ACTUATOR, index);
        result.name = rawName ? QString::fromUtf8(rawName)
                              : QStringLiteral("actuator_%1").arg(index);

        const int trn = m->actuator_trntype[index];
        result.trnType = trn;
        result.trnTypeName = (trn >= 0 && trn < static_cast<int>(std::size(kTrnTypeName)))
                                 ? QString::fromLatin1(kTrnTypeName[trn])
                                 : QStringLiteral("unknown");

        const int gn = m->actuator_gaintype[index];
        result.gainType = gn;
        result.gainTypeName = (gn >= 0 && gn < static_cast<int>(std::size(kGainTypeName)))
                                  ? QString::fromLatin1(kGainTypeName[gn])
                                  : QStringLiteral("unknown");

        const int bs = m->actuator_biastype[index];
        result.biasType = bs;
        result.biasTypeName = (bs >= 0 && bs < static_cast<int>(std::size(kBiasTypeName)))
                                  ? QString::fromLatin1(kBiasTypeName[bs])
                                  : QStringLiteral("unknown");

        // ctrlrange 是 **按控制分量** 存的（nu x 2）；多输入执行器所有分量共享同一
        // 区间，所以取第一个分量的即可。
        const int ctrlAdr = actuatorCtrlAddr(m, index);
        result.ctrlCount  = actuatorCtrlNum(m, index);
        result.ctrlMin  = m->actuator_ctrlrange[2 * ctrlAdr];
        result.ctrlMax  = m->actuator_ctrlrange[2 * ctrlAdr + 1];
        result.forceMin = m->actuator_forcerange[2 * index];
        result.forceMax = m->actuator_forcerange[2 * index + 1];
        // gear 是按力输出编号（nout）存的，多输出执行器要用 outadr 定位
        result.gear     = m->actuator_gear[6 * actuatorOutAddr(m, index)];

        for (int i = 0; i < result.ctrlCount; ++i) {
            const char* nm = mj_actuatorInputName(m, index, i);
            result.inputNames << (nm ? QString::fromUtf8(nm) : QStringLiteral("#%1").arg(i));
        }

        // 提取关联 joint（通过 transmission 的第一个 id）
        const int jntId = m->actuator_trnid[2 * index];
        if (jntId >= 0 && jntId < m->njnt) {
            result.jointId = jntId;
            const char* jntName = mj_id2name(m, mjOBJ_JOINT, jntId);
            result.jointName = jntName ? QString::fromUtf8(jntName)
                                       : QStringLiteral("joint_%1").arg(jntId);
        }
    });
    return result;
}

int MujocoQuickItem::actuatorIndex(const QString& name) const
{
    int idx = -1;
    withSimulation([&](const mjModel* m, mjData*) {
        const int id = mj_name2id(m, mjOBJ_ACTUATOR, name.toUtf8().constData());
        idx = (id >= 0 && id < static_cast<int>(m->nactuator)) ? id : -1;
    });
    return idx;
}

double MujocoQuickItem::control(int index) const
{
    double val = std::numeric_limits<double>::quiet_NaN();
    withSimulation([&](const mjModel* m, mjData* d) {
        // index 是 **执行器 id**；多输入执行器没有单一控制值，返回 NaN。
        // 多值场景请用 controlVector()。
        if (actuatorCtrlNum(m, index) != 1) return;
        val = d->ctrl[actuatorCtrlAddr(m, index)];
    });
    return val;
}

QVariantList MujocoQuickItem::controlVector(int index) const
{
    QVariantList result;
    withSimulation([&](const mjModel* m, mjData* d) {
        const int n = actuatorCtrlNum(m, index);
        if (n <= 0) return;
        const int adr = actuatorCtrlAddr(m, index);
        result.reserve(n);
        for (int i = 0; i < n; ++i)
            result.append(d->ctrl[adr + i]);
    });
    return result;
}

// 平铺写入：ctrlIndex 是 mjModel::nu 下标（与 d->ctrl 一一对应）。
// 在 sim.mtx 锁内把控制值同时写入 staging(ctrl_)、物理数据(d_->ctrl) 与已应用值
// (ctrl_prev_)，让值在下一个 mj_step 立即生效，而不是攒在 ctrl_ 里等下一帧
// RenderLoop 的 Sync() 按渲染帧(约60Hz)批量写回——否则 50Hz 的关节指令与渲染帧
// 相位偶合时会"两帧一起跳"，物理端直线中段冒出随机突起。
static inline bool applyControlAtCtrlIndex(mujoco::Simulate& sim, int ctrlIndex, double value)
{
    if (!sim.m_ || ctrlIndex < 0 || ctrlIndex >= static_cast<int>(sim.m_->nu))
        return false;
    // 防御：mj_recompile / 换模型后 staging 可能还是旧尺寸（nu 变大），补齐再写，
    // 避免越界写 sim.ctrl_ / sim.ctrl_prev_。正常路径下这里是 no-op。
    const size_t nu = static_cast<size_t>(sim.m_->nu);
    if (sim.ctrl_.size() < nu)      sim.ctrl_.resize(nu);
    if (sim.ctrl_prev_.size() < nu) sim.ctrl_prev_.resize(nu);
    sim.ctrl_[ctrlIndex] = value;
    if (sim.d_)
        sim.d_->ctrl[ctrlIndex] = value;
    sim.ctrl_prev_[ctrlIndex] = value;
    sim.pending_.ui_update_simulation = true;
    return true;
}

// 按 **执行器** 写入单个控制值。仅对单输入执行器（ctrlnum == 1）有效；多输入
// 执行器（pid/orientation/dcmotor 等）会被拒绝并打印一次警告——静默地只写第一个
// 分量会造成难以察觉的错位（位置设对了、速度设定值却是脏值），宁可显式失败。
static inline bool applyActuatorControl(mujoco::Simulate& sim, int actuatorId, double value)
{
    const int n = actuatorCtrlNum(sim.m_, actuatorId);
    if (n != 1) {
        if (n > 1) {
            static QStringList warned;
            const char* raw = mj_id2name(sim.m_, mjOBJ_ACTUATOR, actuatorId);
            const QString key = raw ? QString::fromUtf8(raw)
                                    : QString::number(actuatorId);
            if (!warned.contains(key)) {
                warned << key;
                qWarning().noquote()
                    << "MujocoQuickItem: 执行器" << key << "是多输入执行器(ctrlnum =" << n
                    << ")，setControl/control 无效，请改用 setControlVector/controlVector";
            }
        }
        return false;
    }
    return applyControlAtCtrlIndex(sim, actuatorCtrlAddr(sim.m_, actuatorId), value);
}

bool MujocoQuickItem::setControl(int index, double value)
{
    bool applied = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        if (!sim.m_ || !sim.d_) return;
        applied = applyActuatorControl(sim, index, value);
    });
    return applied;
}

bool MujocoQuickItem::setControlByName(const QString& name, double value)
{
    bool applied = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        if (!sim.m_ || !sim.d_) return;
        const int id = mj_name2id(sim.m_, mjOBJ_ACTUATOR, name.toUtf8().constData());
        applied = applyActuatorControl(sim, id, value);
    });
    return applied;
}

bool MujocoQuickItem::setControlVector(int index, const QVariantList& values)
{
    bool applied = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        if (!sim.m_ || !sim.d_) return;
        const int n = actuatorCtrlNum(sim.m_, index);
        if (n <= 0 || values.size() != n) return;
        const int adr = actuatorCtrlAddr(sim.m_, index);
        for (int i = 0; i < n; ++i)
            applyControlAtCtrlIndex(sim, adr + i, values[i].toDouble());
        applied = true;
    });
    return applied;
}

QVariantList MujocoQuickItem::controls() const
{
    QVariantList result;
    withSimulation([&](const mjModel* m, mjData* d) {
        // 平铺控制向量：长度 = nu = controlCount()（多输入执行器的分量连续排列）。
        result.reserve(static_cast<int>(m->nu));
        for (int i = 0; i < static_cast<int>(m->nu); ++i)
            result.append(d->ctrl[i]);
    });
    return result;
}

bool MujocoQuickItem::setControls(const QVariantList& values)
{
    bool applied = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        if (!sim.m_ || !sim.d_) return;
        // 平铺控制向量：长度须等于 nu = controlCount()（不是 actuatorCount()）。
        const int nu = static_cast<int>(sim.m_->nu);
        if (values.size() != nu) return;
        for (int i = 0; i < nu; ++i)
            applyControlAtCtrlIndex(sim, i, values[i].toDouble());
        applied = true;
    });
    return applied;
}

// ---------------------------------------------------------------------------
// 碰撞检测查询
// ---------------------------------------------------------------------------

int MujocoQuickItem::contactCount() const
{
    return m_contactSnapshot.size();
}

ContactInfo MujocoQuickItem::contact(int index) const
{
    if (index < 0 || index >= m_contactSnapshot.size()) return ContactInfo{};
    return m_contactSnapshot.at(index);
}

QVariantList MujocoQuickItem::contacts() const
{
    QVariantList result;
    result.reserve(m_contactSnapshot.size());
    for (const ContactInfo& c : m_contactSnapshot)
        result.append(QVariant::fromValue(c));
    return result;
}

bool MujocoQuickItem::setControlNoise(double scale, double rate) {
    bool applied = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        sim.ctrl_noise_std = scale;
        sim.ctrl_noise_rate = rate;
        sim.pending_.ui_update_simulation = true;
        applied = true;
    });
    return applied;
}

bool MujocoQuickItem::setRealTimeSpeedIndex(int index) {
    bool applied = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        const int count = int(sizeof(mujoco::Simulate::percentRealTime) /
                              sizeof(mujoco::Simulate::percentRealTime[0]));
        if (sim.is_passive_ || !isValidIndex(index, count)) return;
        sim.real_time_index = index;
        sim.speed_changed = true;
        applied = true;
    });
    return applied;
}

bool MujocoQuickItem::speedUpSimulation() {
    bool applied = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        if (sim.is_passive_ || sim.real_time_index <= 0) return;
        sim.real_time_index--;
        sim.speed_changed = true;
        applied = true;
    });
    return applied;
}

bool MujocoQuickItem::slowDownSimulation() {
    bool applied = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        const int count = int(sizeof(mujoco::Simulate::percentRealTime) /
                              sizeof(mujoco::Simulate::percentRealTime[0]));
        if (sim.is_passive_ || sim.real_time_index >= count - 1) return;
        sim.real_time_index++;
        sim.speed_changed = true;
        applied = true;
    });
    return applied;
}

bool MujocoQuickItem::setFreeCamera() {
    bool applied = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        sim.cam.type = mjCAMERA_FREE;
        sim.camera = 0;
        sim.pending_.ui_update_rendering = true;
        applied = true;
    });
    return applied;
}

CameraState MujocoQuickItem::cameraState() {
    CameraState s;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        s.type         = sim.cam.type;
        s.fixedcamid   = sim.cam.fixedcamid;
        s.trackbodyid  = sim.cam.trackbodyid;
        s.lookat       = QVector3D(float(sim.cam.lookat[0]),
                                   float(sim.cam.lookat[1]),
                                   float(sim.cam.lookat[2]));
        s.distance     = sim.cam.distance;
        s.azimuth      = sim.cam.azimuth;
        s.elevation    = sim.cam.elevation;
        s.orthographic = (sim.cam.orthographic != 0);
    });
    return s;
}

bool MujocoQuickItem::setCameraState(const CameraState& state) {
    if (!m_sim) return false;

    const int duration = m_cameraTransitionDuration.load();

    if (duration <= 0) {
        // 无过渡：立即跳转（原有行为）
        bool applied = false;
        bool orthoChanged = false;
        withSimulateLocked([&](mujoco::Simulate& sim) {
            const int oldOrtho = sim.cam.orthographic;
            sim.cam.type          = state.type;
            sim.cam.fixedcamid    = state.fixedcamid;
            sim.cam.trackbodyid   = state.trackbodyid;
            sim.cam.lookat[0]     = state.lookat.x();
            sim.cam.lookat[1]     = state.lookat.y();
            sim.cam.lookat[2]     = state.lookat.z();
            sim.cam.distance      = state.distance;
            sim.cam.azimuth       = state.azimuth;
            sim.cam.elevation     = state.elevation;
            sim.cam.orthographic  = state.orthographic ? 1 : 0;
            if (state.type == mjCAMERA_FIXED) {
                sim.camera = state.fixedcamid + 2;
            } else if (state.type == mjCAMERA_TRACKING) {
                sim.camera = 1;
            } else {
                sim.camera = 0;
            }
            sim.pending_.ui_update_rendering = true;
            orthoChanged = (oldOrtho != sim.cam.orthographic);
            applied = true;
        });
        if (orthoChanged) emit orthographicCameraChanged();
        return applied;
    }

    // 有过渡：捕获当前相机状态作为起点，后续由 onFrameRendered 驱动插值
    bool applied = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        // 捕获起点（当前 sim.cam）
        m_camTransition.start.type         = sim.cam.type;
        m_camTransition.start.fixedcamid   = sim.cam.fixedcamid;
        m_camTransition.start.trackbodyid  = sim.cam.trackbodyid;
        m_camTransition.start.lookat       = QVector3D(float(sim.cam.lookat[0]),
                                                        float(sim.cam.lookat[1]),
                                                        float(sim.cam.lookat[2]));
        m_camTransition.start.distance     = sim.cam.distance;
        m_camTransition.start.azimuth      = sim.cam.azimuth;
        m_camTransition.start.elevation    = sim.cam.elevation;
        m_camTransition.start.orthographic = (sim.cam.orthographic != 0);

        m_camTransition.target      = state;
        m_camTransition.startTime   = std::chrono::steady_clock::now();
        m_camTransition.durationMs  = duration;
        m_camTransition.active      = true;

        // 离散字段立即生效（不参与插值）
        sim.cam.type         = state.type;
        sim.cam.fixedcamid   = state.fixedcamid;
        sim.cam.trackbodyid  = state.trackbodyid;
        sim.cam.orthographic = state.orthographic ? 1 : 0;
        if (state.type == mjCAMERA_FIXED) {
            sim.camera = state.fixedcamid + 2;
        } else if (state.type == mjCAMERA_TRACKING) {
            sim.camera = 1;
        } else {
            sim.camera = 0;
        }
        sim.pending_.ui_update_rendering = true;
        applied = true;
    });
    return applied;
}

bool MujocoQuickItem::resetCameraToDefault() {
    // 取消任何活跃的相机过渡
    withSimulateLocked([&](mujoco::Simulate& sim) {
        m_camTransition.active = false;
    });

    bool applied = false;
    bool orthoChanged = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        const int oldOrtho = sim.cam.orthographic;
        mjv_defaultCamera(&sim.cam);
        sim.camera = 0;
        sim.pending_.ui_update_rendering = true;
        orthoChanged = (oldOrtho != sim.cam.orthographic);
        applied = true;
    });
    if (orthoChanged) emit orthographicCameraChanged();
    return applied;
}

void MujocoQuickItem::applyCameraTransitionLocked(mujoco::Simulate& sim) {
    if (!m_camTransition.active) return;

    auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - m_camTransition.startTime).count();

    float t = std::min(1.0f, float(elapsed) / float(m_camTransition.durationMs));
    const float et = easeInOutCubic(t);

    const auto& s = m_camTransition.start;
    const auto& g = m_camTransition.target;

    // 线性插值连续参数
    sim.cam.lookat[0] = s.lookat.x() + (g.lookat.x() - s.lookat.x()) * et;
    sim.cam.lookat[1] = s.lookat.y() + (g.lookat.y() - s.lookat.y()) * et;
    sim.cam.lookat[2] = s.lookat.z() + (g.lookat.z() - s.lookat.z()) * et;
    sim.cam.distance  = s.distance + (g.distance - s.distance) * et;
    sim.cam.azimuth   = s.azimuth + (g.azimuth - s.azimuth) * et;
    sim.cam.elevation = s.elevation + (g.elevation - s.elevation) * et;

    sim.pending_.ui_update_rendering = true;

    if (t >= 1.0f) {
        m_camTransition.active = false;
    }
}

void MujocoQuickItem::setCameraTransitionDuration(int ms) {
    if (ms < 0) ms = 0;
    if (m_cameraTransitionDuration.exchange(ms) == ms) return;
    emit cameraTransitionDurationChanged();
}

bool MujocoQuickItem::orthographicCamera() {
    bool ortho = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        const mjModel* m = sim.is_passive_ ? sim.m_passive_ : sim.m_;
        if (m) ortho = (m->vis.global.orthographic != 0);
    });
    return ortho;
}

bool MujocoQuickItem::setOrthographicCamera(bool orthographic) {
    bool applied = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        mjModel* m = sim.is_passive_ ? sim.m_passive_ : sim.m_;
        if (!m) return;
        const int val = orthographic ? 1 : 0;
        if (m->vis.global.orthographic == val) return;
        m->vis.global.orthographic = val;
        // 同步更新 cam.orthographic 以保持一致性（虽然 free/tracking 相机不读它，
        // 但固定相机路径会用到）
        sim.cam.orthographic = val;
        sim.pending_.ui_update_rendering = true;
        applied = true;
    });
    if (applied) emit orthographicCameraChanged();
    return applied;
}

bool MujocoQuickItem::setTrackingCamera(int bodyId) {
    bool applied = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        mjModel* model = sim.is_passive_ ? sim.m_passive_ : sim.m_;
        if (!model) return;
        int target = bodyId >= 0 ? bodyId : sim.pert.select;
        if (target <= 0 || target >= model->nbody) return;
        sim.cam.type = mjCAMERA_TRACKING;
        sim.cam.trackbodyid = target;
        sim.cam.fixedcamid = -1;
        sim.camera = 1;
        sim.pending_.ui_update_rendering = true;
        applied = true;
    });
    return applied;
}

bool MujocoQuickItem::setFixedCamera(int cameraIndex) {
    bool applied = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        if (!isValidIndex(cameraIndex, sim.ncam_)) return;
        sim.cam.type = mjCAMERA_FIXED;
        sim.cam.fixedcamid = cameraIndex;
        sim.camera = cameraIndex + 2;
        sim.pending_.ui_update_rendering = true;
        applied = true;
    });
    return applied;
}

bool MujocoQuickItem::cycleFixedCamera(int direction) {
    bool applied = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        if (sim.ncam_ <= 0 || direction == 0) return;
        int current = sim.cam.type == mjCAMERA_FIXED ? sim.cam.fixedcamid : -1;
        int next = current + (direction > 0 ? 1 : -1);
        if (next < 0) next = sim.ncam_ - 1;
        if (next >= sim.ncam_) next = 0;
        sim.cam.type = mjCAMERA_FIXED;
        sim.cam.fixedcamid = next;
        sim.camera = next + 2;
        sim.pending_.ui_update_rendering = true;
        applied = true;
    });
    return applied;
}

bool MujocoQuickItem::alignView() {
    bool applied = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        if (!sim.m_) return;
        sim.pending_.align = true;
        applied = true;
    });
    return applied;
}

bool MujocoQuickItem::setFrameVisualization(int frame) {
    bool applied = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        if (!isValidIndex(frame, mjNFRAME)) return;
        sim.opt.frame = frame;
        sim.pending_.ui_update_rendering = true;
        applied = true;
    });
    return applied;
}

bool MujocoQuickItem::cycleFrameVisualization() {
    bool applied = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        sim.opt.frame = (sim.opt.frame + 1) % mjNFRAME;
        sim.pending_.ui_update_rendering = true;
        applied = true;
    });
    return applied;
}

bool MujocoQuickItem::setLabelVisualization(int label) {
    bool applied = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        if (!isValidIndex(label, mjNLABEL)) return;
        sim.opt.label = label;
        sim.pending_.ui_update_rendering = true;
        applied = true;
    });
    return applied;
}

// 将标签模式循环切换到下一种（超过 mjNLABEL 后回绕到 0）。
// 无需模型已加载，即使在加载前调用也会更新选项。
bool MujocoQuickItem::cycleLabelVisualization() {
    bool applied = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        sim.opt.label = (sim.opt.label + 1) % mjNLABEL;
        sim.pending_.ui_update_rendering = true;
        applied = true;
    });
    return applied;
}

bool MujocoQuickItem::setVisualizationFlag(int flag, bool enabled) {
    bool applied = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        if (!isValidIndex(flag, mjNVISFLAG)) return;
        sim.opt.flags[flag] = enabled;
        sim.pending_.ui_update_rendering = true;
        applied = true;
    });
    return applied;
}

bool MujocoQuickItem::setRenderingFlag(int flag, bool enabled) {
    bool applied = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        if (!isValidIndex(flag, mjNRNDFLAG)) return;
        sim.scn.flags[flag] = enabled;
        sim.pending_.ui_update_rendering = true;
        applied = true;
    });
    return applied;
}

bool MujocoQuickItem::setVisualGroupVisible(unsigned char* groups, int group, bool visible) {
    if (!groups || !isValidIndex(group, mjNGROUP)) return false;
    groups[group] = visible;
    return true;
}

bool MujocoQuickItem::setGeomGroupVisible(int group, bool visible) {
    bool applied = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        applied = setVisualGroupVisible(sim.opt.geomgroup, group, visible);
        if (applied) sim.pending_.ui_update_rendering = true;
    });
    return applied;
}

bool MujocoQuickItem::setSiteGroupVisible(int group, bool visible) {
    bool applied = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        applied = setVisualGroupVisible(sim.opt.sitegroup, group, visible);
        if (applied) sim.pending_.ui_update_rendering = true;
    });
    return applied;
}

bool MujocoQuickItem::setJointGroupVisible(int group, bool visible) {
    bool applied = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        applied = setVisualGroupVisible(sim.opt.jointgroup, group, visible);
        if (applied) sim.pending_.ui_update_rendering = true;
    });
    return applied;
}

bool MujocoQuickItem::setTendonGroupVisible(int group, bool visible) {
    bool applied = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        applied = setVisualGroupVisible(sim.opt.tendongroup, group, visible);
        if (applied) sim.pending_.ui_update_rendering = true;
    });
    return applied;
}

bool MujocoQuickItem::setActuatorGroupVisible(int group, bool visible) {
    bool applied = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        applied = setVisualGroupVisible(sim.opt.actuatorgroup, group, visible);
        if (applied) sim.pending_.ui_update_rendering = true;
    });
    return applied;
}

bool MujocoQuickItem::setFlexGroupVisible(int group, bool visible) {
    bool applied = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        applied = setVisualGroupVisible(sim.opt.flexgroup, group, visible);
        if (applied) sim.pending_.ui_update_rendering = true;
    });
    return applied;
}

bool MujocoQuickItem::setSkinGroupVisible(int group, bool visible) {
    bool applied = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        applied = setVisualGroupVisible(sim.opt.skingroup, group, visible);
        if (applied) sim.pending_.ui_update_rendering = true;
    });
    return applied;
}

bool MujocoQuickItem::setPhysicsDisableFlag(int disableBit, bool disabled) {
    bool applied = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        mjModel* model = sim.is_passive_ ? sim.m_passive_ : sim.m_;
        const int index = bitFlagIndex(disableBit, mjNDISABLE);
        if (!model || index < 0) return;
        sim.disable[index] = boolToInt(disabled);
        if (disabled) model->opt.disableflags |= disableBit;
        else model->opt.disableflags &= ~disableBit;
        sim.pending_.ui_update_physics = true;
        applied = true;
    });
    return applied;
}

bool MujocoQuickItem::setPhysicsEnableFlag(int enableBit, bool enabled) {
    bool applied = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        mjModel* model = sim.is_passive_ ? sim.m_passive_ : sim.m_;
        const int index = bitFlagIndex(enableBit, mjNENABLE);
        if (!model || index < 0) return;
        sim.enable[index] = boolToInt(enabled);
        if (enabled) model->opt.enableflags |= enableBit;
        else model->opt.enableflags &= ~enableBit;
        sim.pending_.ui_update_physics = true;
        applied = true;
    });
    return applied;
}

bool MujocoQuickItem::setActuatorGroupEnabled(int group, bool enabled) {
    bool applied = false;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        mjModel* model = sim.is_passive_ ? sim.m_passive_ : sim.m_;
        if (!model || !isValidIndex(group, mjNGROUP)) return;
        sim.enableactuator[group] = boolToInt(enabled);
        if (enabled) model->opt.disableactuator &= ~(1 << group);
        else model->opt.disableactuator |= (1 << group);
        sim.pending_.ui_update_physics = true;
        sim.pending_.ui_remake_ctrl = true;
        applied = true;
    });
    return applied;
}

void MujocoQuickItem::setHelpVisible(bool visible) {
    if (m_helpVisible.exchange(visible) == visible) return;
    withSimulateLocked([&](mujoco::Simulate& sim) { sim.help = boolToInt(visible); });
    emit helpVisibleChanged();
}

void MujocoQuickItem::setInfoVisible(bool visible) {
    if (m_infoVisible.exchange(visible) == visible) return;
    withSimulateLocked([&](mujoco::Simulate& sim) { sim.info = boolToInt(visible); });
    emit infoVisibleChanged();
}

void MujocoQuickItem::setProfilerVisible(bool visible) {
    if (m_profilerVisible.exchange(visible) == visible) return;
    withSimulateLocked([&](mujoco::Simulate& sim) { sim.profiler = boolToInt(visible); });
    emit profilerVisibleChanged();
}

void MujocoQuickItem::setSensorVisible(bool visible) {
    if (m_sensorVisible.exchange(visible) == visible) return;
    withSimulateLocked([&](mujoco::Simulate& sim) { sim.sensor = boolToInt(visible); });
    emit sensorVisibleChanged();
}

void MujocoQuickItem::setPauseUpdateEnabled(bool enabled) {
    if (m_pauseUpdateEnabled.exchange(enabled) == enabled) return;
    withSimulateLocked([&](mujoco::Simulate& sim) { sim.pause_update = boolToInt(enabled); });
    emit pauseUpdateEnabledChanged();
}

void MujocoQuickItem::setFullscreenRequested(bool enabled) {
    if (m_fullscreenRequested.exchange(enabled) == enabled) return;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        if (sim.fullscreen != boolToInt(enabled) && sim.platform_ui) {
            sim.platform_ui->ToggleFullscreen();
        }
        sim.fullscreen = boolToInt(enabled);
    });
    emit fullscreenRequestedChanged();
}

void MujocoQuickItem::setVSyncEnabled(bool enabled) {
    if (m_vSyncEnabled.exchange(enabled) == enabled) return;
    withSimulateLocked([&](mujoco::Simulate& sim) {
        sim.vsync = boolToInt(enabled);
        if (sim.platform_ui) sim.platform_ui->SetVSync(enabled);
    });
    emit vSyncEnabledChanged();
}

void MujocoQuickItem::setBusyWaitEnabled(bool enabled) {
    if (m_busyWaitEnabled.exchange(enabled) == enabled) return;
    withSimulateLocked([&](mujoco::Simulate& sim) { sim.busywait = boolToInt(enabled); });
    emit busyWaitEnabledChanged();
}

void MujocoQuickItem::setLeftUiVisible(bool visible) {
    if (m_leftUiVisible.exchange(visible) == visible) return;
    withSimulateLocked([&](mujoco::Simulate& sim) { sim.ui0_enable = boolToInt(visible); });
    emit leftUiVisibleChanged();
}

void MujocoQuickItem::setRightUiVisible(bool visible) {
    if (m_rightUiVisible.exchange(visible) == visible) return;
    withSimulateLocked([&](mujoco::Simulate& sim) { sim.ui1_enable = boolToInt(visible); });
    emit rightUiVisibleChanged();
}

void MujocoQuickItem::setStatusOverlayVisible(bool visible) {
    if (m_statusOverlayVisible.exchange(visible) == visible) return;
    withSimulateLocked([&](mujoco::Simulate& sim) { sim.status_overlay = boolToInt(visible); });
    emit statusOverlayVisibleChanged();
}

// 逐元素比较容器。**不要**用 QVector<double>::operator== / QStringList 的：
// MSVC + Qt5 下 qlist.h 的 op_eq_impl 会展开到 stdext::make_checked_array_iterator
// 而报 C2653/C3861（见开发笔记）—— QList<T> 的任何比较在这个环境都是雷，
// QStringList 也中招（走 QList<QString>::op_eq_impl），手写一圈最省事。
static bool sameDoubleList(const QVector<double>& a, const QVector<double>& b) {
    if (a.size() != b.size()) return false;
    for (int i = 0; i < a.size(); ++i)
        if (a.at(i) != b.at(i)) return false;
    return true;
}

static bool sameStringList(const QStringList& a, const QStringList& b) {
    if (a.size() != b.size()) return false;
    for (int i = 0; i < a.size(); ++i)
        if (a.at(i) != b.at(i)) return false;
    return true;
}

// ----------------------------------------------------------------- IMujocoHost
void MujocoQuickItem::onFrameRendered() {
    // 在 mujoco 渲染线程被调用，转发到 GUI 线程触发 update()
    const QString statusText = m_sim ? QString::fromUtf8(m_sim->status_overlay_text) : QString();

    // 在锁内采样当前帧接触信息（sim.mtx 是 recursive_mutex，渲染线程可能已持锁）
    QList<ContactInfo> contacts;
    bool simRunChanged = false;
    bool gizmoHidden = false;
    int  histScrub = m_historyScrubIndex;
    int  histCap   = m_historyCapacity;
    // TCP 坐标读数（锁内采样世界坐标 + 屏幕位置，随后在 GUI 线程格式化/发信号）
    QVector3D tcpWorld;
    bool      tcpValid = false;
    // 关节实时值（同样只做锁内采样，格式化留给 GUI 线程 → 单位切换能立刻生效）
    QStringList     jointNames;
    QVector<int>    jointTypes;
    QVector<double> jointValues;
    if (m_sim) {
        std::unique_lock<std::recursive_mutex> lk(m_sim->mtx);
        refreshSceneViewportCache();
        if (m_sim->m_ && m_sim->d_) {
            contacts = buildContactSnapshotLocked(m_sim->m_, m_sim->d_);
            sampleTrackedTrajectoriesLocked(m_sim->m_, m_sim->d_);
            // 拖动示教 gizmo：可见且非拖动时跟随 TCP 位姿（关节可能被
            // 脚本/UI 其它路径改变），变化时重建 gizmo geom。
            bool gizmoDirty = false;
            if (m_gizmo.visible() && !m_gizmo.dragging() &&
                m_gizmo.updatePoseFromSite(m_sim->m_, m_sim->d_)) {
                gizmoDirty = true;
            }
            // 尺寸：恒定屏幕尺寸模式下相机一拉远/拉近就得重算世界尺寸（gizmo 自身
            // 深度变化也同理），变了同样要重建 geom。
            if (m_gizmo.visible()) {
                QMatrix4x4 vp; QVector3D camPos;
                if (buildGizmoCameraLocked(vp, camPos)) {
                    if (m_gizmo.updateEffectiveSize(vp, camPos, float(width()), float(height())))
                        gizmoDirty = true;
                    // 附加轴 gizmo：跟随关节位姿 + 恒定屏幕尺寸重算。
                    if (m_axisGizmo.updateFromData(m_sim->m_, m_sim->d_)) gizmoDirty = true;
                    if (m_axisGizmo.updateEffectiveSizes(vp, camPos, float(width()), float(height())))
                        gizmoDirty = true;
                }
            }
            if (gizmoDirty) rebuildTrajectoryGeomsLocked();
        }
        // TCP 世界位置（tcpPosition 属性）：直接采跟踪 site，与 gizmo 可见性无关。
        tcpValid = sampleTrackedSiteLocked(tcpWorld);
        // 实时关节值：采样各 hinge/slide 关节的 qpos
        sampleJointValuesLocked(jointNames, jointTypes, jointValues);
        if (m_sim->m_) {
            histScrub = m_sim->scrub_index;
            histCap   = m_sim->nhistory_ > 0 ? m_sim->nhistory_ - 1 : 0;
        }
        // stopWhenSettled：等机械臂停稳（或安全超时）后自动停仿真
        if (m_settleStop.active && m_sim->run != 0 && m_sim->m_ && m_sim->d_) {
            // 窗口用仿真时间：stableMs/timeoutMs 表示仿真毫秒（不随构建/机器速度变化）
            const qint64 now = static_cast<qint64>(m_simSeconds.load() * 1000.0);
            bool stop = false;
            if (isSettledLocked(m_sim->m_, m_sim->d_,
                                m_settleStop.posTol, m_settleStop.velTol)) {
                if (m_settleStop.settledMs < 0) m_settleStop.settledMs = now;
                if (now - m_settleStop.settledMs >= m_settleStop.stableMs) stop = true;
            } else {
                m_settleStop.settledMs = -1;
            }
            // 被障碍卡住无法到位时兜底，避免一直空转
            if (!stop && m_settleStop.timeoutMs > 0 &&
                now - m_settleStop.armMs >= m_settleStop.timeoutMs) {
                stop = true;
            }
            if (stop) {
                m_settleStop.active = false;
                m_sim->run = 0;
                m_sim->pending_.ui_update_simulation = true;
            }
        }
        // 键盘/UI 可能直接修改了 sim.run（例如空格键），同步回 m_simulationRunning
        const bool simRunning = (m_sim->run != 0);
        if (m_simulationRunning.load() != simRunning) {
            m_simulationRunning.store(simRunning);
            simRunChanged = true;
        }
        // 无论从哪条路径开始运行（空格键 / MuJoCo UI / 属性），都自动隐藏拖动示教 gizmo。
        if (simRunning && m_gizmo.setVisible(false)) {
            m_axisGizmo.setVisible(false);
            rebuildTrajectoryGeomsLocked();
            gizmoHidden = true;
        }
        // 相机平滑过渡：每帧按流逝时间插值
        applyCameraTransitionLocked(*m_sim);
    }

    QMetaObject::invokeMethod(this, [this, statusText, contacts = std::move(contacts), simRunChanged, gizmoHidden, histScrub, histCap, tcpWorld, tcpValid,
                                     jointNames = std::move(jointNames),
                                     jointTypes = std::move(jointTypes),
                                     jointValues = std::move(jointValues)] {
        if (simRunChanged) emit simulationRunningChanged();
        if (gizmoHidden) emit gizmoVisibleChanged();
        if (m_historyCapacity != histCap) { m_historyCapacity = histCap; emit historyCapacityChanged(); }
        if (m_historyScrubIndex != histScrub) { m_historyScrubIndex = histScrub; emit historyScrubIndexChanged(); }
        const int depthNow = m_historyDepth.load();
        if (m_historyDepthEmitted != depthNow) { m_historyDepthEmitted = depthNow; emit historyDepthChanged(); }
        if (m_statusOverlayText != statusText) {
            m_statusOverlayText = statusText;
            emit statusOverlayTextChanged();
        }
        if (!sameContactSnapshot(m_contactSnapshot, contacts)) {
            m_contactSnapshot = std::move(contacts);
            emit contactsChanged();
        }
        // TCP 世界位置（tcpPosition 属性）：值真的变了才发。
        if (tcpValid && m_gizmoPosWorld != tcpWorld) {
            m_gizmoPosWorld = tcpWorld;
            emit tcpPositionChanged();
        }
        // 实时关节值：名字与值都没变就不发 —— 静止时不刷 UI。
        if (!sameStringList(jointNames, m_jointNames) ||
            !sameDoubleList(jointValues, m_jointValues)) {
            m_jointNames  = std::move(jointNames);
            m_jointTypes  = std::move(jointTypes);
            m_jointValues = std::move(jointValues);
            // 结构化实时值变了（jointNames/jointValues 属性 + jointValueByName）。
            emit jointValuesChanged();
        }
        update();
    }, Qt::QueuedConnection);
}
void MujocoQuickItem::onSetTitle(const QString& t) {
    // 注意：作为嵌入式 QQuickItem，不应擅自修改宿主窗口标题
    // （否则会出现 QML Window 标题被改成 "MuJoCo : <model>" 的问题）。
    // 仅通过信号把标题对外暴露，由上层 QML/C++ 自行决定如何使用。
    QMetaObject::invokeMethod(this, [this, t] {
        if (m_modelTitle == t) return;
        m_modelTitle = t;
        emit modelTitleChanged();
    }, Qt::QueuedConnection);
}
void MujocoQuickItem::onToggleFullscreen() {
    QMetaObject::invokeMethod(this, [this] {
        QQuickWindow* w = window();
        if (!w) return;
        w->setVisibility(w->visibility() == QWindow::FullScreen
                         ? QWindow::Windowed : QWindow::FullScreen);
    }, Qt::QueuedConnection);
}

// ----------------------------------------------------------------- 几何 ----
void MujocoQuickItem::updateGeometryToAdapter() {
    if (!m_adapterRaw) return;
    qreal dpr = window() ? window()->devicePixelRatio() : 1.0;
    int w  = int(width()), h = int(height());
    int fbw = int(width() * dpr), fbh = int(height() * dpr);
    if (fbw <= 0) fbw = 1;
    if (fbh <= 0) fbh = 1;
    QScreen* scr = window() ? window()->screen() : QGuiApplication::primaryScreen();
    double dpi = scr ? scr->logicalDotsPerInch() : 96.0;
    m_adapterRaw->SetWindowGeometry(w, h, fbw, fbh, dpi);
    m_adapterRaw->PostResize(fbw, fbh);
}

#if (QT_VERSION >= QT_VERSION_CHECK(6,0,0))
void MujocoQuickItem::geometryChange(const QRectF& newGeo, const QRectF& oldGeo) {
    QQuickFramebufferObject::geometryChange(newGeo, oldGeo);
    updateGeometryToAdapter();
}
#else
void MujocoQuickItem::geometryChanged(const QRectF& newGeo, const QRectF& oldGeo) {
    QQuickFramebufferObject::geometryChanged(newGeo, oldGeo);
    updateGeometryToAdapter();
}
#endif

void MujocoQuickItem::itemChange(ItemChange change, const ItemChangeData& data) {
    QQuickFramebufferObject::itemChange(change, data);
    if (change == ItemSceneChange) {
        updateGeometryToAdapter();
    }
}

// ----------------------------------------------------------------- 输入 ----
int MujocoQuickItem::qtMouseButtonToInternal(int btn) const {
    if (btn == Qt::LeftButton)   return 1;
    if (btn == Qt::RightButton)  return 2;
    if (btn == Qt::MiddleButton) return 3;
    return 0;
}
void MujocoQuickItem::updateModifiersFrom(int qtMods) {
    if (!m_adapterRaw) return;
    m_adapterRaw->SetModifiers(qtMods & Qt::ControlModifier,
                               qtMods & Qt::ShiftModifier,
                               qtMods & Qt::AltModifier);
}

void MujocoQuickItem::mousePressEvent(QMouseEvent* e) {
    forceActiveFocus();
    emit mousePressed();
    // 左键优先交给拖动示教 gizmo；命中手柄则不转给相机控制。
    if (e->button() == Qt::LeftButton && gizmoHandleMousePress(e->pos())) {
        e->accept();
        return;
    }
    if (!m_adapterRaw) { QQuickFramebufferObject::mousePressEvent(e); return; }
    updateModifiersFrom(int(e->modifiers()));
    m_adapterRaw->PostMouseButton(qtMouseButtonToInternal(int(e->button())), 1,
                                  e->pos().x(), e->pos().y());
    e->accept();
}
void MujocoQuickItem::mouseReleaseEvent(QMouseEvent* e) {
    if (e->button() == Qt::LeftButton && gizmoHandleMouseRelease()) {
        e->accept();
        return;
    }
    if (!m_adapterRaw) { QQuickFramebufferObject::mouseReleaseEvent(e); return; }
    updateModifiersFrom(int(e->modifiers()));
    m_adapterRaw->PostMouseButton(qtMouseButtonToInternal(int(e->button())), 0,
                                  e->pos().x(), e->pos().y());
    e->accept();
}
void MujocoQuickItem::mouseMoveEvent(QMouseEvent* e) {
    // Ctrl 是表面吸附的瞬时触发键；鼠标事件里的修饰键比键盘事件更可靠。
    m_gizmoSnapCtrlDown = (e->modifiers() & Qt::ControlModifier) != 0;
    // 拖动 gizmo 时独占鼠标，不转给相机（否则会同时旋转视角）。
    if (gizmoHandleMouseMove(e->pos())) {
        e->accept();
        return;
    }
    if (!m_adapterRaw) { QQuickFramebufferObject::mouseMoveEvent(e); return; }
    updateModifiersFrom(int(e->modifiers()));
    m_adapterRaw->PostMouseMove(e->pos().x(), e->pos().y());
    e->accept();
}
void MujocoQuickItem::hoverMoveEvent(QHoverEvent* e) {
    gizmoUpdateHover(e->pos());
    if (!m_adapterRaw) { QQuickFramebufferObject::hoverMoveEvent(e); return; }
    m_adapterRaw->PostMouseMove(e->pos().x(), e->pos().y());
    e->accept();
}
void MujocoQuickItem::wheelEvent(QWheelEvent* e) {
    if (!m_adapterRaw) { QQuickFramebufferObject::wheelEvent(e); return; }
    QPoint d = e->angleDelta();
    m_adapterRaw->PostScroll(d.x() / 120.0, d.y() / 120.0);
    e->accept();
}
int MujocoQuickItem::qtKeyToMjui(int key) const {
    if (key >= Qt::Key_Space && key <= Qt::Key_AsciiTilde) return key;
    switch (key) {
        case Qt::Key_Escape:    return 256;
        case Qt::Key_Enter:
        case Qt::Key_Return:    return 257;
        case Qt::Key_Tab:       return 258;
        case Qt::Key_Backtab:   return 258; // Shift+Tab → Tab + Shift modifier already set
        case Qt::Key_Backspace: return 259;
        case Qt::Key_Insert:    return 260;
        case Qt::Key_Delete:    return 261;
        case Qt::Key_Right:     return 262;
        case Qt::Key_Left:      return 263;
        case Qt::Key_Down:      return 264;
        case Qt::Key_Up:        return 265;
        case Qt::Key_PageUp:    return 266;
        case Qt::Key_PageDown:  return 267;
        case Qt::Key_Home:      return 268;
        case Qt::Key_End:       return 269;
        case Qt::Key_F1:        return 290;
        case Qt::Key_F2:        return 291;
        case Qt::Key_F3:        return 292;
        case Qt::Key_F4:        return 293;
        case Qt::Key_F5:        return 294;
        case Qt::Key_F6:        return 295;
        case Qt::Key_F7:        return 296;
        case Qt::Key_F8:        return 297;
        case Qt::Key_F9:        return 298;
        case Qt::Key_F10:       return 299;
        case Qt::Key_F11:       return 300;
        case Qt::Key_F12:       return 301;
        default:                return 0;
    }
}
void MujocoQuickItem::keyPressEvent(QKeyEvent* e) {
    // 拖动中按下 Ctrl：立即按当前鼠标位置重算一次吸附（不必等鼠标动）。
    if (e->key() == Qt::Key_Control) {
        m_gizmoSnapCtrlDown = true;
        if (gizmoDragging() && m_sim) gizmoHandleMouseMove(m_lastGizmoMousePos);
    }
    if (!m_adapterRaw) { QQuickFramebufferObject::keyPressEvent(e); return; }
    int mods = int(e->modifiers());
    if (e->key() == Qt::Key_Backtab) mods |= Qt::ShiftModifier;
    updateModifiersFrom(mods);
    int k = qtKeyToMjui(e->key());
    if (k) m_adapterRaw->PostKey(k, 1);
    e->accept();
}
void MujocoQuickItem::keyReleaseEvent(QKeyEvent* e) {
    if (e->key() == Qt::Key_Control) {
        m_gizmoSnapCtrlDown = false;
        if (gizmoDragging() && m_sim) gizmoHandleMouseMove(m_lastGizmoMousePos);
    }
    if (!m_adapterRaw) { QQuickFramebufferObject::keyReleaseEvent(e); return; }
    int mods = int(e->modifiers());
    if (e->key() == Qt::Key_Backtab) mods |= Qt::ShiftModifier;
    updateModifiersFrom(mods);
    int k = qtKeyToMjui(e->key());
    if (k) m_adapterRaw->PostKey(k, 0);
    e->accept();
}

// ----------------------------------------------------------------- 渲染线程 ----
void MujocoQuickItem::renderThreadMain() {
    m_ctx->moveToThread(QThread::currentThread());
    m_surface->moveToThread(QThread::currentThread());
    if (!m_ctx->makeCurrent(m_surface)) {
        qWarning() << "MujocoQuickItem: makeCurrent failed";
        return;
    }

    if (auto* f = m_ctx->extraFunctions()) {
        f->glEnable(GL_TEXTURE_CUBE_MAP_SEAMLESS);
    }

    static mjvCamera  cam;  mjv_defaultCamera(&cam);
    static mjvOption  opt;  mjv_defaultOption(&opt);
    static mjvPerturb pert; mjv_defaultPerturb(&pert);

    auto adapter_unique = std::make_unique<mjqt::QtPlatformUIAdapter>(this);
    m_adapterRaw = adapter_unique.get();

    m_sim = std::make_unique<mujoco::Simulate>(
        std::move(adapter_unique),
        &cam, &opt, &pert, /*is_passive=*/false);

    {
        std::unique_lock<std::recursive_mutex> lk(m_sim->mtx);
        applyBooleanPropertiesTo(*m_sim);
    }

    // adapter 已就绪，把当前几何信息再推一次
    QMetaObject::invokeMethod(this, [this] { updateGeometryToAdapter(); },
                              Qt::QueuedConnection);

    m_sim->RenderLoop();

    // 释放点云 GPU 资源（仍在渲染线程、GL context 当前）。
    if (m_pointRenderer) m_pointRenderer->releaseGL();
    // 描边 G-buffer / 网格缓存 / program 同理。
    if (m_outlineRenderer) m_outlineRenderer->releaseGL();

    // 释放适配器持有的 GL 资源（共享纹理 / FBO），此时 GL context 仍在当前线程
    if (m_adapterRaw) {
        m_adapterRaw->ReleaseSharedGL();
        // mjrContext（离屏 FBO / 阴影贴图 / 字体纹理 / 着色器 / VBO 等）必须在这里、
        // 趁本线程 GL context 仍 current 时释放。否则它只会在 ~QtPlatformUIAdapter
        // （主线程、无 current context）里被 mjr_freeContext 空放，GL 对象全部泄漏；
        // 又因 context 与全局共享组共享，delete m_ctx 也回收不掉 → 每次 close 累积一份。
        m_adapterRaw->FreeMjrContextGL();
    }

    m_ctx->doneCurrent();

    // 把 QObject 亲和性交还为 nullptr，主线程会在 stop() 中拾回并销毁。
    // 这是 Qt 跨线程交接 QObject 的合法做法；moveToThread 必须
    // 在当前拥有该对象的线程中调用。
    m_ctx->moveToThread(nullptr);
    m_surface->moveToThread(nullptr);
}

// ----------------------------------------------------------------- 物理线程 ----
namespace {
struct LoadedModel {
    mjModel* model = nullptr;
    mjSpec* spec = nullptr;

    ~LoadedModel() {
        if (model) mj_deleteModel(model);
        if (spec) mj_deleteSpec(spec);
    }

    LoadedModel() = default;
    LoadedModel(const LoadedModel&) = delete;
    LoadedModel& operator=(const LoadedModel&) = delete;

    LoadedModel(LoadedModel&& other) noexcept
        : model(other.model), spec(other.spec) {
        other.model = nullptr;
        other.spec = nullptr;
    }

    LoadedModel& operator=(LoadedModel&& other) noexcept {
        if (this == &other) return *this;
        if (model) mj_deleteModel(model);
        if (spec) mj_deleteSpec(spec);
        model = other.model;
        spec = other.spec;
        other.model = nullptr;
        other.spec = nullptr;
        return *this;
    }
};

LoadedModel loadModelFile(const QString& filename, mujoco::Simulate& sim) {
    char err[kErrorLength] = "";
    // 路径统一用 UTF-8：MuJoCo 内部对 XML 里引用的 mesh 路径按 UTF-8 字节做窄字符 fopen，
    // 顶层路径也必须是 UTF-8 才能与之一致（配合 exe 的 activeCodePage=UTF-8 清单）。
    QByteArray utf8 = filename.toUtf8();
    LoadedModel result;
    if (filename.endsWith(".mjb", Qt::CaseInsensitive)) {
        result.model = mj_loadModel(utf8.constData(), nullptr);
        if (!result.model) std::strncpy(err, "could not load binary model", sizeof(err) - 1);
    } else {
        result.spec = filename.endsWith(".xml", Qt::CaseInsensitive)
            ? mj_parseXML(utf8.constData(), nullptr, err, sizeof(err))
            : mj_parse(utf8.constData(), nullptr, nullptr, err, sizeof(err));
        if (result.spec) {
            result.model = mj_compile(result.spec, nullptr);
            if (!result.model) {
                const char* specErr = mjs_getError(result.spec);
                if (specErr && specErr[0]) std::strncpy(err, specErr, sizeof(err) - 1);
            }
        }
    }
    if (!result.model) {
        std::strncpy(sim.load_error, err, sizeof(sim.load_error) - 1);
        std::printf("loadModel error: %s\n", err);
    }
    return result;
}

// 从内存缓冲加载：XML 走 mj_parseXMLString + mj_compile，MJB 走 mj_loadModelBuffer。
// 与 loadModelFile 保持同样的语义：失败写 sim.load_error，成功时 xml 分支填 spec
// （调用方会存进 m_editSpec，saveSceneAsXml / addPrimitive / mj_recompile 依赖它）。
LoadedModel loadModelData(const QByteArray& data, const QString& format, mujoco::Simulate& sim) {
    char err[kErrorLength] = "";
    LoadedModel result;
    if (format.compare(QLatin1String("mjb"), Qt::CaseInsensitive) == 0) {
        result.model = mj_loadModelBuffer(data.constData(), data.size());
        if (!result.model) std::strncpy(err, "could not load binary model from buffer", sizeof(err) - 1);
    } else {
        // QByteArray::constData() 保证以 '\0' 结尾，可以直接当 C 字符串传给 mujoco。
        result.spec = mj_parseXMLString(data.constData(), nullptr, err, sizeof(err));
        if (result.spec) {
            result.model = mj_compile(result.spec, nullptr);
            if (!result.model) {
                const char* specErr = mjs_getError(result.spec);
                if (specErr && specErr[0]) std::strncpy(err, specErr, sizeof(err) - 1);
            }
        }
    }
    if (!result.model) {
        std::strncpy(sim.load_error, err, sizeof(sim.load_error) - 1);
        std::printf("loadModel error: %s\n", err);
    }
    return result;
}
} // namespace

void MujocoQuickItem::physicsThreadMain() {
    while (m_running.load() && !m_sim) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    if (!m_sim) return;

    auto& sim = *m_sim;
    mjModel* m = nullptr;
    mjData*  d = nullptr;

    using Clock = mujoco::Simulate::Clock;
    std::chrono::time_point<Clock> syncCPU;
    mjtNum syncSim = 0;

    while (!sim.exitrequest.load() && m_running.load()) {
        if (m_hasPendingLoad.exchange(false)) {
            QString file, format;
            QByteArray data;
            {
                std::lock_guard<std::mutex> lk(m_pendingMtx);
                data   = m_pendingData;
                format = m_pendingFormat;
                file   = m_pendingFile;
            }
            // 内存缓冲优先；为空则退回按磁盘文件加载。
            const bool fromData = !data.isEmpty();
            const QString source = fromData ? QStringLiteral("<memory>") : file;
            sim.LoadMessage(source.toUtf8().constData());
            LoadedModel loaded = fromData ? loadModelData(data, format, sim)
                                          : loadModelFile(file, sim);
            mjModel* mnew = loaded.model;
            mjData*  dnew = mnew ? mj_makeData(mnew) : nullptr;
            if (dnew) {
                sim.Load(mnew, dnew, source.toUtf8().constData());
                m_historyDepth.store(0);   // 新模型：history 缓冲已重建，回退深度归零
                std::unique_lock<std::recursive_mutex> lk(sim.mtx);
                invalidateNameCache();     // 新模型：名字缓存（含 site id）全部失效
                if (d) mj_deleteData(d);
                if (m) mj_deleteModel(m);
                if (m_editSpec) mj_deleteSpec(m_editSpec);
                m_editSpec = loaded.spec;
                loaded.spec = nullptr;
                loaded.model = nullptr;
                m = mnew; d = dnew;
                mj_forward(m, d);
                warnOnMultiInputActuators(m, "load");
                lk.unlock();
                setLastError(QString());
                const QString src = source;
                QMetaObject::invokeMethod(this, [this, src]{ emit sceneLoaded(src); },
                                          Qt::QueuedConnection);
            } else {
                sim.LoadMessageClear();
                const QString reason = QString::fromLocal8Bit(sim.load_error);
                setLastError(reason);
                QMetaObject::invokeMethod(this, [this, reason]{ emit sceneLoadFailed(reason); },
                                          Qt::QueuedConnection);
            }
        }

        if (sim.uiloadrequest.load()) {
            sim.uiloadrequest.fetch_sub(1);
            sim.LoadMessage(sim.filename);
            LoadedModel loaded = loadModelFile(QString::fromLocal8Bit(sim.filename), sim);
            mjModel* mnew = loaded.model;
            mjData*  dnew = mnew ? mj_makeData(mnew) : nullptr;
            if (dnew) {
                sim.Load(mnew, dnew, sim.filename);
                m_historyDepth.store(0);   // 新模型：history 缓冲已重建，回退深度归零
                std::unique_lock<std::recursive_mutex> lk(sim.mtx);
                invalidateNameCache();     // 新模型：名字缓存（含 site id）全部失效
                if (d) mj_deleteData(d);
                if (m) mj_deleteModel(m);
                if (m_editSpec) mj_deleteSpec(m_editSpec);
                m_editSpec = loaded.spec;
                loaded.spec = nullptr;
                loaded.model = nullptr;
                m = mnew; d = dnew;
                mj_forward(m, d);
                warnOnMultiInputActuators(m, "uiload");
                lk.unlock();
                setLastError(QString());
                const QString src = QString::fromLocal8Bit(sim.filename);
                QMetaObject::invokeMethod(this, [this, src]{ emit sceneLoaded(src); },
                                          Qt::QueuedConnection);
            } else {
                sim.LoadMessageClear();
                const QString reason = QString::fromLocal8Bit(sim.load_error);
                setLastError(reason);
                QMetaObject::invokeMethod(this, [this, reason]{ emit sceneLoadFailed(reason); },
                                          Qt::QueuedConnection);
            }
        }

        if (sim.run && sim.busywait) std::this_thread::yield();
        else std::this_thread::sleep_for(std::chrono::milliseconds(1));

        std::unique_lock<std::recursive_mutex> lk(sim.mtx);
        if (!m) continue;

        if (sim.run) {
            const auto startCPU   = Clock::now();
            const auto elapsedCPU = startCPU - syncCPU;
            double elapsedSim     = d->time - syncSim;
            double slowdown       = 100.0 / sim.percentRealTime[sim.real_time_index];
            bool misaligned = std::abs(Seconds(elapsedCPU).count()/slowdown - elapsedSim) > syncMisalign;

            if (elapsedSim < 0 || elapsedCPU.count() < 0 ||
                syncCPU.time_since_epoch().count() == 0 ||
                misaligned || sim.speed_changed) {
                syncCPU = startCPU; syncSim = d->time;
                sim.speed_changed = false;
                sim.InjectNoise(sim.key);
                mj_step(m, d);
                noteSimStep(m);                 // 单调仿真时钟：+1 步
                sim.AddToHistory();
                bumpHistoryDepth(sim);
            } else {
                mjtNum prevSim = d->time;
                double refreshTime = simRefreshFraction / sim.refresh_rate;
                while (Seconds((d->time - syncSim)*slowdown) < Clock::now() - syncCPU &&
                       Clock::now() - startCPU < Seconds(refreshTime)) {
                    sim.InjectNoise(sim.key);
                    mj_step(m, d);
                    noteSimStep(m);             // 单调仿真时钟：+1 步
                    if (d->time < prevSim) break;
                }
                sim.AddToHistory();
                bumpHistoryDepth(sim);
            }
        } else {
            mj_forward(m, d);
            if (sim.pause_update) mju_copy(d->qacc_warmstart, d->qacc, m->nv);
            sim.speed_changed = true;
        }
        // 碰撞点标记采样：仍在 sim.mtx 锁内，d->contact 对本线程稳定。
        // 覆盖运行/暂停(mj_forward 分支)/手动单步，enabled 时才有实际开销。
        sampleContactMarkersLocked(m, d);
        // 描边：geom 世界位姿快照（同样只在 enabled 时才有开销）。
        sampleOutlineGeomsLocked(m, d);
        // 时钟推进了：唤醒在 waitUntilSimulationSeconds 上等待的线程（脚本线程）
        if (sim.run) m_simClockCv.notify_all();
        if (kSimClockDebug) {
            static int tick = 0;
            if ((++tick % 60) == 0)
                qDebug() << "[sim-clock] steps" << m_simSteps.load()
                         << "seconds" << m_simSeconds.load()
                         << "active" << (sim.run != 0);
        }
    }

    if (d) mj_deleteData(d);
    if (m) mj_deleteModel(m);
    if (m_editSpec) {
        mj_deleteSpec(m_editSpec);
        m_editSpec = nullptr;
    }
}
