#pragma once
// ---------------------------------------------------------------------------
// PointCloudRenderer
//
// 把点云用 GPU 的 GL_POINTS 一次性绘制进 MuJoCo 的离屏帧缓冲（con_.offFBO），
// 支持百万级点：每个点云一个 VBO（位置 + 逐点颜色），一次 draw call。
//
// 关键：必须与 MuJoCo 的渲染保持一致才能正确深度互遮挡。MuJoCo 用 reverse-Z
// （glDepthFunc(GL_GEQUAL) + clearDepth(0) + 投影里翻转 Z）。本渲染器在
// beginFrame() 里完全复制 MuJoCo render_gl3.c 的 setView() 投影/深度约定。
//
// 线程：所有方法都必须在 MuJoCo 渲染线程、且对应的 GL context 已 current 时调用
//       （由 MujocoQuickItem::onRenderOverlay 在 SwapBuffers 内驱动）。
//
// 渲染样式（参考 RViz 点云显示，全部是正对相机的 point sprite）：
//   Pixel  —— 固定屏幕像素大小（最快，pointSize 单位像素）
//   Square —— 世界尺寸方片，随距离透视缩放（pointSize 单位米 = 半边长）
//   Circle —— 世界尺寸圆片
//   Sphere —— 世界尺寸、正对相机、做球面着色（RViz 的 Spheres/Billboards）
// ---------------------------------------------------------------------------

#include <QMatrix4x4>
#include <QVector4D>
#include <QVector3D>
#include <memory>
#include <unordered_map>
#include <vector>

class QOpenGLShaderProgram;
class QOpenGLContext;

class PointCloudRenderer {
public:
    // 与 MujocoQuickItem::PointCloudStyle 对应的整型值（0..3）。
    enum Style {
        StylePixel  = 0,
        StyleSquare = 1,
        StyleCircle = 2,
        StyleSphere = 3
    };

    PointCloudRenderer();
    ~PointCloudRenderer();

    PointCloudRenderer(const PointCloudRenderer&) = delete;
    PointCloudRenderer& operator=(const PointCloudRenderer&) = delete;

    // 上传 / 更新某点云的位置（xyz 扁平，单位米）。count = 点数。
    // data 长度须 >= count*3。会按需创建该 cloudId 的 GPU 资源。
    void uploadPositions(int cloudId, const float* xyz, int count);
    // 上传 / 更新逐点颜色（rgba 扁平，0~1）。count 须与位置点数一致。
    // colors 为空（count<=0）表示清除逐点颜色，绘制时回退到统一颜色。
    void uploadColors(int cloudId, const float* rgba, int count);
    // 删除某点云的 GPU 资源。
    void removeCloud(int cloudId);
    // 删除所有不在 keepIds 中的点云 GPU 资源（清理已移除的点云）。
    void retainOnly(const std::vector<int>& keepIds);

    // 开始一帧：绑定目标 FBO、设置视口、复制 MuJoCo 的投影/视图/深度状态。
    // averagedCamera 的字段来自 mjv_averageCamera 的结果（见 .cpp）。
    // viewportW/H：整个 FBO 的像素尺寸（glViewport 仍用整幅，保证点大小/倒影等
    //   像素空间逻辑不变）。
    // sceneX/Y/W/H：3D 场景在该 FBO 里的实际视口。MuJoCo UI 左右侧栏存在时会 inset
    //   （simulate.cc::UiLayout 的 uistate.rect[3]）。投影按 scene 的宽高比构造，并
    //   叠加"场景视口 → 整幅"的裁剪空间变换，使叠加层与 mjr_render 逐像素对齐。
    void beginFrame(unsigned int targetFbo, int viewportW, int viewportH,
                    int sceneX, int sceneY, int sceneW, int sceneH,
                    const float camPos[3], const float camForward[3],
                    const float camUp[3],
                    float frustumCenter, float frustumWidth,
                    float frustumBottom, float frustumTop,
                    float frustumNear, float frustumFar,
                    bool orthographic,
                    bool sceneTransform, const float translate[3],
                    const float rotateQuat[4], float scale);

    // 与 mujoco render_gl3.c::setView() 一致地求投影半宽：相机自带 frustum_width
    // 非 0 时用它，否则按"场景视口"宽高比展开。（MuJoCo 自己渲染时忽略 frustum_width，
    // 该分支只为兼容历史行为；正常情况 frustum_width == 0。）
    static float projectionHalfWidth(float frustumWidth, float frustumBottom,
                                     float frustumTop, float sceneW, float sceneH);

    // 把"场景视口"(sceneX/Y/W/H) 映射到"整幅视口"(fullW/H) 的裁剪空间变换 S：
    // s' = S * s，使 s 在整幅 glViewport 下渲染出与 inset 视口完全相同的位置。
    // CPU 侧投影（DragTeachGizmo::worldToScreen）也用它，保证命中/读数与渲染一致。
    // scene 等于整幅时返回单位阵。
    static QMatrix4x4 viewportInsetMatrix(float sceneX, float sceneY,
                                          float sceneW, float sceneH,
                                          float fullW, float fullH);

    // 当前 GL 上下文是否支持 ARB_clip_control（决定 MuJoCo 的 reverse-Z 采用
    // ZERO_TO_ONE 还是 [-1,1] 映射）。进程内只查询一次。描边 G-buffer 的相机
    // 构造（buildOverlayCamera）需要与 beginFrame() 拿到同一个答案。
    static bool clipControlSupported();

    // 绘制一个点云。pointSize：Pixel 样式为像素，其余为世界半径（米）。
    // uniformColor 在该点云没有逐点颜色时使用。
    void drawCloud(int cloudId, int style, float pointSize,
                   const QVector4D& uniformColor);

    // 绘制该点云关于平面 z=planeZ 的地面倒影：点被镜像到平面下方，
    // 透明度乘以 alphaScale 后叠加到已渲染的地面上（深度测试关闭）。
    void drawCloudReflected(int cloudId, int style, float pointSize,
                            const QVector4D& uniformColor,
                            float planeZ, float alphaScale);

    // 绘制一批彩色 3D 线段（GL_LINES，xyz/rgba 各按顶点扁平，vertexCount 为顶点数）。
    // widthPx = 线宽像素；depthTest=false 时关闭深度测试/写入 → 永远画在最前（gizmo 用）。
    // 复用 beginFrame() 已设好的 view/proj，须在 beginFrame 与 endFrame 之间调用。
    void drawLines(const float* xyz, const float* rgba, int vertexCount,
                   float widthPx, bool depthTest);

    // 绘制一批固定像素大小的圆形标记点（碰撞点标记用）。xyz 按点扁平（世界坐标），
    // count 为点数。sizePx = 直径像素（不随相机推拉缩放）；fill/outline 为填充/描边
    // 颜色；depthTest=false 时关深度测试/写入 → 永远盖在最前（overlay）。自带动态
    // VBO，不进点云注册表。须在 beginFrame 与 endFrame 之间调用。
    void drawMarkers(const float* xyz, int count, float sizePx,
                     const QVector4D& fill, const QVector4D& outline,
                     bool depthTest);

    // 结束一帧：恢复必要的 GL 状态（解绑 program / VAO）。
    void endFrame();

    // 在 GL context 仍 current 时释放所有 GPU 资源（renderThread 退出前调用）。
    void releaseGL();

    // 是否已成功初始化 shader（首帧惰性创建）。
    bool ready() const { return m_program != nullptr; }

private:
    struct GpuCloud {
        unsigned int vao        = 0;
        unsigned int posVbo     = 0;
        unsigned int colVbo     = 0;
        int          count      = 0;
        bool         hasColors  = false;
        bool         vaoColorBound = false; // 颜色属性是否已绑进 VAO
    };

    bool ensureProgram();
    GpuCloud& ensureCloud(int cloudId);
    // 惰性创建线段渲染的 shader / VAO / VBO（首次 drawLines 时）。
    bool ensureLineProgram();
    // 惰性创建圆形标记渲染的 shader / VAO / VBO（首次 drawMarkers 时）。
    bool ensureMarkerProgram();

    // 反射遮挡：把 MuJoCo 场景深度按平面镜像散射成"倒影遮挡深度"纹理，
    // 供 drawCloudReflected 在片元里做深度比较，实现点云倒影被物体倒影遮挡。
    bool ensureScatterPrograms();
    bool ensureReflectionTargets(int w, int h, int samples);
    void buildReflectionDepth(float planeZ);

    QOpenGLShaderProgram* m_program = nullptr;
    std::unordered_map<int, GpuCloud> m_clouds;
    // 当前帧的矩阵（beginFrame 计算）。
    QMatrix4x4 m_view;
    QMatrix4x4 m_proj;
    int        m_viewportH = 0;
    float      m_projYY    = 1.0f; // proj[1][1]，世界尺寸 → 像素换算用
    QVector3D  m_camPos;           // 当前帧相机世界坐标（倒影投影用）

    // --- 反射遮挡相关（beginFrame 记录 / buildReflectionDepth 使用）---
    unsigned int m_targetFbo   = 0;    // 当前帧目标 FBO（含 MuJoCo 场景深度）
    int          m_viewportW   = 0;
    QMatrix4x4   m_invViewProj;        // (proj*view)^-1，用于从深度反算世界坐标
    bool         m_clipZeroToOne = false; // 是否启用 ARB_clip_control(ZERO_TO_ONE)
    // 每帧只按需构建一次倒影遮挡深度（记录已构建的平面高度）。
    bool         m_reflBuiltThisFrame = false;
    float        m_reflBuiltPlaneZ    = 0.0f;

    QOpenGLShaderProgram* m_scatterProg = nullptr;  // 场景深度 → 镜像遮挡深度散射
    QOpenGLShaderProgram* m_resolveProg = nullptr;  // MS 深度 → 单采样深度解析
    bool m_scatterUsesMS = false;                   // scatter 着色器是否读 MS 深度

    // 线段渲染（gizmo 叠加层）：独立 program + 动态 VBO。
    QOpenGLShaderProgram* m_lineProg   = nullptr;
    unsigned int          m_lineVao    = 0;
    unsigned int          m_linePosVbo = 0;
    unsigned int          m_lineColVbo = 0;
    int                   m_locLineMVP = -1;

    // beginFrame() 设置的场景视口剪裁矩形 + 调用前的剪裁状态（endFrame 恢复）。
    bool m_scissorWasOn = false;
    int  m_prevScissor[4] = {0, 0, 0, 0};

    // 圆形标记渲染（碰撞点叠加层）：独立 program + 动态 VBO（仅位置）。
    QOpenGLShaderProgram* m_markerProg      = nullptr;
    unsigned int          m_markerVao       = 0;
    unsigned int          m_markerPosVbo    = 0;
    int                   m_locMarkerMVP    = -1;
    int                   m_locMarkerSize   = -1;
    int                   m_locMarkerFill   = -1;
    int                   m_locMarkerOutline= -1;

    unsigned int m_dummyVao = 0;         // scatter / 全屏解析用的空 VAO

    int m_reflW = 0, m_reflH = 0, m_reflSamples = 0;
    unsigned int m_reflFbo       = 0;    // 倒影遮挡深度 FBO（仅深度）
    unsigned int m_reflDepthTex  = 0;    // 倒影遮挡深度纹理（单采样，可采样）
    unsigned int m_sceneDepthTex = 0;    // 解析后的场景深度（单采样，可采样）
    unsigned int m_sceneDepthFbo = 0;    // 上者的 FBO（blit / 解析目标）
    unsigned int m_sceneDepthMsTex = 0;  // 场景深度 MS 中转纹理（samples>1 时）
    unsigned int m_sceneDepthMsFbo = 0;  // 上者的 FBO

    // uniform / attrib 位置缓存。
    int m_locMVP   = -1;
    int m_locMV    = -1;
    int m_locStyle = -1;
    int m_locPointSize = -1;
    int m_locViewportH = -1;
    int m_locProjYY    = -1;
    int m_locUseUniformColor = -1;
    int m_locUniformColor    = -1;
    int m_locAlphaScale      = -1;
    int m_locReflect         = -1;
    int m_locCamPos          = -1;
    int m_locPlaneZ          = -1;
    int m_locUseOccluder     = -1;
    int m_locOccluderTex     = -1;
    int m_locClipZeroToOne   = -1;
};
