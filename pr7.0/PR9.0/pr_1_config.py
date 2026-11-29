# -*- coding: utf-8 -*-
"""pr_6_main 之外的公共配置模块（PR profile analyzer v8.5.2）。

集中管理全局常量、形貌指标定义、帮助文本与每图比例尺读写。
所有其他模块（识别、计算、对比、GUI、主入口）统一从本模块读取配置；
GUI 通过 `import pr_1_config as core` 修改运行期参数（与原单文件行为一致）。
"""

import os
import sys

# ---------------------------------------------------------------------
# 限制科学计算库线程数：避免 GUI / 打包环境中过度抢占 CPU。
# 注意：本模块必须先于 numpy / cv2 被导入，环境变量才能生效。
# ---------------------------------------------------------------------
for _env_name in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ.setdefault(_env_name, "1")

APP_VERSION = "9.2.1"
APP_TITLE = f"PR profile analyzer v{APP_VERSION}"
EXE_NAME = f"PR_profile_analyzer_v{APP_VERSION}"


def application_dir():
    return os.path.dirname(os.path.abspath(sys.executable if getattr(sys, "frozen", False) else __file__))


# matplotlib 仅用于直线量测灰度剖面与 Baseline 图（可选依赖：缺失时相关绘图降级）。
# use("Agg") 需在任何 Figure 创建前生效；pr_4/pr_5 自行按需导入 Figure/FigureCanvasTkAgg。
try:
    import matplotlib
    matplotlib.use("Agg")

    # 让曲线标题能正常显示中文（缺少中文字体时 matplotlib 会画成方框）
    matplotlib.rcParams["font.sans-serif"] = [
        "Microsoft YaHei UI", "Microsoft YaHei", "SimHei",
        "Noto Sans CJK SC", "DejaVu Sans",
    ]
    matplotlib.rcParams["axes.unicode_minus"] = False

    MATPLOTLIB_AVAILABLE = True
except Exception:
    MATPLOTLIB_AVAILABLE = False


# =====================================================================
# 全局参数
# =====================================================================

INPUT_DIR = os.path.dirname(os.path.abspath(sys.executable if getattr(sys, "frozen", False) else __file__))
INPUT_GLOBS = ("*.tif", "*.tiff", "*.TIF", "*.TIFF",
              "*.png", "*.PNG",
              "*.jpg", "*.jpeg", "*.JPG", "*.JPEG",
              "*.bmp", "*.BMP")  # 支持 tif/tiff/png/jpg/jpeg/bmp 多类型图片
OUTPUT_SUBDIR = True
DEBUG_OUTPUT = True
# 仅控制 ROI 过程图；自动识别始终输出到 test 文件夹。
PILLAR_POLARITY = "bright"  # bright / dark / auto；SEM 默认亮柱，禁止自动翻转为 trench
REFINE_RADIUS_PX = 32

# ---- binary 失败时的几何提议后备参数 ----
GEOMETRIC_ROW_START_RATIO = 0.22
GEOMETRIC_ROW_END_RATIO = 0.37
GEOMETRIC_MIN_RUN_PX = 5
GEOMETRIC_PROFILE_SMOOTH = 11
GEOMETRIC_EDGE_SMOOTH = 5
GEOMETRIC_TRACE_STEP_RATIO = 0.12
GEOMETRIC_TRACE_DISTANCE_PENALTY = 0.18
GEOMETRIC_MIN_EDGE_RESPONSE = 1.5

# ---- 用户可理解的自动识别先验 ----
AUTO_CD_ESTIMATE_PX = 0.0
AUTO_CD_TOLERANCE_PX = 12.0

# ---- 柱子有效性 ----
MIN_COLUMN_HEIGHT = 20
MIN_AVG_WIDTH = 15
MIN_ASPECT_RATIO = 1.2
MAX_TRACE_GAP = 8

# ---- 识别迭代回退开关（置 False 逐位回退对应修复）----
ENABLE_TOP_V_NOTCH_FIX = True        # 顶部 V 形凹陷插值回填（头部缺口修复）
ENABLE_WIDE_TOP_SHRINK = True        # 宽顶渐降收缩（横线帽残留，PEB110C PR5）
ENABLE_ASYMMETRIC_HEAD_TRIM = True   # head trim 按边缘差分单侧收缩（防对称误切）
TOP_EXTEND_GAIN_GATE = 1.05          # 顶部 DP 扩窗收益门（由早期 1.08 放宽，减少头部缺失）
HEAD_TRIM_SCAN_ROWS = 8              # head trim 扫描行数（原 5）
ENABLE_FOOT_EXTEND_EVIDENCE = True
ENABLE_GRADIENT_FOOT_CLIP = True
GRADIENT_FOOT_CLIP_MAX = 4   # 底部延展加灰度证据校验（防拖尾）
FOOT_DROP_GRAY_GATE = 10.0           # foot 修复灰度差门（原 12.0）
ENABLE_BIG_PILLAR_MODE = True        # 大柱特写模式（30kx 单柱/双柱 PNG）
# ---- 顶部亮条带连帽模式（A69P886-3-6）：帽顶与横贯亮条带连成一体， ----
# ---- 既有种子列把"条带+多帽"粘成超宽块时，按帽间暗缝切分合成候选。 ----
ENABLE_BRIGHT_BAND_MODE = True       # 置 False 逐位回退该分支
BRIGHT_BAND_ROW_FRAC = 0.45          # 条带行判定：行最长亮段宽/图宽 ≥ 此值
BRIGHT_BAND_MIN_ROWS = 3             # 条带最小连续行数
BRIGHT_BAND_SEAM_DROP = 12.0         # 帽间缝相对条带列中值的最小变暗量
BRIGHT_BAND_MIN_BLOCKS = 3           # 最少帽亮段数
BRIGHT_BAND_CAP_EXTRA = 6            # 帽顶在条带下沿之下的额外扫描行数
BRIGHT_BAND_MAX_PITCH_PX = 160       # 柱亮段中位宽上限（px，密排柱阵列）
BATCH_FAILURE_LOG = "batch_failures.log"  # 批量失败日志文件名；None 关闭

# ---- v8.5.0 亚像素测量与第三边缘路径 ----
# ENABLE_SUBPIXEL_MEASURE=False 时逐位回退 v8.1.0 整数测量路径（CD/LER 等
# 量值与 8.1.0 完全一致）；True 时形貌量化优先消费 ranges_subpix 浮点轮廓。
ENABLE_SUBPIXEL_MEASURE = True
# 第三候选边缘路径：对每行侧壁灰度剖面拟合 sigmoid 模型（50% 灰度点=边缘），
# 与一阶 DP / 二阶曲率 DP 三路择优；拟合失败的行自动保留 DP 结果。
ENABLE_PROFILE_FIT_PATH = True
PROFILE_FIT_RADIUS_PX = 6            # 剖面拟合窗口半宽（px）
PROFILE_FIT_MIN_CONTRAST = 18.0      # 剖面 (H−L) 最小灰度对比，低于则拟合无效
PROFILE_FIT_MAX_RESID = 0.22         # 相对残差门：RMS/(H−L) 超过则该行无效
PROFILE_FIT_STRENGTH_SCALE = 2.4     # 拟合强度 → DP 响应量纲换算分母（实测校准：拟合中位 33.4 / DP 中位 13.9）
SUBPIX_MAX_SHIFT_PX = 1.0            # 亚像素边缘相对 DP 粗定位的最大偏移

# ---- 比例尺 ----
SCALE_PIXELS = 100.0
SCALE_NM = 50.0

IMAGE_SCALE_FILE = "pr_image_scales.json"

# ---- 绘图 ----
ALPHA = 0.15
LINE_THICKNESS = 1
AXIS_MARGIN_L = 42
AXIS_MARGIN_B = 24
PANEL_W = 100

# OpenCV 是 BGR
PR_COLORS = [
    (0, 0, 255),      # 红
    (0, 180, 0),      # 绿
    (255, 0, 0),      # 蓝
    (255, 0, 255),    # 品红
    (255, 180, 0),    # 青蓝
    (0, 165, 255),    # 橙
]


# =====================================================================
# 形貌指标定义
# =====================================================================

MORPHOMETRY = [
    ("height_nm", "高度", "nm"),
    ("cd_mean_nm", "平均 CD", "nm"),
    ("cd_mode_nm", "众数 CD", "nm"),
    ("t_top_nm", "T-top 顶部展宽量", "nm"),
    ("top_rounding_nm", "Top-rounding 顶部圆角亏缺深度(单侧)", "nm"),
    ("top_rounding_pct", "Top-rounding 深度/众数CD", "%"),
    ("top_rounding_r_nm", "Top-rounding 等效圆角半径(辅助)", "nm"),
    ("middle_thin_nm", "收腰量", "nm"),
    ("top_loss_nm", "Top-loss 顶面损失深度", "nm"),
    ("footing_nm", "Footing 底部展宽量", "nm"),
    ("undercut_nm", "Undercut 底部收缩量", "nm"),
    ("ler_left_nm", "左侧 LER 3σ", "nm"),
    ("ler_right_nm", "右侧 LER 3σ", "nm"),
    ("ler_nm", "两侧平均 LER 3σ", "nm"),
    ("lwr_nm", "LWR 3σ", "nm"),
]
# 六类几何形貌（形貌判定用，基准线为众数 CD）；LER/LWR 不参与形貌判定，单独统计。
MORPH_SHAPES = [
    ("undercut_nm", "Undercut"), ("footing_nm", "Footing"), ("middle_thin_nm", "收腰"),
    ("t_top_nm", "T-top"), ("top_loss_nm", "Top-loss"), ("top_rounding_nm", "Top-rounding"),
]
ROUGHNESS_KEYS = {"ler_left_nm", "ler_right_nm", "ler_nm", "lwr_nm"}
PROFILE_SAMPLES = 401

# ---- 形貌判定：CD 众数基准与自适应阈值（σ 自适应阈值带上限）----
MORPH_MODE_BIN_MIN_NM = 0.5     # 众数分箱最小 bin 宽 (nm)
MORPH_MODE_BIN_RATIO = 0.05     # bin 宽 = max(下限, 该比例 × (P95-P10))
MORPH_MODE_FLAT_FACTOR = 1.5    # 众数峰计数 < 该倍数 × 中位 bin 计数 → 视为平坦，回退中位数
MORPH_NOISE_K = 6.0     # 形貌阈值系数：shape_thr = max(下限, min(K × σ_noise, 上限))；v8.5.2 由 L1 扫描 + LOOCV 定档（2.5→6.0）
MORPH_SHAPE_FLOOR_NM = 1.0      # 形貌阈值下限 (nm)，与旧 1nm 统计口径一致
MORPH_SHAPE_CAP_NM = 6.0        # 形貌阈值上限 (nm)：σ 自适应封顶，防高噪声图漏报形貌
MORPH_SHAPE_CD_RATIO = 0.10     # 形状阈值 CD 归一化：生效阈值 = max(σ自适应阈值, 比例×CD)
# Top-loss 的比例项使用柱高。其余类别使用 CD。
MORPH_SHAPE_CD_RATIO_BY_KEY = {"undercut": 0.09, "footing": 0.10, "middle_thin": 0.065,
                               "t_top": 0.13, "top_loss": 0.12, "top_rounding": 0.25}
MORPH_NOISE_WEIGHT = {"undercut": 0.6, "footing": 0.6, "middle_thin": 0.45,
                      "t_top": 0.7, "top_loss": 1.0, "top_rounding": 0.6}
BOTTOM_PULL_WEAK = 0.3          # 底边弱证据二次搜索的向下粘滞先验（防基底条带吸附）
RESULT_BANNER_H = 34            # 结果图顶部分类横幅条高度 (px)：扩展画布，不覆盖原图
TOP_RESCUE_PULL = 0.35          # 顶边弱证据二次搜索的向上粘滞先验（仅 binary_fallback 触发）
TOP_RESCUE_GATE = 0.85          # 顶边二次搜索采纳门：新路径中位强度 ≥ 该倍数 × 原路径
# ---- v8.5.2 纳入门槛统一 + 整图主标签逐柱投票 ----
EDGE_SUPPORT_GATE = 0.6         # 柱纳入 baseline 的 edge_support 门槛（pr_3 纳入条件与 pr_9 体检共用）
MORPH_PRIMARY_VOTE_MIN = 0.5    # 整图主标签逐柱投票重排：第二标签逐柱计数 ≥ 该比例×纳入柱数且多于主标签时互换主次
# ---- v8.5.1 底边亚像素仲裁 + 顶部弱证据回退 + 横幅简化 ----
ENABLE_BOTTOM_SUBPIX_RECONCILE = True   # 末端仲裁开关：整数 y_bottom 与强亚像素底边证据不一致时协调
BOTTOM_SUBPIX_TOL_PX = 3.0              # 亚像素底与整数底差超过该值(px)才介入
BOTTOM_SUBPIX_MIN_GAIN_STRENGTH = 1.2   # 延展方向要求的目标行梯度强度下限
TOP_WEAK_ABS_GATE = 8.0                 # 顶部 DP 中位强度低于该值视为弱证据（正常柱 20+）
TOP_KEEP_SEED_ENABLED = True            # 顶部弱证据时不外扩，new_top 回退二值种子
BANNER_MAX_ANOMALY_ITEMS = 2            # 结果图横幅最多显示的异常形貌计数条目（非 Normal）
ENABLE_LER_OUTLIER_FLAG = True  # 柱数≥10 时对 LER 显著离群柱加"粗糙度离群"旗标
# 周期起伏（wave_amplitude_nm / wave_period_nm）与"驻波"分类已移除（该量由侧壁
# 频谱拟合得到，受单包络形貌与噪声影响大，不作为形貌判据），标注关键词只剩六类几何形貌。
# 六类几何形貌 + LER/LWR 粗糙度即全部输出指标。
PROFILE_CLASSES = [(key[:-3], name) for key, name in MORPH_SHAPES]
# 文件名末尾的人工形貌标注 → 六类 key（用于带标注样本集的结果对照）。
# 取最后一个命中的关键词（形貌词通常写在文件名末尾）。
GT_KEYWORDS = [
    ("undercut", "undercut"),
    ("footing", "footing"),
    ("normal", "normal"),
    ("中间细", "middle_thin"),
    ("收腰", "middle_thin"),
    ("top-loss", "top_loss"), ("top_loss", "top_loss"),
    ("top-rounding", "top_rounding"),
    ("t-top", "t_top"),
    ("ttop", "t_top"),
    ("top_rounding", "top_rounding"),
    ("toprounding", "top_rounding"),
]


# ---------------------------------------------------------------------
# 识别缓存版本指纹（v8.5.2 起单一来源，pr_8/pr_9 共用）
# ---------------------------------------------------------------------
# key 集合 = 全部 ENABLE_* 开关 + 影响识别结果的参数并集。
# 此前 pr_8/pr_9 各自维护 key 列表且已漂移，导致两套缓存失效不同步
# （audit 缓存读到旧开关组合的 subpix=None 过期结果），故统一到本函数。
_CACHE_TAG_KEYS = (
    "REFINE_RADIUS_PX", "PROFILE_FIT_RADIUS_PX", "PROFILE_FIT_MIN_CONTRAST",
    "PROFILE_FIT_MAX_RESID", "PROFILE_FIT_STRENGTH_SCALE", "SUBPIX_MAX_SHIFT_PX",
    "HEAD_TRIM_SCAN_ROWS", "TOP_EXTEND_GAIN_GATE", "FOOT_DROP_GRAY_GATE",
    "GRADIENT_FOOT_CLIP_MAX", "BOTTOM_SUBPIX_TOL_PX",
    "BOTTOM_SUBPIX_MIN_GAIN_STRENGTH", "TOP_WEAK_ABS_GATE",
    "BOTTOM_PULL_WEAK", "TOP_RESCUE_PULL", "TOP_RESCUE_GATE",
    "MIN_COLUMN_HEIGHT", "MIN_AVG_WIDTH", "MIN_ASPECT_RATIO", "MAX_TRACE_GAP",
)


def recognition_cache_tag():
    """识别缓存版本指纹（8 位十六进制）：APP_VERSION + 全部识别开关与参数。"""
    import hashlib

    keys = tuple(sorted(k for k in dir(sys.modules[__name__]) if k.startswith("ENABLE_")))
    keys += _CACHE_TAG_KEYS
    payload = APP_VERSION + "|" + "|".join(
        f"{k}={getattr(sys.modules[__name__], k, None)}" for k in keys)
    return hashlib.md5(payload.encode("utf-8")).hexdigest()[:8]


def param_overrides(**overrides):
    """上下文管理器：临时覆盖本模块参数，并同步到已导入的下游模块副本。

    pr_3/pr_4 以 ``from pr_1_config import X`` 持有常量副本，只改本模块对它们无效；
    本函数同时改写已导入模块中的同名属性，退出时全部还原。用于参数扫描与
    GUI 预览不同参数下的判定（生产路径无需调用）。

    用法：``with param_overrides(MORPH_SHAPE_CD_RATIO=0.12): ...``
    """
    import contextlib
    import sys as _sys

    _self = _sys.modules[__name__]
    downstream = ("pr_2_image_recognition", "pr_3_contour_calc",
                  "pr_4_contour_compare", "pr_5_gui")

    @contextlib.contextmanager
    def _ctx():
        modules = [_sys.modules[m] for m in downstream if m in _sys.modules]
        saved = {}
        try:
            for key, value in overrides.items():
                saved[key] = (getattr(_self, key, None),
                              [(m, getattr(m, key)) for m in modules if hasattr(m, key)])
                setattr(_self, key, value)
                for m in modules:
                    if hasattr(m, key):
                        setattr(m, key, value)
            yield
        finally:
            for key, (old_self, per_module) in saved.items():
                setattr(_self, key, old_self)
                for m, old_m in per_module:
                    setattr(m, key, old_m)

    return _ctx()


def parse_ground_truth(filename, fallback=None):
    """从文件名解析人工形貌标注：先关键词（取最后命中），再调用方给定的兜底映射。

    fallback：{文件名小写子串: key}；返回 (key 或 None, 命中片段)。
    """
    import os as _os  # 局部导入：本模块顶部已 import os，避免循环依赖顾虑

    stem = _os.path.splitext(_os.path.basename(filename))[0]
    low = stem.lower()
    hit = None
    for keyword, label in GT_KEYWORDS:
        pos = low.rfind(keyword.lower())
        if pos >= 0 and (hit is None or pos > hit[0]):
            hit = (pos, label)
    if hit:
        return hit[1], stem[max(0, hit[0]):]
    for key, label in (fallback or {}).items():
        if key in low:
            return label, key
    return None, ""
MORPHOLOGY_DEFINITION = """PR 截面形貌判定（v9.2）

对象与取样
整图和 ROI 采用相同的灰度、保边滤波与候选检测。普通实体用阈值分割、几何候选和有符号梯度连续追踪侧壁；存在连续膜层与单个暗开口时，单独追踪开口的两侧内壁。完整柱即使处于最外侧也可计入。被边界截断或有效边缘比例低于 60% 的轮廓不参与整图打分。所有长度按本图的 nm/px 标定。
z 从柱顶 0 到柱底 1，W(z) 为同一高度的右边界减左边界。实体柱按相对高度对齐，逐位置取中位轮廓，抑制单根偏移和坏点。分区统计使用分位数，避免一行毛刺直接触发形貌。

六类几何证据（量值单位 nm）
Undercut：柱身宽度与下部较窄宽度之差。对于孤立开口，改用下部开口相对上段的展宽量，表示两侧材料向内退缩的总量。
Footing：下部较宽宽度超过柱身的量，再减去一半收腰量，减少同一腰部恢复被重复计为柱脚外扩。若沟道基底亮带的过渡区超过柱高 12%，同时用亮带上方的可见宽度限制柱脚展宽证据。对于开口，改用上段到下部的开口收窄量。
收腰：上肩、下肩都比中段窄处宽，取两端宽度中较小者减去腰宽。单侧渐变的锥形柱难以同时满足两个条件。
T-top：上部较宽的帽沿超过肩下过渡段和中部柱身两者较宽值的量，防止孤立收腰拉低参照宽度。
Top-loss：用有梯度支持的顶部采样点比较左右肩与顶面中部。取中部相对肩部连线的下陷深度。整图也可使用同一底面上至少三根完整柱互作参照，量化同时表现为柱顶降低和柱高减少的局部损失。没有可比较的顶边或同图参照时该项缺测；整排均匀变矮需要外部参考高度，单张截面无法从几何上确定。
Top-rounding：顶端相对上肩发生的双侧收缩，以半宽亏缺表示；在多个深度检查收缩随深度恢复，以减少直锥形、单行缺口的影响。输出的等效半径仅用于描述截面。

得分与标签
各类以证据量 A 除以自身门槛 T 得分。T 取绝对下限、CD 比例项及该类的噪声项中最大值。噪声从完整柱的逐行宽度变化估计，分区统计和顶面证据分别采用相应噪声权重。Top-loss 的比例项按柱高计算。1.0 为入选线，得分是越阈倍数。对有效得分从高到低取前两项。无越阈项记录为“未检出指定形貌”，无合格轮廓记录为“无法评估”。缺测与实测零分别记录。整图星级只描述第一标签越过自身阈值的倍数（1、2、3 星分别从 1、2、3 倍起）。
逐柱和整图的六项量值、实际门槛、得分与选中标签可在 morphology.json 核查；统计 TXT 同时列出整图各项分数。开口宽度属于反向几何，仅评估有对应物理意义的底部两类。"""

STAT_ROWS = [
    ("height",        "高度 (nm)"),
    ("cd_top",        "上段平均 CD (nm)"),
    ("cd_mid",        "中段平均 CD (nm)"),
    ("cd_bot",        "下段平均 CD (nm)"),
    ("ratio_tm",      "CD 比值 上/中"),
    ("ratio_td",      "CD 比值 上/下"),
    ("ratio_md",      "CD 比值 中/下"),
    ("angle_l_top",   "上段侧壁角 左 (°)"),
    ("angle_r_top",   "上段侧壁角 右 (°)"),
    ("angle_l_mid",   "中段侧壁角 左 (°)"),
    ("angle_r_mid",   "中段侧壁角 右 (°)"),
    ("angle_l_bot",   "下段侧壁角 左 (°)"),
    ("angle_r_bot",   "下段侧壁角 右 (°)"),
    ("ler_left",      "左缘粗糙度 LER 3σ (nm)"),
    ("ler_right",     "右缘粗糙度 LER 3σ (nm)"),
]


# =====================================================================
# 比例尺校验与每图独立标定
# =====================================================================

import json  # noqa: E402
import math  # noqa: E402


def validate_scale(scale=None):
    scale = scale or {"pixels": SCALE_PIXELS, "nm": SCALE_NM}
    px, nm = float(scale["pixels"]), float(scale["nm"])
    if not all(math.isfinite(v) and v > 0 for v in (px, nm)):
        raise ValueError("比例尺像素长度和实际 nm 长度都必须为正数")
    return {"pixels": px, "nm": nm}


def image_key(path):
    return os.path.normcase(os.path.abspath(path))


def read_image_scale(image_path, fallback=None):
    """标定按图片名存于各自目录，同名不同目录互不影响。"""
    path = os.path.join(os.path.dirname(os.path.abspath(image_path)), IMAGE_SCALE_FILE)
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        value = data.get(os.path.basename(image_path))
        return validate_scale(value) if value else validate_scale(fallback)
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return validate_scale(fallback)


def save_image_scale(image_path, scale):
    """只修改该图标定，原子替换 JSON；已有损坏配置不静默覆盖。"""
    scale = validate_scale(scale)
    path = os.path.join(os.path.dirname(os.path.abspath(image_path)), IMAGE_SCALE_FILE)
    data = {}
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError(f"标定文件格式错误：{path}")
    data[os.path.basename(image_path)] = scale
    temp = path + ".tmp"
    with open(temp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
    os.replace(temp, path)
    return scale


# =====================================================================
# 帮助文本（导出报告与 GUI 共用部分）
# =====================================================================

FORMULA_HELP = """## 1  符号、范围与单位
本文描述 v8.1.0 实际实现。几何分区为程序定义的工程指标，各项可以同时出现。
灰度、binary、坐标三个量分开使用；尺寸来自坐标，不直接由灰度值换算。

第 i 行轮廓为 (y_i, L_i, R_i)，i=0…N−1；y 从顶部向底部增加，L/R 为左右 x 坐标（px）。
本图比例尺 s=标尺实际长度(nm)/标尺像素长度(px)，须为正数。
Y_i=s(y_i−y_0)，X_Li=sL_i，X_Ri=sR_i；CD_i=X_Ri−X_Li；H=Y_(N−1)。
注意：CD 与 H 均为边界距离，没有“+1 px”。顶/底梯度点可为亚像素，最终逐行轮廓
采用四舍五入后的顶/底行；H 来自这些行，不直接用 top_subpixel/bottom_subpixel 相减。
N<8、H≤0 或存在非有限轮廓坐标时，形貌数值为空。|量值|<10⁻⁶ nm 归零以消除数值残差。

## 2  基础尺寸、分段 CD、角度
单柱平均 CD=(1/N)Σ_i CD_i。三段按行索引分组：g_i=min(2,floor(3i/N))，
g=0/1/2 分别为上/中/下段；每段 CD=该段全部轮廓行 CD_i 的算术平均。
该处包含保留下来的 binary 回退坐标，不只取 valid=1 的灰度点。
三种比例为 CD_top/CD_mid、CD_top/CD_bot、CD_mid/CD_bot；分母绝对值≤10⁻¹⁵ 时为空。

左右侧壁分别在各段拟合 X=a+bY（最小二乘）：
b=Σ(Y_i−Ȳ)(X_i−X̄)/Σ(Y_i−Ȳ)²，a=X̄−bȲ。
θ=atan2(1,b)×180/π。每段≥4 行时使用此拟合；2~3 行用首尾
θ=atan2(Y_last−Y_first, X_last−X_first)×180/π；不足2行为空。
图像 y 向下：竖直为90°，随 y 增大向右偏移为<90°，向左为>90°；左右墙均用此方向定义。
手动三点角度 A−O−B：u=A−O，v=B−O，θ=acos(clip(u·v/(|u||v|),−1,1))×180/π。
任一线段长度为0时不输出角度；nm 长度为像素欧氏长度乘 s。

## 3  轮廓与形貌\n""" + MORPHOLOGY_DEFINITION + """\n\n## 5  LER / LWR
只考察主体0.15≤z≤0.85。左LER仅取左valid=1；右LER仅取右valid=1；
LWR要求同一行左右均valid=1。每项至少8个有效点，且有效数≥该主体总点数的70%，否则为空。
对每项 v=X_L、X_R 或 W，以其有效 Y 做一次最小二乘去趋势 v=a+bY，残差 e_i=v_i−a−bY_i。
σ(e)=sqrt(Σ_i(e_i−ē)²/n)，即总体标准差（ddof=0）。
LER_L=3σ(e_L)，LER_R=3σ(e_R)，LER=(LER_L+LER_R)/2；任一侧缺失时平均LER为空。
LWR=3σ(e_W)。左右边缘的相关性会影响 LWR，它不等于两侧LER之和。
软件没有噪声去偏，滤波和测量长度也影响数值。

## 6  逐柱统计与 Baseline
单柱有效测量求算术平均与样本标准差。六类形貌另外统计各自分数达到 1 的柱数。
不同指标有效柱数可以不同。主界面均值包含所有显示柱的有限逐柱值，可能包含截断柱；
Baseline 则只用纳入柱，且其“样本值”不总是逐柱均值。

Baseline 的高度、平均CD、T-top、圆角、收腰、Top-loss、Footing：对平均坐标轮廓重新计算。
LER_L/R/平均LER、LWR：采用逐柱原生采样测量值的均值。
原因是平均坐标可能把反相粗糙起伏相互抵消。mean_profile_metrics另存平均坐标自身全部指标，
它与主比较值及逐柱均值可能不同；“样本明细”可同时核对主值和逐柱统计。

标准方波基准：L(z)=−CD0/2，R(z)=CD0/2，Y(z)=H0z；几何偏差及粗糙度为0，
基准的单根记录是理想模板，不是一根实测柱。
每个指标 Δ=m_sample−m_baseline；变化率 %=100Δ/|m_baseline|。
缺少任一值则Δ为空；|m_baseline|≤10⁻⁸时%为空，仍保留有定义的绝对差值。
例如LER从2nm变3nm：Δ=+1nm，变化率+50%；方波LER=0，样本3nm：Δ=+3nm，%为空。
增减方向不代表工艺优劣；表格显示“—”或“-”表示无值，0是有效测量值。

## 7  图像质量辅助量
以下对 step2 滤波灰度计算，不参与 nm 换算：
对比度=std(gray)，使用全部像素的总体标准差。
边缘强度=mean(sqrt(Sobel_x(gray)²+Sobel_y(gray)²))，Sobel核3×3。
灰阶覆盖数=count(256档直方图中非空的灰阶)；binary占比=count(binary>0)/总像素数。
候选置信度是排序评分，不是识别准确率百分比。详细评分和算法见“step1–10 算法详解”。
灰度剖面、结构投影及CD曲线见“Profile 计算公式”。
"""

PROFILE_FORMULA_HELP = """## 1  灰度 Profile：行、列、直线
G(y,x) 为 step1 得到的8位灰度，纵轴0~255，无nm单位。
横向行：固定 y0，g_k=G(y0,k)，k=0…图宽−1；纵向列：固定 x0，g_k=G(k,x0)。
两种模式相邻样本间隔1px，距离d=|k2−k1| px。

直线端点 A=(x0,y0)、B=(x1,y1)，D=sqrt((x1−x0)²+(y1−y0)²)，
n=max(2,round(D)+1)，t_k=k/(n−1)，P_k=A+t_k(B−A)，k=0…n−1。
实际取值位置 Q_k=(clip(rint(P_k.x),0,图宽−1),clip(rint(P_k.y),0,图高−1))，
g_k=G(Q_k.y,Q_k.x)。rint为最近整数，恰好半整数取偶数；灰度不是双线性插值。
斜线可能重复采到同一像素。图上标记使用连续P_k，灰度来自最近整数Q_k。
横轴显示“采样索引 index”；斜线每个索引步长为D/(n−1)px，不固定等于1px。
两选点距离 d_px=|k2−k1|D/(n−1)，d_nm=s·d_px；Δgray=g_(较大索引)−g_(较小索引)。
整条线长D，采样点数n；采样点数不是线长。例如10×10px斜线，D≈14.142px，n=15。

## 2  binary 结构 Profile：下方横向投影
选中候选的binary图 B(y,x)∈{0,1}，对整张工作图（整图或ROI）的所有 H_img 行计算
p(x)=(1/H_img)Σ_y B(y,x)。值域0~1，表示该列被binary占据的比例，不是灰度或CD。
它包含之后可能被两端排除的候选柱。种子提取时使用的主体带投影另行平滑5点并以0.5分段。
综合结果图先作 p_norm=(p−min(p))/(max(p)−min(p))，再缩放到面板高度；
max=min时归零。纵坐标仅为显示比例，不能读取实际占据比例。

## 3  单柱宽度 Profile：右侧逐柱投影
在柱覆盖的每一行，w(y_i)=R_i−L_i（px），其他行记为0；实际CD=s·w(y_i)。
综合图为布局将(w−min(w))/(max(w)−min(w))缩放到面板宽度，max=min时归零。
因此它是柱宽随高度的曲线，不是逐列灰度。
不能把不同面板上曲线伸出的屏幕宽度直接当成跨柱CD比较值。

## 4  Baseline 平均轮廓与 CD Profile
每根柱以顶部y=0、中段中心x=0对齐，在z_k=k/400上线性插值左右轮廓。
L̄(z_k)=Σ_j L_j(z_k)/M，R̄(z_k)=Σ_j R_j(z_k)/M，CD̄(z_k)=R̄−L̄，Ȳ=z_k·mean(H_j)。
左图：横轴x(nm)、纵轴距顶部Ȳ(nm)，保持宽高实际比例。
中图：横轴CD̄(nm)、纵轴100z(%)，顶部0%、底部100%；只对高度百分比作归一化，CD不缩放。
筛选单样本时左图阴影为左右坐标各自的柱间±1σ：σ_L=sqrt(Σ_j(L_j−L̄)²/M)，右侧同理。
该阴影表达柱与柱的形状离散，不等于LER，也不是置信区间。

## 5  step9/step10 的核查曲线
step9 对每根保留柱的每一行绘 G(y,x) 与 filtered(y,x)，横轴为标注区间内的x坐标。
step10 对柱范围内每一列绘 G(y,x) 与 filtered(y,x)，横轴为y坐标。
灰色为原灰度、蓝色为滤波灰度，纵轴统一0~255；彩色竖线表示所识别边界位置，黄色为弱证据。
每页最多24条，所有行/列都有分页；NPZ保存全部原始/滤波矩阵及x、y、ROI偏移、逐行轮廓。
没有保留柱则不生成这两组曲线。points CSV 的局部坐标+ROI偏移=原图全局坐标。
"""



SHAPE_HELP = "形貌数值与平均坐标说明\n\n" + MORPHOLOGY_DEFINITION + "\n\n逐项公式请查看“统计公式”。"

PROFILE_HELP = """灰度曲线（剖面）与量测说明
================================================

一、三种曲线模式
------------------------------------------------
1) 直线剖面
   用“直线量测”工具在图上点 A、B 两点，沿这条线取逐像素灰度。
   用途：看穿过柱子的那一条线上，灰度从哪里升起、从哪里落下，
        判断边缘位置与阈值是否合适。

2) 横向行剖面（y = 某行）
   在“行 y / 列 x”里输入行号，显示该行逐像素的灰度曲线。
   用途：一眼看清这一行上柱子的排列、间距、宽度，以及背景是否干净；
        原图上会用一条水平虚线标出这一行的位置。

3) 纵向列剖面（x = 某列）
   输入列号，显示该列自上而下的灰度曲线。
   用途：看单根柱（或柱间空隙）沿高度方向的灰度变化，
        判断顶部/底部边界、footing 起止位置；
        原图上会用一条竖直虚线标出这一列。

二、曲线上的交互
------------------------------------------------
  · 单击曲线            → 选中该点，原图上用绿色十字 “P” 标出位置，
                          下方提示行给出 (x, y) 与灰度值；
   · Shift+单击（或右键）→ 设为量取端点，最多两个（M1、M2）；
   · 拖动橙色 M1/M2     → 实时拉动端点，原图橙色连线、距离和灰度差同步更新；
   · 两个端点都设好后    → 曲线上橙色区间 + 原图上橙色连线，
                           直线剖面显示距离（nm），横向行与纵向列剖面显示 px 和 nm，各模式均显示 Δgray。
  · “清除量测”按钮      → 清除端点与选点。

曲线横轴是采样索引；距离由当前采样线换算：
  · 横向行剖面上量一段 = 横向距离（可直接当 CD / 间距用，单位 nm）；
  · 纵向列剖面上量一段 = 纵向距离（可直接当高度 / footing 高度用）；
  · 直线剖面上量一段   = 沿该直线的实际长度。

三、小技巧
------------------------------------------------
  · 想量多根柱的间距：切“横向行剖面”，取柱底附近那一行，
    在曲线上 Shift+点击相邻两个亮区的中点；
  · 想核对 footing：结合底部左右边界和横向灰度剖面；
    中心列的灰度跃迁可辅助检查底界，不能独立决定底部展宽的起点。
   · 量测结果会随比例尺自动换算 nm，改比例尺后立即生效。
   · 也可以直接在原图拖动蓝色 A/B 端点，直线剖面会同步刷新；
   · 行/列剖面的橙色量测端点独立于直线采样 A/B，不会意外改变原曲线。
 """



STEP_DESCRIPTIONS = (
    ("原始灰度", "读取原图并转换为 8 位灰度。高位深图采用分位数拉伸；ROI 图显示同一灰度图的裁剪区域。", "核对输入、视野方向和膜层位置。"),
    ("保边滤波", "样品区灰度分位距小于 75 时，按分位距调节增益（上限 6 倍）。3 × 3 中值滤波抑制孤立噪点，双边滤波保留边缘。", "检查侧壁与基底界面是否仍然可见。"),
    ("局部对比增强", "对滤波灰度做 CLAHE，对局部直方图限幅均衡。", "观察弱边界，与原始灰度对照，供粗定位构造候选。"),
    ("粗定位掩膜", "比较阈值分割及几何候选，以主体覆盖、柱宽一致性和边缘响应选取掩膜。孤立开口分支用两条膜层界面内的暗区生成种子。窄 ROI 可补入整图确认、完全位于框内的柱体。", "检查白色区域是否覆盖目标，以及是否出现连柱或漏柱。"),
    ("种子轮廓", "将选中候选的初始左右界叠加到工作图上，橙线表示精修前的位置。", "检查边界追踪的起点。"),
    ("截断检查", "对精修后的轮廓检查其与图像边界的接触。绿色表示保留，红色表示整图上已排除的横向截断轮廓。", "核对最外侧完整柱及贴边残柱。ROI 保留候选供复核，完整性另在形貌统计中检查。"),
    ("边缘测量点", "沿局部有符号梯度追踪连续的左右侧壁。顶端由连通等灰度线约束，柱脚用相邻沟道测得的基底跃迁复核。颜色区分侧壁、顶面、底面，黄色表示证据不足。", "核查实际定位依据。points.csv 同时提供局部与全图坐标。"),
    ("最终轮廓", "逐行连接精修后的左右边界并叠加编号，Via 表示膜层开口。", "在原始灰度上核对轮廓，顶部横幅显示当前纳入统计的形貌。"),
    ("逐行灰度曲线", "沿每根轮廓所在的各行扫描横向灰度，同时绘出原始与滤波灰度，并标记对应边缘点，每页最多 24 行。", "检查左右侧壁的跃迁、重复峰和弱边缘。无保留轮廓时没有可绘制的扫描行。"),
    ("逐列灰度曲线", "沿每根轮廓覆盖的各列扫描纵向灰度，叠加这一列匹配的定位点，每页最多 24 列。", "检查顶面和基底的灰度依据。无保留轮廓时没有可绘制的扫描列。"),
)
STEP_READING = (
    ("源图像或当前 ROI", "看暗背景、胶层和衬底是否位于选区内。图中文字和标尺属于原始像素。", "转到 step02，比较同一结构经滤波后的边界。"),
    ("step01 灰度图", "观察孤立亮点是否减弱，并沿侧壁确认连续跃迁还在。增益大于 1 时，滤波图和原图使用不同灰度尺度。", "转到 step03，核对局部对比增强。"),
    ("step02 滤波图", "留意变亮的背景颗粒。只有在后续步骤形成连续边界的区域才会进入测量。", "转到 step04 查看选中的粗分割。"),
    ("滤波图、增强图和候选轮廓", "白色为选中提议的前景。核对空隙是否被填满、宽柱是否切成两根。开口分支的白色代表开口。", "转到 step05，在原始灰度上核对种子。"),
    ("step04 选中提议及其逐行范围", "橙线应分别跟随同一根 PR 的两侧。step05 与 step06 对照可以分辨粗定位和精修带来的变化。", "转到 step06 检查保留及截断。"),
    ("精修轮廓及边界接触记录", "绿色为保留轮廓，红色为被整图规则排除的截断轮廓。ROI 中保留的可疑柱还须满足统计纳入条件。", "转到 step07 看梯度点和柱脚来源。"),
    ("定位点、有效性及局部边界", "浅蓝为左壁，橙色为右壁，绿色为顶边，紫色为底部或沟道参考，黄色为弱证据。沟道参考点可位于柱外。", "转到 step08 核对有效轮廓和整图判定。"),
    ("当前保留轮廓、本图标定及形貌分数", "轮廓编号对应统计表。先看帽沿和柱脚是否贴合，再读六项分数。横幅最多给出两个标签。", "step09 检查横向边缘；step10 检查纵向界面。"),
    ("原始/滤波灰度矩阵及逐行定位点", "横轴为当前工作区的 x 像素，纵轴为 0～255 灰度。按行号找页，对照两条曲线与左右壁的位置。", "用 points.csv 的 x_global、y_global 回到原图定位。"),
    ("原始/滤波灰度矩阵及逐列定位点", "横轴为当前工作区的 y 像素，纵轴为 0～255 灰度。观察顶面、基底亮带与有效点的位置。", "结合 step07 的证据来源和 step08 的判断完成复核。"),
)
STEP_HELP = "\n\n".join(f"step{i:02d}  {name}\n原理　{principle}\n目的　{purpose}"
                       for i, (name, principle, purpose) in enumerate(STEP_DESCRIPTIONS, 1))


FILE_TAG_HELP = """每张图片的常规结果和过程图都在 识别结果/原文件名（含扩展名）/整图 或 ROI 下。
step01～step10 含原始阶段图、中文导读.png 与本次运行的说明.txt；manifest.json 列出本次文件和坐标偏移。
points.csv 和 PR*_profiles.npz 保存定位点及原始曲线，*_morphology.json 保存形貌分数。
同图重新识别成功后替换相应目录。每张图保留一个最新 ROI，可与整图结果对照。"""

ABOUT_HELP = f"""PR profile analyzer v{APP_VERSION}
原作者：E924744 Kang An

binary 粗轮廓 + 有符号 Scharr + 动态规划 + 亚像素定位。
支持整图和 ROI、亮/暗柱模式、逐行/逐列灰度曲线、直线量测实时剖面、独立比例尺
及 Baseline 对比。粘连宽柱按纵向暗缝拆分，碎片柱合并，柱底共识延伸。
v8.5.0：sigmoid 剖面拟合第三边缘路径、亚像素双轨测量、整图多标签+星级分类。
v8.5.1：底边亚像素末端仲裁（整数底尊重强亚像素证据）、顶部弱梯度证据回退
二值种子（防外扩）、结果图横幅只显示最多两个异常形貌与星级。
过程图含最终选中候选、识别点坐标、证据标记与全部灰度曲线。
采用可解释的传统视觉算法，无需模型下载。自动明暗不等于语义识别。
算法、指标公式和输出说明见本程序帮助菜单。
"""


QUICKSTART_HELP = """## 1  选图与标定
点击“选择图片”或“浏览文件夹”。输入这张图的标尺像素长度与实际 nm 长度，例如 100 px = 50 nm。
标定按图片保存，不会应用到其他图片。首次使用未标定的图片，默认 1 px = 0.5 nm，请核对。

## 2  分析与核对
点击“分析选中图像”。自动分析会排除横向贴边且截断的柱。
要分析单根柱或少量柱，在原图框出完整柱及周围背景，再点击“分析框选区域”；ROI 不排除两端。

## 3  独立调整每图比例尺
在左下“已分析文件”中选中图片，点击“设置所选图比例尺”，也可双击文件。
修改会同步更新该图的自动/ROI 统计、手动量测和 Baseline 样本；已有像素轮廓无需重识别。

## 4  量测与比较
选择“直线量测”，在图上设 A、B 点；拖动端点时右侧实时显示灰度曲线。
菜单“Baseline 对比”可选择标准方波或一款 PR，与多款图片同时比较。

## 5  找到输出
过程图保存在 识别结果 / 原文件名 / 整图 或 ROI。
对比图和 CSV 等报告：软件目录 / baseline_comparison / 本次时间戳。
同一图片的 ROI 在识别成功后替换。
"""


SCALE_HELP = """## 每张图单独保存标定
入口：左下“已分析文件”列表中的每张图，双击或点击“设置所选图比例尺”。
输入“标尺像素长度”和“实际长度 nm”。换算为：1 px = 实际长度 ÷ 像素长度。
批量分析逐张读取标定；同名但在不同目录的图片也相互独立。

## 哪些数据会跟着更新
仅本图的 nm 尺寸、LER/LWR、形貌、统计文件、直线/角度量测长度及 Baseline 样本同步重算。
比例尺不改变像素边缘坐标，也不会重新生成 分步图。
已有 Baseline 报告作为历史记录保留，修改后需要重新点击“计算并导出对比”。

## 重开软件与迁移
标定记录在图片所在目录的 pr_image_scales.json。重开软件会自动读取。
把图片复制到另一台电脑时，可同时复制此文件。图片重命名后需要重新设置标定。
新图默认 100 px = 50 nm；应以图中真实标尺为准。
"""


BASELINE_SCORE_HELP = """每个样本保留两组信息。单图分数等于该类几何量值除以本图的实际门槛，达到 1 的形貌最多选两项。Undercut 和 Footing 观察柱脚相对柱身的收缩和展宽。收腰要求柱身同时窄于上下肩。T-top 观察帽沿突出，Top-loss 观察顶面下陷或同底面柱高损失，Top-rounding 观察扣除锥度后的顶端恢复。孤立开口只评估有对应几何意义的柱脚两项。
Baseline 变化分先分别计算样本和 B0 的单图分数，再相减。用两组纳入柱的分数离散度合并后校正变化量。每组有至少三根有效柱时，离散度取 1.4826 × 逐柱分数相对中位数的绝对偏差中位数，少于三根时仅用已知组的离散度。变化分 = (样本分 − B0 分) / max(1, √(样本离散度² + B0 离散度²))。变化分 ≥ 1 表示增强，≤ −1 表示减弱，中间为阈内波动。同一行还显示原始 nm 差值和单柱越阈数/有效柱数。缺测显示为破折号。"""

BASELINE_HELP = """## 准备样本
在“样本与基准”页选择“添加图片…”进行识别，或用“选取已有结果…”载入已保存的整图和最新 ROI。双击一行可修改名称与标定。“移除所选”移出选中的行，“移除所有”清空本次对比列表。样本表的“纳入 / 总数”可帮助发现截断和边缘证据不足的轮廓。

## 选择 B0
标准方波需要目标 CD 和目标高度，单位为 nm。使用实拍截面时，选中样本并点击“将所选设为基准”，然后选择平均轮廓或指定的完整柱。B0 由软件从待比较样本中扣除，另外至少需要一个可用样本。

## 查看结果
“计算并查看”打开结果页。“六类形貌评分”显示样本、B0、变化分与有效柱数，点击一行可查看来源。在“轮廓与形貌增减图”对照左右侧壁与宽度随高度的变化，切换点柱图或表格可核对各形貌量值的 nm 差。“全部指标与逐柱统计”保留横向比较、形貌对比、样本明细和逐柱数值四种视图。顶部样本筛选同时作用于三种结果。

## 导出和修改
可在结果页点“导出报告”，也可从设置页直接“计算并导出报告”。报告包含全部参与对比的样本。baseline_shape_scores.csv 包含六类变化分和实际门槛，profile_classes.csv 保存单图分类与量值。其余 CSV、JSON、总览图、逐柱数值和 per_sample 单样本明细一起保存在软件同级 baseline_comparison 目录。点击“打开上次报告”即可查看。编辑样本或基准后需重新计算。

## 评分口径
""" + BASELINE_SCORE_HELP


PIPELINE_HELP = """## 先定范围，再精修边缘
1. 原灰度归一化，经中值/双边滤波保边降噪，再做 CLAHE 增强。
2. 比较滤波灰度、增强图、亮度校正图的 binary 候选，以覆盖完整主体和灰度证据评分。
3. 对照同一行柱内与柱外灰度，检查亮/暗极性，降低把 trench 当柱的风险。
4. 在 binary 附近按行扫描有符号梯度，用动态规划追踪连续侧壁。搜索限制在各柱单元内。
5. 按列精修顶部与底部。柱底融入基座时，检查柱外基座跃迁，并记录推断来源。
6. 灰度梯度峰做亚像素定位，浮点坐标直接用于尺寸与形貌计算。

## 框选区域为什么可能失败
框大不代表有效证据更多。尽量包含完整柱、上方背景、底部界面及两侧空隙，减少文字/标尺/大面积基底。
默认“亮柱”不会自动反相；实际为暗柱时需切换。自动模式仍需人工区分柱与 trench。
整图和 ROI 均可测量单根完整柱。
被 ROI 框切断的柱会有逐柱记录，但不参与完整形貌平均。

## 从过程图检查结果
step4/5：binary 是否覆盖柱体；step6：红色两端柱被排除。
step7：检查精定位点；黄色点是弱证据或被边框截断，不能当作独立精确观测。
step9/10：查看逐行/逐列灰度曲线与识别点；points CSV 保留完整坐标与有效性。
候选分数用于排序，不是识别准确率百分比。本方法无需联网或模型文件。
"""
