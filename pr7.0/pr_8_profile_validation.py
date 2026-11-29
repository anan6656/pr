# -*- coding: utf-8 -*-
"""pr_8_profile_validation -- profile 判定验证与调参脚本（测试工具，不随 EXE 打包）。

本文件只做"测试/调参"：对文件夹内文件名末尾带人工标注（normal / footing /
undercut / 中间细 等）的图片批量识别一次并缓存，随后用缓存的柱轮廓反复调用
build_morphology，评估不同阈值参数下的多标签分类与星级，与人工标注对比输出
报告；--sweep 对参数网格扫描命中率，供调参定稿。
判定口径：标注 ∈ 多标签为 hit，标注 == 主标签为 primary_hit；
标注为 normal 且程序未报任何形貌（labels 空）记 primary_hit。

生产侧通用能力已并入主模块——
  · 文件名标注解析 → pr_1_config.parse_ground_truth（关键词表 GT_KEYWORDS 同在配置中）
  · 识别一次（预处理+检测+比例尺） → pr_2_image_recognition.analyze_image
  · 参数临时覆盖 → pr_1_config.param_overrides 上下文管理器
本文件只保留标注集兜底映射、缓存、报告与扫描逻辑；参数覆盖只在 with 内生效。
用法：
  python pr_8_profile_validation.py                # 现参数基线报告
  python pr_8_profile_validation.py --sweep        # 参数网格扫描
  python pr_8_profile_validation.py --dir <目录> --out <输出目录>
  python pr_8_profile_validation.py --no-process   # 只用已有缓存，不重新识别
仅使用当前 Python 环境的 NumPy / OpenCV，不联网、不下载。
"""

import argparse
import csv
import itertools
import os
import pickle
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from pr_1_config import PROFILE_CLASSES  # noqa: E402
from pr_1_config import parse_ground_truth as _parse_gt  # noqa: E402

IMAGE_EXTS = (".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp")

# 识别缓存版本指纹：v8.5.2 起统一委托 pr_1_config.recognition_cache_tag()
# （APP_VERSION + 全部 ENABLE_* 开关 + 识别参数并集），pr_8/pr_9 共用单一
# 来源，避免两套 key 列表漂移导致缓存失效不同步。


def cache_version_tag():
    """当前识别缓存版本指纹（8 位十六进制）。"""
    import pr_1_config as cfg
    return cfg.recognition_cache_tag()

# key → 中文名（由配置的类别表派生，避免两处维护）
LABEL_CN = {key: cn for key, cn in PROFILE_CLASSES}

# 已知样本的硬编码兜底映射（文件名小写包含 → 标注）；仅本标注集使用，
# 通用关键词解析见 pr_1_config.parse_ground_truth。
GT_FALLBACK = {
    "a45d609-14c-7": "undercut",
    "a4bs588-01-4": "footing",
    "a4by067-02m-5": "normal",
    "a4cd536-21m": "middle_thin",
    "a52q193-22": "middle_thin",
    "a575082-13": "undercut",
    "a63m149-2": "footing",
    "a63q162-24-2": "normal",
    "a63q162-24-6": "normal",
    "a68d024-07": "footing",
}

def parse_ground_truth(filename):
    """从文件名解析人工标注：通用关键词（pr_1_config）+ 本标注集兜底映射。"""
    return _parse_gt(filename, fallback=GT_FALLBACK)


def collect_images(root):
    """主目录下带图片扩展名的文件（不递归子目录，排除 备用/ 等）。"""
    out = []
    for name in sorted(os.listdir(root)):
        path = os.path.join(root, name)
        if os.path.isfile(path) and name.lower().endswith(IMAGE_EXTS):
            out.append(path)
    return out


def identify_once(image_path, cache_dir):
    """低层管线识别（不写过程图）；结果 pickle 缓存，二次运行直接读缓存。

    缓存按版本指纹分子目录（cache/<tag>/），版本或开关组合变化自动重建。
    """
    tag = cache_version_tag()
    versioned_dir = os.path.join(cache_dir, tag)
    os.makedirs(versioned_dir, exist_ok=True)
    cache_path = os.path.join(versioned_dir, pickle_name(image_path))
    if os.path.isfile(cache_path):
        with open(cache_path, "rb") as f:
            data = pickle.load(f)
        if isinstance(data, dict) and "columns" in data:
            return data, True
    import pr_2_image_recognition as rec
    analyzed = rec.analyze_image(image_path)
    data = {"columns": analyzed["columns"], "nm_per_px": analyzed["nm_per_px"]}
    with open(cache_path, "wb") as f:
        pickle.dump(data, f)
    return data, False


def pickle_name(image_path):
    stem = os.path.splitext(os.path.basename(image_path))[0]
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in stem)
    return safe + ".pkl"


def evaluate(columns, nm_per_px, overrides=None):
    """对缓存的柱轮廓按给定参数组重算 build_morphology，返回评估摘要。

    参数覆盖统一走 pr_1_config.param_overrides（含下游模块副本同步与还原）。
    """
    import pr_3_contour_calc as calc
    from pr_1_config import param_overrides

    if overrides:
        with param_overrides(**overrides):
            morph = calc.build_morphology(columns, nm_per_px)
    else:
        morph = calc.build_morphology(columns, nm_per_px)
    cls = morph.get("classification") or {}
    shapes = cls.get("sorted_shapes") or []
    return {
        "classification": cls,
        "labels": cls.get("labels") or [],
        "labels_cn": cls.get("labels_cn") or [],
        "rating": cls.get("rating") or 0,
        "thresholds": morph.get("thresholds") or {},
        "eff_thr": cls.get("eff_thr"),
        "noise_sigma_nm": morph.get("noise_sigma_nm"),
        "cd_mode_nm": morph.get("cd_mode_nm"),
        "included_count": morph.get("included_count"),
        "sorted_shapes": [(key, _finite(value)) for value, key, _label in shapes]
                         if shapes else
                         [(key, _finite(morph.get("metrics", {}).get(key)))
                          for key in ("t_top_nm", "top_rounding_nm", "middle_thick_nm",
                                      "middle_thin_nm", "footing_nm", "undercut_nm")],
    }


def _finite(value):
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def match_verdict(gt, labels):
    """hit：标注 ∈ 多标签；primary_hit：标注 == 主标签；miss：不在标签内。
    Normal 图的 labels 为空列表：标注为 normal 且未报任何形貌即 primary_hit。"""
    if gt is None:
        return "n/a"
    if gt == "normal" and not labels:
        return "primary_hit"
    if gt in labels:
        return "primary_hit" if labels and gt == labels[0] else "hit"
    return "miss"


def default_sweep_grid():
    return {
        "MORPH_SHAPE_CD_RATIO": [0.06, 0.08, 0.10, 0.12],
        "MORPH_NOISE_K": [3.0, 4.0, 5.0],
        "MORPH_SHAPE_CAP_NM": [4.0, 6.0, 8.0],
    }


def layered_grid(layer):
    """v8.5.2 分层参数网格（--layer）。

    L1 分类标量层：MORPH_SHAPE_CD_RATIO / NOISE_K / CAP_NM / FLOOR_NM
    （评估层，复用识别缓存，快）。
    L2 分类别 dict 层：MORPH_SHAPE_CD_RATIO_BY_KEY（评估层，复用缓存）。
    L3 识别层：BOTTOM_PULL_WEAK / TOP_RESCUE_* / BOTTOM_SUBPIX_TOL_PX
    （影响识别结果，逐组重建，慢）。
    """
    if layer == "L1":
        return {
            "MORPH_SHAPE_CD_RATIO": [0.05, 0.06, 0.08, 0.10, 0.12],
            "MORPH_NOISE_K": [2.5, 3.0, 4.0, 5.0, 6.0],
            "MORPH_SHAPE_CAP_NM": [4.0, 5.0, 6.0, 8.0, 10.0],
            "MORPH_SHAPE_FLOOR_NM": [0.5, 1.0, 1.5, 2.0],
            "EDGE_SUPPORT_GATE": [0.40, 0.45, 0.50, 0.55, 0.60],
        }
    if layer == "L2":
        return {
            "MORPH_SHAPE_CD_RATIO_BY_KEY": [
                {"top_rounding": tr, "footing": ft, "undercut": uc}
                for tr in (0.22, 0.26, 0.30, 0.35)
                for ft in (0.10, 0.12, 0.15, 0.20)
                for uc in (0.10, 0.15, 0.20)
            ],
        }
    if layer == "L3":
        return {
            "BOTTOM_PULL_WEAK": [0.0, 0.2, 0.3, 0.45],
            "TOP_RESCUE_PULL": [0.2, 0.35, 0.5],
            "BOTTOM_SUBPIX_TOL_PX": [2.0, 3.0, 4.5],
        }
    raise ValueError(f"未知分层：{layer}（可选 L1/L2/L3）")


def shape_ratio_sweep_grid():
    """分类别 CD 比例门槛扫描（top_rounding / footing 各自的门槛）。

    patch_params 只替换标量常量，字典项通过 MORPH_SHAPE_CD_RATIO_BY_KEY
    整体覆盖；pr_3 以 from-import 持有副本，param_overrides 会同步改写。
    """
    return {
        "MORPH_SHAPE_CD_RATIO_BY_KEY": [
            {"top_rounding": tr, "footing": ft}
            for tr in (0.24, 0.28, 0.30, 0.35)
            for ft in (0.12, 0.15, 0.20, 0.25)
        ],
    }


def build_param_sets(grid):
    keys = sorted(grid)
    rows = []
    for combo in itertools.product(*(grid[k] for k in keys)):
        rows.append(dict(zip(keys, combo)))
    return rows


def fmt_shapes(sorted_shapes):
    parts = []
    for key, value in sorted_shapes:
        parts.append(f"{LABEL_CN.get(key, key)}={value:.2f}" if value is not None
                     else f"{LABEL_CN.get(key, key)}=-")
    return " ".join(parts)


def write_report(rows, out_dir, summary=None, sweep_rows=None, sweep_desc=""):
    os.makedirs(out_dir, exist_ok=True)
    headers = ["file", "ground_truth", "labels", "labels_cn", "primary", "rating",
               "verdict", "eff_thr_nm", "shape_thr_nm", "cd_mode_nm", "noise_sigma_nm",
               "included", "sorted_shapes"]
    csv_path = os.path.join(out_dir, "validation_report.csv")
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        for row in rows:
            writer.writerow([row["file"], row["gt"] or "", "+".join(row["labels"]),
                             "+".join(row["labels_cn"]), row["labels"][0] if row["labels"] else "",
                             "★" * row["rating"] if row["rating"] else "0",
                             row["verdict"],
                             _fmt(row["eff_thr"]), _fmt(row["thresholds"].get("shape")),
                             _fmt(row["cd_mode"]), _fmt(row["noise"]),
                             row["included"], fmt_shapes(row["sorted_shapes"])])
    md_path = os.path.join(out_dir, "validation_report.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Profile 判定验证报告\n\n")
        if sweep_desc:
            f.write(f"参数组：{sweep_desc}\n\n")
        f.write("| 文件 | 人工标注 | 程序判定（多标签） | 星级 | 判定 | 主标签量值 | 生效阈值(nm) |\n")
        f.write("|---|---|---|---|---|---|---|\n")
        for row in rows:
            stars = "★" * row["rating"] if row["rating"] else "-"
            margin = row["classification"].get("margin")
            f.write(f"| {row['file']} | {row['gt'] or '?'} | {'+'.join(row['labels_cn']) or 'Normal'} "
                    f"| {stars} | {row['verdict']} | {_fmt(margin)} | {_fmt(row['eff_thr'])} |\n")
        if summary:
            f.write(f"\n**汇总**：{summary}\n")
        if sweep_rows:
            f.write("\n## 参数扫描摘要（按命中数降序）\n\n")
            f.write("| 参数组 | hit | primary_hit | miss 明细 |\n|---|---|---|---|\n")
            for item in sweep_rows:
                f.write(f"| {item['desc']} | {item['hit']}/{item['total']} "
                        f"| {item['primary']}/{item['total']} | {item['miss_detail']} |\n")
            if sweep_rows:
                f.write(f"\n**建议**：采用命中率最高（并列时 primary_hit 最高）的参数组，"
                        f"写回 pr_1_config.py 后重跑基线确认。\n")
    return csv_path, md_path


def _fmt(value):
    value = _finite(value)
    return f"{value:.3f}" if value is not None else ""


def run_single(images, cache_dir, out_dir, no_process=False):
    """现参数基线验证：识别（或读缓存）→ build_morphology → 对比标注。

    no_process=True 时只用已有缓存（版本指纹子目录内），缺失的图跳过。
    """
    rows = []
    for path in images:
        name = os.path.basename(path)
        stem = os.path.splitext(name)[0]
        gt, gt_raw = parse_ground_truth(name)
        cache_path = os.path.join(cache_dir, cache_version_tag(), pickle_name(path))
        if no_process and not os.path.isfile(cache_path):
            print(f"[跳过] {stem}（无版本缓存）")
            continue
        try:
            data, from_cache = identify_once(path, cache_dir)
            result = evaluate(data["columns"], data["nm_per_px"])
        except Exception as exc:
            rows.append({"file": name, "gt": gt, "labels": [], "labels_cn": [],
                         "rating": 0, "verdict": "error", "eff_thr": None,
                         "thresholds": {}, "cd_mode": None, "noise": None,
                         "included": 0, "sorted_shapes": [],
                         "classification": {}, "error": str(exc)})
            print(f"[FAIL] {name}: {type(exc).__name__}: {exc}")
            continue
        labels = result["labels"]
        verdict = match_verdict(gt, labels)
        rows.append({"file": name, "gt": gt, "labels": labels,
                     "labels_cn": result["labels_cn"], "rating": result["rating"],
                     "verdict": verdict, "eff_thr": result["eff_thr"],
                     "thresholds": result["thresholds"], "cd_mode": result["cd_mode_nm"],
                     "noise": result["noise_sigma_nm"],
                     "included": result["included_count"],
                     "sorted_shapes": result["sorted_shapes"],
                     "classification": result["classification"]})
        stars = "★" * result["rating"]
        print(f"[{'缓存' if from_cache else '识别'}] {stem} -> "
              f"{'+'.join(result['labels_cn']) or 'Normal'} {stars} | GT={gt} | {verdict}")
    total = len([r for r in rows if r["verdict"] != "error"])
    hits = sum(1 for r in rows if r["verdict"] in ("hit", "primary_hit"))
    primary = sum(1 for r in rows if r["verdict"] == "primary_hit")
    summary = (f"共 {total} 图：hit {hits}/{total}，primary_hit {primary}/{total}")
    print(summary)
    csv_path, md_path = write_report(rows, out_dir, summary=summary)
    print("报告：", csv_path)
    print("报告：", md_path)
    return rows


def run_sweep(images, cache_dir, out_dir, grid):
    """参数网格扫描：每图识别一次，逐参数组评估并汇总命中率。"""
    param_sets = build_param_sets(grid)
    print(f"参数组共 {len(param_sets)} 组 × {len(images)} 图")
    cache = {}
    for path in images:
        data, from_cache = identify_once(path, cache_dir)
        cache[path] = data
    sweep_rows = []
    for idx, overrides in enumerate(param_sets):
        def _fmt_val(x):
            if isinstance(x, dict):
                return "{" + ", ".join(f"{kk}={vv:g}" for kk, vv in sorted(x.items())) + "}"
            return f"{x:g}"

        desc = ", ".join(f"{k.replace('MORPH_', '')}={_fmt_val(v)}"
                         for k, v in sorted(overrides.items()))
        hit = primary = miss = 0
        miss_detail = []
        for path, data in cache.items():
            gt, _ = parse_ground_truth(os.path.basename(path))
            result = evaluate(data["columns"], data["nm_per_px"], overrides)
            verdict = match_verdict(gt, result["labels"])
            if verdict in ("hit", "primary_hit"):
                hit += 1
                if verdict == "primary_hit":
                    primary += 1
            elif verdict == "miss":
                miss += 1
                miss_detail.append(f"{os.path.basename(path)[:24]}→{'+'.join(result['labels_cn']) or 'Normal'}")
        sweep_rows.append({"desc": desc, "overrides": overrides, "hit": hit,
                           "primary": primary, "total": len(cache),
                           "miss_detail": "；".join(miss_detail) or "-"})
        print(f"[{idx + 1}/{len(param_sets)}] {desc} -> hit {hit}/{len(cache)}, primary {primary}/{len(cache)}")
    sweep_rows.sort(key=lambda item: (-item["hit"], -item["primary"]))
    rows = []
    for path in images:
        name = os.path.basename(path)
        gt, _ = parse_ground_truth(name)
        data = cache[path]
        result = evaluate(data["columns"], data["nm_per_px"])
        labels = result["labels"]
        rows.append({"file": name, "gt": gt, "labels": labels,
                     "labels_cn": result["labels_cn"], "rating": result["rating"],
                     "verdict": match_verdict(gt, labels), "eff_thr": result["eff_thr"],
                     "thresholds": result["thresholds"], "cd_mode": result["cd_mode_nm"],
                     "noise": result["noise_sigma_nm"],
                     "included": result["included_count"],
                     "sorted_shapes": result["sorted_shapes"],
                     "classification": result["classification"]})
    def _grid_val_desc(v):
        if isinstance(v, dict):
            return "{" + ", ".join(f"{kk}:{vv:g}" for kk, vv in sorted(v.items())) + "}"
        return f"{v:g}"
    grid_desc = "；".join(f"{k}∈{[_grid_val_desc(v) for v in vals]}"
                          for k, vals in sorted(grid.items()))
    _, md_path = write_report(rows, out_dir, summary=None, sweep_rows=sweep_rows,
                              sweep_desc=grid_desc)
    sweep_csv = os.path.join(out_dir, "sweep_summary.csv")
    with open(sweep_csv, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["params", "hit", "primary_hit", "total", "miss_detail"])
        for item in sweep_rows:
            writer.writerow([item["desc"], item["hit"], item["primary"], item["total"],
                             item["miss_detail"]])
    best = sweep_rows[0]
    print(f"\n最优参数组：{best['desc']} -> hit {best['hit']}/{best['total']}, "
          f"primary_hit {best['primary']}/{best['total']}")
    print("报告：", md_path)
    print("报告：", sweep_csv)
    return sweep_rows


def run_loocv(images, cache_dir, out_dir, grid):
    """LOOCV 留一交叉验证：检验最优参数组是否过拟合。

    对每张留出图：在其余图上选最优参数组（与 run_sweep 同排序规则），
    再用该组参数评估留出图，汇总留出图命中率；同时输出全局最优组对照。
    样本少（n<6）时结果仅作参考。
    """
    cache = {}
    for path in images:
        data, _ = identify_once(path, cache_dir)
        cache[path] = data
    param_sets = build_param_sets(grid)
    verdict_map = {}
    for overrides in param_sets:
        key = repr(sorted(overrides.items()))
        per_img = {}
        for path, data in cache.items():
            gt, _ = parse_ground_truth(os.path.basename(path))
            result = evaluate(data["columns"], data["nm_per_px"], overrides)
            per_img[path] = (gt, match_verdict(gt, result["labels"]))
        verdict_map[key] = per_img

    def _score(per_img, exclude=None):
        hit = primary = total = 0
        for path, (gt, verdict) in per_img.items():
            if exclude is not None and path == exclude:
                continue
            total += 1
            if verdict in ("hit", "primary_hit"):
                hit += 1
                if verdict == "primary_hit":
                    primary += 1
        return hit, primary, total

    rows = []
    heldout_hit = heldout_primary = heldout_total = 0
    for path in images:
        stem = os.path.splitext(os.path.basename(path))[0]
        best_key, best_score = None, (-1, -1)
        for overrides in param_sets:
            key = repr(sorted(overrides.items()))
            hit, primary, total = _score(verdict_map[key], exclude=path)
            if (hit, primary) > best_score:
                best_score, best_key = (hit, primary), key
        gt, heldout_verdict = verdict_map[best_key][path]
        hit, primary, total = _score(verdict_map[best_key])
        rows.append({"file": os.path.basename(path), "gt": gt,
                     "heldout_verdict": heldout_verdict,
                     "train_hit": f"{hit}/{total}", "best_desc": best_key})
        heldout_total += 1
        if heldout_verdict in ("hit", "primary_hit"):
            heldout_hit += 1
            if heldout_verdict == "primary_hit":
                heldout_primary += 1
        print(f"[LOOCV] {stem}: 训练最优 hit {hit}/{total} -> 留出判定 {heldout_verdict}")
    g_key, g_score = None, (-1, -1)
    for overrides in param_sets:
        key = repr(sorted(overrides.items()))
        hit, primary, total = _score(verdict_map[key])
        if (hit, primary) > g_score:
            g_score, g_key = (hit, primary), key
    g_hit, g_primary, g_total = _score(verdict_map[g_key])
    summary = (f"LOOCV 留出命中：hit {heldout_hit}/{heldout_total}，"
               f"primary_hit {heldout_primary}/{heldout_total}；"
               f"全局最优 hit {g_hit}/{g_total}，primary_hit {g_primary}/{g_total}")
    print(summary)
    csv_path = os.path.join(out_dir, "loocv_report.csv")
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "ground_truth", "heldout_verdict", "train_hit", "best_params"])
        for row in rows:
            writer.writerow([row["file"], row["gt"], row["heldout_verdict"],
                             row["train_hit"], row["best_desc"]])
    print("报告：", csv_path)
    return rows


def run_sweep2(images, cache_dir, out_dir):
    """二级细化扫描：一级网格最优组附近 ±1 档加密。"""
    base_rows = run_sweep(images, cache_dir, out_dir, default_sweep_grid())
    if not base_rows:
        return []
    best = base_rows[0]["overrides"]

    def _neighbor(values, x):
        try:
            i = values.index(x)
        except ValueError:
            return values
        lo = max(0, i - 1)
        hi = min(len(values), i + 2)
        return values[lo:hi]

    grid = default_sweep_grid()
    fine = {}
    for k, v in grid.items():
        b = best.get(k, v[0])
        vals = _neighbor(v, b)
        if b not in vals:
            vals = vals + [b]
        fine[k] = vals
    print("")
    print("== 二级细化扫描（围绕一级最优组）==")
    return run_sweep(images, cache_dir, out_dir, fine)


def subpix_sweep_grid():
    """v8.5.0 亚像素/拟合路径参数扫描网格（识别层参数）。"""
    return {
        "PROFILE_FIT_MIN_CONTRAST": [14.0, 18.0, 24.0],
        "PROFILE_FIT_MAX_RESID": [0.18, 0.22, 0.30],
        "SUBPIX_MAX_SHIFT_PX": [0.8, 1.0, 1.2],
    }


def run_sweep_subpix(images, cache_dir, out_dir):
    """亚像素参数扫描：参数影响识别结果，逐组临时改配置重新识别评估。"""
    import pr_1_config as cfg
    import pr_2_image_recognition as rec
    import pr_3_contour_calc as calc
    param_sets = build_param_sets(subpix_sweep_grid())
    print(f"亚像素参数组共 {len(param_sets)} 组 × {len(images)} 图（识别层，逐组重建）")
    sweep_rows = []
    for idx, overrides in enumerate(param_sets):
        desc = ", ".join(f"{k.replace('PROFILE_FIT_', 'fit_').replace('SUBPIX_', '')}={v:g}"
                         for k, v in sorted(overrides.items()))
        hit = primary = 0
        miss_detail = []
        with cfg.param_overrides(**overrides):
            for path in images:
                analyzed = rec.analyze_image(path)
                gt, _ = parse_ground_truth(os.path.basename(path))
                morph = calc.build_morphology(analyzed["columns"], analyzed["nm_per_px"])
                labels = (morph.get("classification") or {}).get("labels") or []
                verdict = match_verdict(gt, labels)
                if verdict in ("hit", "primary_hit"):
                    hit += 1
                    if verdict == "primary_hit":
                        primary += 1
                elif verdict == "miss":
                    miss_detail.append(os.path.basename(path)[:24])
        sweep_rows.append({"desc": desc, "overrides": overrides, "hit": hit,
                           "primary": primary, "total": len(images),
                           "miss_detail": "；".join(miss_detail) or "-"})
        print(f"[{idx + 1}/{len(param_sets)}] {desc} -> hit {hit}/{len(images)}, primary {primary}/{len(images)}")
    sweep_rows.sort(key=lambda item: (-item["hit"], -item["primary"]))
    csv_path = os.path.join(out_dir, "sweep_subpix_summary.csv")
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["params", "hit", "primary_hit", "total", "miss_detail"])
        for item in sweep_rows:
            writer.writerow([item["desc"], item["hit"], item["primary"], item["total"],
                             item["miss_detail"]])
    best = sweep_rows[0]
    print("")
    print(f"最优亚像素参数组：{best['desc']} -> hit {best['hit']}/{best['total']}, "
          f"primary_hit {best['primary']}/{best['total']}")
    print("报告：", csv_path)
    return sweep_rows


def run_sweep_layer3(images, cache_dir, out_dir, grid):
    """识别层参数扫描（L3）：逐组 param_overrides 重新识别评估（不缓存）。"""
    import pr_1_config as cfg
    import pr_2_image_recognition as rec
    import pr_3_contour_calc as calc
    param_sets = build_param_sets(grid)
    print(f"识别层参数组共 {len(param_sets)} 组 × {len(images)} 图（逐组重建）")
    sweep_rows = []
    for idx, overrides in enumerate(param_sets):
        desc = ", ".join(f"{k}={v:g}" for k, v in sorted(overrides.items()))
        hit = primary = 0
        miss_detail = []
        with cfg.param_overrides(**overrides):
            for path in images:
                try:
                    analyzed = rec.analyze_image(path)
                except Exception as exc:
                    print(f"  [FAIL] {os.path.basename(path)}: {exc}")
                    continue
                gt, _ = parse_ground_truth(os.path.basename(path))
                morph = calc.build_morphology(analyzed["columns"], analyzed["nm_per_px"])
                labels = (morph.get("classification") or {}).get("labels") or []
                verdict = match_verdict(gt, labels)
                if verdict in ("hit", "primary_hit"):
                    hit += 1
                    if verdict == "primary_hit":
                        primary += 1
                elif verdict == "miss":
                    miss_detail.append(os.path.basename(path)[:24])
        sweep_rows.append({"desc": desc, "overrides": overrides, "hit": hit,
                           "primary": primary, "total": len(images),
                           "miss_detail": "；".join(miss_detail) or "-"})
        print(f"[{idx + 1}/{len(param_sets)}] {desc} -> hit {hit}/{len(images)}, primary {primary}/{len(images)}")
    sweep_rows.sort(key=lambda item: (-item["hit"], -item["primary"]))
    csv_path = os.path.join(out_dir, "sweep_layer3_summary.csv")
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["params", "hit", "primary_hit", "total", "miss_detail"])
        for item in sweep_rows:
            writer.writerow([item["desc"], item["hit"], item["primary"], item["total"],
                             item["miss_detail"]])
    best = sweep_rows[0]
    print("")
    print(f"最优识别层参数组：{best['desc']} -> hit {best['hit']}/{best['total']}, "
          f"primary_hit {best['primary']}/{best['total']}")
    print("报告：", csv_path)
    return sweep_rows


def run_regress(images, cache_dir, out_dir, baseline_json=None):
    """回归对比：现参数结果 vs 基线 JSON（S0 生成的 8.1.0 回归基线）。

    基线结构：{文件名: {labels, labels_cn, cd_mode_nm, noise_sigma_nm,
    n_columns, columns[...]}}。对比 labels 逐位、cd/noise（0.05nm 容差）、
    柱几何（left/right/y_top/y_bottom 逐位）；有差异返回 1。
    """
    import json
    if not baseline_json:
        baseline_json = os.path.join(HERE, "_backup_v8.1.0_src", "regress_baseline_810.json")
    if not os.path.isfile(baseline_json):
        print(f"基线 JSON 不存在：{baseline_json}")
        return 1
    with open(baseline_json, encoding="utf-8") as f:
        base_map = json.load(f)
    rows = []
    diffs = 0
    total = 0
    for path in images:
        name = os.path.basename(path)
        base = base_map.get(name)
        if base is None:
            continue
        total += 1
        data, _ = identify_once(path, cache_dir)
        result = evaluate(data["columns"], data["nm_per_px"])
        diff = []
        if (result["labels"] or []) != (base.get("labels") or []):
            diff.append(f"labels: 现={result['labels']} 基线={base.get('labels')}")
        for key in ("noise_sigma_nm", "cd_mode_nm"):
            a, b = result.get(key), base.get(key)
            if (a is None) != (b is None) or (a is not None and abs(a - b) > 0.05):
                diff.append(f"{key}: 现={a} 基线={b}")
        # 柱几何逐位对比
        cur_geo = [{"left": c.get("left"), "right": c.get("right"),
                    "y_top": c.get("y_top"), "y_bottom": c.get("y_bottom")}
                   for c in data["columns"]]
        base_geo = [{"left": c.get("left"), "right": c.get("right"),
                     "y_top": c.get("y_top"), "y_bottom": c.get("y_bottom")}
                    for c in base.get("columns", [])]
        if cur_geo != base_geo:
            diff.append(f"columns: 现 {len(cur_geo)} 柱几何与基线 {len(base_geo)} 柱不一致")
        row = {"file": name, "labels": result["labels"], "diff": diff}
        if diff:
            diffs += 1
            print(f"[差异] {name}: " + "；".join(diff))
        else:
            print(f"[一致] {name}")
        rows.append(row)
    print(f"")
    print(f"回归对比：{total - diffs}/{total} 一致，{diffs} 差异（基线共 {len(base_map)} 图）")
    csv_path = os.path.join(out_dir, "regress_report.csv")
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "labels", "verdict"])
        for row in rows:
            writer.writerow([row["file"], "+".join(row["labels"]),
                             "一致" if not row["diff"] else "；".join(row["diff"])])
    print("报告：", csv_path)
    return 0 if diffs == 0 else 1


def apply_params(overrides, out_dir, dry_run=True):
    """把参数组写回 pr_1_config.py（--apply 时 dry_run=False）。

    只写 pr_1_config 中已存在的赋值行（逐行正则替换），未找到的键报错
    不写入；写前备份 pr_1_config.py 为 .bak_apply。dry_run 只打印 diff。
    v8.5.2：支持字典值（MORPH_SHAPE_CD_RATIO_BY_KEY 等）——定位
    `KEY = {` 起始行后整体替换到匹配的 `}` 行；标量行为不变。
    """
    import re
    cfg_path = os.path.join(HERE, "pr_1_config.py")
    with open(cfg_path, encoding="utf-8") as f:
        lines = f.readlines()
    pending = dict(overrides)
    new_lines = []
    changed = []
    i = 0
    while i < len(lines):
        line = lines[i]
        m = re.match(r"^(\w+)\s*=\s*[^#\n]+", line)
        if m and m.group(1) in pending:
            key = m.group(1)
            value = pending.pop(key)
            if isinstance(value, dict):
                # 字典整体替换：从本行（KEY = {）找到匹配的 } 行
                j = i
                depth = 0
                while j < len(lines):
                    depth += lines[j].count("{") - lines[j].count("}")
                    if depth <= 0 and j > i:
                        break
                    if depth == 0 and "{" in lines[j] and "}" in lines[j]:
                        break
                    j += 1
                body = [f"{key} = " + _format_dict_literal(value) + "\n"]
                new_lines.extend(body)
                changed.append((key, "".join(lines[i:j + 1]).strip(),
                                body[0].strip()))
                i = j + 1
                continue
            # 保持行尾注释
            hash_idx = line.find(" #")
            comment = line[hash_idx:].rstrip("\n") if hash_idx >= 0 else ""
            literal = repr(value)
            new_line = f"{key} = {literal}" + ("    " + comment if comment else "") + "\n"
            new_lines.append(new_line)
            changed.append((key, line.strip(), new_line.strip()))
            i += 1
        else:
            new_lines.append(line)
            i += 1
    if pending:
        print("未在 pr_1_config.py 找到赋值行（未写入）：", ", ".join(sorted(pending)))
    print(f"将写入 {len(changed)} 项：")
    for key, old, new in changed:
        print(f"  {key}: {old}  ->  {new}")
    if dry_run:
        print("（dry-run，未实际写入；加 --apply 执行写回）")
        return 0
    backup = cfg_path + ".bak_apply"
    with open(backup, "w", encoding="utf-8") as f:
        f.writelines(lines)
    with open(cfg_path, "w", encoding="utf-8") as f:
        f.writelines(new_lines)
    print(f"已写回 {cfg_path}（备份：{backup}）")
    return 0


def _format_dict_literal(value):
    """字典参数写回格式化：保持 pr_1_config 现有的多行缩进风格。"""
    items = ",\n".join(f'    "{k}": {repr(v)}' for k, v in value.items())
    return "{\n" + items + ",\n}"


def main(argv=None):
    parser = argparse.ArgumentParser(description="profile 判定验证与调参（人工标注对比）")
    parser.add_argument("--dir", default=HERE, help="图片目录（默认脚本所在目录）")
    parser.add_argument("--out", default=None, help="输出目录（默认 图片目录/validation_out）")
    parser.add_argument("--cache", default=None, help="识别缓存目录（默认 输出目录/cache）")
    parser.add_argument("--sweep", action="store_true", help="参数网格扫描")
    parser.add_argument("--sweep2", action="store_true",
                        help="二级细化扫描（一级最优附近加密）")
    parser.add_argument("--sweep-subpix", action="store_true",
                        help="v8.5.0 亚像素/拟合参数扫描（识别层，逐组重建缓存）")
    parser.add_argument("--layer", default=None, choices=("L1", "L2", "L3"),
                        help="v8.5.2 分层扫描：L1 分类标量 / L2 分类别 dict / L3 识别层")
    parser.add_argument("--loocv", action="store_true",
                        help="留一交叉验证：检验最优参数组是否过拟合")
    parser.add_argument("--regress", action="store_true",
                        help="与 8.1.0 回归基线 JSON 对比（判定/量值差异）")
    parser.add_argument("--regress-baseline", default=None,
                        help="回归基线 JSON 路径（默认 _backup_v8.1.0_src/regress_baseline_810.json）")
    parser.add_argument("--apply", default=None, metavar="JSON",
                        help="把扫描最优参数组写回 pr_1_config.py（JSON 为参数组文件或 '-' 读 stdin）")
    parser.add_argument("--apply-dry", default=None, metavar="JSON",
                        help="只打印 --apply 的写回 diff，不实际写入")
    parser.add_argument("--no-process", action="store_true",
                        help="只用已有缓存，不重新识别（缓存缺失的图跳过）")
    args = parser.parse_args(argv)

    root = os.path.abspath(args.dir)
    out_dir = os.path.abspath(args.out) if args.out else os.path.join(root, "validation_out")
    cache_dir = os.path.abspath(args.cache) if args.cache else os.path.join(out_dir, "cache")
    images = collect_images(root)
    if not images:
        print(f"目录中没有图片：{root}")
        return 1
    print(f"待验证 {len(images)} 张图（人工标注来自文件名末尾）")
    if args.apply or args.apply_dry:
        import json as _json
        spec = args.apply or args.apply_dry
        if spec.strip() == "-":
            overrides = _json.load(sys.stdin)
        else:
            with open(spec, encoding="utf-8") as f:
                overrides = _json.load(f)
        return apply_params(overrides, out_dir, dry_run=bool(args.apply_dry))
    if args.regress:
        return run_regress(images, cache_dir, out_dir, args.regress_baseline)
    if args.layer:
        # L3 为识别层参数：逐组临时覆盖重新识别（同 run_sweep_subpix 路径）
        if args.layer == "L3":
            run_sweep_layer3(images, cache_dir, out_dir, layered_grid("L3"))
        else:
            run_sweep(images, cache_dir, out_dir, layered_grid(args.layer))
    elif args.loocv:
        run_loocv(images, cache_dir, out_dir, default_sweep_grid())
    elif args.sweep2:
        run_sweep2(images, cache_dir, out_dir)
    elif args.sweep_subpix:
        run_sweep_subpix(images, cache_dir, out_dir)
    elif args.sweep:
        run_sweep(images, cache_dir, out_dir, default_sweep_grid())
    else:
        run_single(images, cache_dir, out_dir, no_process=args.no_process)
    return 0


if __name__ == "__main__":
    sys.exit(main())
