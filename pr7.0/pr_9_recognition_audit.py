# -*- coding: utf-8 -*-
"""pr_9_recognition_audit -- 识别体检脚本（测试工具，不随 EXE 打包）。

对文件夹内全部图片批量识别一次并按柱级/图级旗标体检：
  · FAIL    零柱 / 识别异常 / detection_warning 非空 / build_morphology 无纳入柱
  · SUSPECT 有柱但存在弱证据来源、宽度离群、edge_support 不足等旗标
  · OK      无旗标
体检结论落 audit_report.csv / audit_summary.md，FAIL/SUSPECT 图可加
--process-steps 生成 step1~10 过程图供人工核对漏柱与柱形贴合。

与 pr_8 的分工：pr_8 面向判定（labels vs 文件名 GT）调参；本脚本面向识别层
（柱数、柱形、证据来源），不依赖 GT 标注，备用/ 无标注图同样适用。
复用 pr_8 的 collect_images / pickle_name；识别缓存自建 audit_cache/（额外
保存 detected_count / warning / excluded_count / candidate 信息，与 pr_8
缓存内容不同，不共用目录）。

用法：
  python pr_9_recognition_audit.py                     # 默认扫描脚本目录 + 备用/
  python pr_9_recognition_audit.py --dirs <目录1> <目录2>
  python pr_9_recognition_audit.py --process-steps     # 对 FAIL/SUSPECT 图生成过程图
  python pr_9_recognition_audit.py --overrides KEY=v,KEY2=v2   # 参数快速验证
  python pr_9_recognition_audit.py --diff <旧audit_report.csv> # 与上代体检对比
仅使用当前 Python 环境的 NumPy / OpenCV，不联网、不下载。
"""

import argparse
import csv
import hashlib
import json
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from pr_1_config import (APP_VERSION, MIN_COLUMN_HEIGHT,  # noqa: E402
                         MIN_AVG_WIDTH, MIN_ASPECT_RATIO)
from pr_8_profile_validation import collect_images, pickle_name  # noqa: E402

# 弱证据来源旗标：这些 bottom/top_source 表示该侧边界不是强梯度证据定位。
# base_reference（柱外衬底亮带参照）不算弱证据——它是与侧壁梯度不同的有效
# 证据源，衬底亮带场景下比弱梯度 DP 更准，故 v8.5.2 起移出旗标名单
# （仍记录在 audit_report 的 per_column 明细中供人工查看）。
WEAK_SOURCES = {"binary_fallback", "top_weak_keep_seed"}
# 纳入 baseline 的 edge_support 门槛（与 pr_3 纳入条件一致，单一来源 pr_1_config）
from pr_1_config import EDGE_SUPPORT_GATE  # noqa: E402
# 柱宽离群判定：|w − 中位宽| > 离群比例 × 中位宽（粘连/分裂征兆）
WIDTH_OUTLIER_RATIO = 0.5


def cache_version_tag():
    """体检识别缓存版本指纹：v8.5.2 起统一委托 pr_1_config 单一来源。"""
    import pr_1_config as cfg
    return cfg.recognition_cache_tag()


def audit_identify(image_path, cache_dir):
    """识别一次并缓存（含体检扩展字段）；返回 (data, from_cache)。"""
    tag = cache_version_tag()
    versioned_dir = os.path.join(cache_dir, tag)
    os.makedirs(versioned_dir, exist_ok=True)
    cache_path = os.path.join(versioned_dir, pickle_name(image_path))
    if os.path.isfile(cache_path):
        with open(cache_path, "rb") as f:
            data = pickle.load(f)
        if isinstance(data, dict) and "columns" in data:
            return data, True
    import pr_1_config as cfg
    import pr_2_image_recognition as rec
    import pr_3_contour_calc as calc

    img, binary, aux = rec.preprocess_image(image_path, on_stage=None)
    columns, _profile = rec._detect_columns(img, binary, aux, roi_mode=False, on_stage=None)
    scale = cfg.validate_scale(cfg.read_image_scale(image_path))
    morph = calc.build_morphology(columns, scale["nm"] / scale["pixels"])
    # build_morphology 可能修改 columns（补 label 等字段），以识别原始结果为准；
    # included_count 从 morphology 取。
    data = {
        "columns": columns,
        "nm_per_px": scale["nm"] / scale["pixels"],
        "warning": aux.get("detection_warning", ""),
        "detected_count": aux.get("detected_count", len(columns)),
        "excluded_count": len(aux.get("excluded_columns", [])),
        "confidence": aux.get("detection_confidence", -1.0),
        "variant": aux.get("detection_variant", ""),
        "included_count": morph.get("included_count"),
        "noise_sigma_nm": morph.get("noise_sigma_nm"),
        "cd_mode_nm": morph.get("cd_mode_nm"),
        "labels": (morph.get("classification") or {}).get("labels") or [],
        "labels_cn": (morph.get("classification") or {}).get("labels_cn") or [],
    }
    with open(cache_path, "wb") as f:
        pickle.dump(data, f)
    return data, False


def column_flags(col, median_width):
    """单柱体检旗标列表。"""
    flags = []
    # 贴边裁切柱（clipped）外侧无侧壁，edge_support 天然偏低
    # （A69P886 P1/P5 es 0.42/0.50 是正常的裁切柱），不按完整柱门槛打旗标。
    clipped = bool(col.get("clipped"))
    es = float(col.get("edge_support") or 0.0)
    if es < EDGE_SUPPORT_GATE and not (clipped and es >= 0.35):
        flags.append(f"edge_support={col.get('edge_support'):.2f}")
    if clipped:
        flags.append("clipped")
    n_rows = len(col.get("ranges") or [])
    if n_rows < MIN_COLUMN_HEIGHT:
        flags.append(f"rows={n_rows}<{MIN_COLUMN_HEIGHT}")
    avg_w = col.get("width")
    if avg_w is not None and float(avg_w) < MIN_AVG_WIDTH:
        flags.append(f"width={float(avg_w):.1f}<{MIN_AVG_WIDTH}")
    if median_width and avg_w is not None:
        if abs(float(avg_w) - median_width) > WIDTH_OUTLIER_RATIO * median_width:
            flags.append(f"width_outlier({float(avg_w):.1f} vs med {median_width:.1f})")
    if col.get("ranges_subpix") is None:
        flags.append("subpix=None")
    for side in ("top_source", "bottom_source"):
        src = col.get(side) or ""
        if src in WEAK_SOURCES:
            flags.append(f"{side}={src}")
    height = 0.0
    try:
        height = float(col.get("y_bottom")) - float(col.get("y_top"))
    except (TypeError, ValueError):
        flags.append("no_y_range")
    if height > 0 and avg_w and height / max(1.0, float(avg_w)) < MIN_ASPECT_RATIO:
        flags.append(f"aspect={height / max(1.0, float(avg_w)):.2f}<{MIN_ASPECT_RATIO}")
    return flags


def audit_image(data):
    """对单图识别结果体检，返回 (verdict, per_column_flags, image_flags)。"""
    columns = data.get("columns") or []
    image_flags = []
    if data.get("warning"):
        image_flags.append("warning: " + data["warning"])
    if data.get("included_count") == 0:
        image_flags.append("included_count=0")
    if data.get("noise_sigma_nm") is None:
        image_flags.append("noise_sigma_nm=None")
    per_column = []
    widths = [float(c["width"]) for c in columns
              if c.get("width") is not None and np.isfinite(float(c["width"]))]
    median_width = float(np.median(widths)) if widths else 0.0
    for col in columns:
        flags = column_flags(col, median_width)
        per_column.append({"label": col.get("label"), "flags": flags,
                           "width": col.get("width"),
                           "edge_support": col.get("edge_support"),
                           "top_source": col.get("top_source"),
                           "bottom_source": col.get("bottom_source"),
                           "n_rows": len(col.get("ranges") or [])})
    if not columns:
        image_flags.append("columns=0")
        return "FAIL", per_column, image_flags
    if image_flags:
        return "FAIL", per_column, image_flags
    suspect_cols = [pc for pc in per_column if pc["flags"]]
    if suspect_cols:
        image_flags.append(f"{len(suspect_cols)}/{len(columns)} 柱有旗标")
        return "SUSPECT", per_column, image_flags
    return "OK", per_column, image_flags


def parse_overrides(spec):
    """'KEY=v,KEY2=v2' → {KEY: value}；值尽量转 int/float/bool。"""
    overrides = {}
    if not spec:
        return overrides
    import pr_1_config as cfg
    for item in spec.split(","):
        if "=" not in item:
            raise ValueError(f"--overrides 项格式错误（应为 KEY=v）：{item}")
        key, _, raw = item.partition("=")
        key, raw = key.strip(), raw.strip()
        if not hasattr(cfg, key):
            raise ValueError(f"--overrides：pr_1_config 无此参数：{key}")
        old = getattr(cfg, key)
        if isinstance(old, bool):
            value = raw.lower() in ("1", "true", "yes", "on")
        elif isinstance(old, (int, float)):
            value = type(old)(raw) if not isinstance(old, float) else float(raw)
        else:
            value = raw
        overrides[key] = value
    return overrides


def main(argv=None):
    parser = argparse.ArgumentParser(description="识别体检（柱数/柱形/证据来源，不依赖 GT）")
    parser.add_argument("--dirs", nargs="*", default=None,
                        help="图片目录列表（默认：脚本目录 + 脚本目录/备用）")
    parser.add_argument("--out", default=None, help="输出目录（默认 图片目录/audit_out）")
    parser.add_argument("--process-steps", action="store_true",
                        help="对 FAIL/SUSPECT 图生成 step1~10 过程图")
    parser.add_argument("--overrides", default=None, metavar="K=V,K2=V2",
                        help="临时覆盖 pr_1_config 识别参数（快速验证，不写回）")
    parser.add_argument("--diff", default=None, metavar="OLD_CSV",
                        help="与上一代 audit_report.csv 对比柱数/旗标变化")
    parser.add_argument("--all-steps", action="store_true",
                        help="对全部图生成过程图（默认只对 FAIL/SUSPECT）")
    parser.add_argument("--no-process", action="store_true",
                        help="只用已有缓存，缺失的图跳过")
    args = parser.parse_args(argv)

    overrides = parse_overrides(args.overrides)

    root_default = os.path.abspath(args.dirs[0]) if args.dirs else HERE
    dirs = [os.path.abspath(d) for d in args.dirs] if args.dirs else [
        HERE, os.path.join(HERE, "备用")]
    out_dir = os.path.abspath(args.out) if args.out else os.path.join(root_default, "audit_out")
    cache_dir = os.path.join(out_dir, "audit_cache")

    images = []
    for d in dirs:
        images.extend(collect_images(d))
    if not images:
        print(f"目录中没有图片：{dirs}")
        return 1
    print(f"待体检 {len(images)} 张图（来自 {len(dirs)} 个目录）")

    import pr_1_config as cfg

    rows = []
    step_dirs = {}
    if overrides:
        ctx = cfg.param_overrides(**overrides)
        ctx.__enter__()
        print(f"参数覆盖生效：{overrides}")
    try:
        for path in images:
            name = os.path.basename(path)
            if args.no_process:
                cache_path = os.path.join(cache_dir, cache_version_tag(), pickle_name(path))
                if not os.path.isfile(cache_path):
                    print(f"[跳过] {name}（无版本缓存）")
                    continue
            try:
                data, from_cache = audit_identify(path, cache_dir)
                verdict, per_column, image_flags = audit_image(data)
            except Exception as exc:
                rows.append({"dir": os.path.dirname(path), "file": name, "verdict": "FAIL",
                             "n_columns": 0, "detected": 0, "excluded": 0, "included": 0,
                             "flags": f"exception: {type(exc).__name__}: {exc}",
                             "labels": "", "confidence": "", "variant": ""})
                print(f"[FAIL] {name}: {type(exc).__name__}: {exc}")
                continue
            flags_all = "; ".join(image_flags)
            col_detail = " | ".join(
                f"PR{pc['label']}[{','.join(pc['flags'])}]" if pc["flags"] else ""
                for pc in per_column if pc["flags"])
            rows.append({"dir": os.path.dirname(path), "file": name, "verdict": verdict,
                         "n_columns": len(data["columns"]),
                         "detected": data.get("detected_count", 0),
                         "excluded": data.get("excluded_count", 0),
                         "included": data.get("included_count"),
                         "flags": flags_all + ((" || " + col_detail) if col_detail else ""),
                         "labels": "+".join(data.get("labels") or []),
                         "confidence": data.get("confidence"),
                         "variant": data.get("variant", "")})
            tag = "[缓存]" if from_cache else "[识别]"
            print(f"{tag} {name} -> {verdict} 柱数={len(data['columns'])} "
                  f"(detected={data.get('detected_count')}, excluded={data.get('excluded_count')})"
                  + (f" | {'; '.join(image_flags)}" if image_flags else ""))
            if ((args.process_steps or args.all_steps) and not from_cache and (
                    args.all_steps or verdict in ("FAIL", "SUSPECT"))):
                import pr_2_image_recognition as rec
                try:
                    step_dir = rec.process_image(path)
                    step_dirs[name] = step_dir
                    print(f"    过程图：{step_dir}")
                except Exception as exc:
                    print(f"    过程图生成失败：{type(exc).__name__}: {exc}")
    finally:
        if overrides:
            ctx.__exit__(None, None, None)

    # ---- 汇总输出 ----
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "audit_report.csv")
    headers = ["dir", "file", "verdict", "n_columns", "detected", "excluded", "included",
               "flags", "labels", "confidence", "variant"]
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    n_fail = sum(1 for r in rows if r["verdict"] == "FAIL")
    n_suspect = sum(1 for r in rows if r["verdict"] == "SUSPECT")
    n_ok = sum(1 for r in rows if r["verdict"] == "OK")
    md_path = os.path.join(out_dir, "audit_summary.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# 识别体检报告\n\n")
        f.write(f"共 {len(rows)} 图：OK {n_ok}，SUSPECT {n_suspect}，FAIL {n_fail}\n\n")
        f.write("| 文件 | 判定 | 保留柱 | detected | excluded | 纳入 | 旗标 | 程序labels |\n")
        f.write("|---|---|---|---|---|---|---|---|\n")
        for row in rows:
            f.write(f"| {row['file']} | {row['verdict']} | {row['n_columns']} "
                    f"| {row['detected']} | {row['excluded']} | {row['included']} "
                    f"| {row['flags']} | {row['labels']} |\n")
        if step_dirs:
            f.write("\n## 生成过程图的图\n\n")
            for name, step_dir in step_dirs.items():
                f.write(f"- {name} → `{step_dir}`\n")

    # ---- diff 对比 ----
    if args.diff and os.path.isfile(args.diff):
        with open(args.diff, encoding="utf-8-sig") as f:
            old_rows = {r["file"]: r for r in csv.DictReader(f)}
        diffs = []
        for row in rows:
            old = old_rows.get(row["file"])
            if old is None:
                continue
            for key in ("verdict", "n_columns"):
                if str(old.get(key)) != str(row[key]):
                    diffs.append(f"{row['file']}: {key} {old.get(key)} -> {row[key]}")
        if diffs:
            print("\n== 与上代体检差异 ==")
            for line in diffs:
                print("  " + line)
            with open(os.path.join(out_dir, "audit_diff.txt"), "w", encoding="utf-8") as f:
                f.write("\n".join(diffs))
        else:
            print("\n与上代体检无差异")

    print(f"\n汇总：OK {n_ok} / SUSPECT {n_suspect} / FAIL {n_fail}（共 {len(rows)}）")
    print("报告：", csv_path)
    print("报告：", md_path)
    return 0  # 体检脚本本身不因 FAIL 退出非零


if __name__ == "__main__":
    sys.exit(main())
