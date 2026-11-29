# -*- coding: utf-8 -*-
"""pr_6_main -- 主入口：离线打包（PyInstaller）与 GUI 启动。

职责：
1. ``python pr_6_main.py --build-exe`` 以当前解释器离线打包 GUI 程序；
   hiddenimports 显式列出全部 pr_* 生产模块（拆分后不再单文件）。
   源码先复制到本地临时目录再构建，规避 UNC 网络盘上 PyInstaller
   写数万临时文件导致的缓慢/失败；完成后拷回 dist。
   打包前用 PIL 现场生成应用图标（app_icon.ico，缺失或 PIL 不可用时
   跳过 --icon，不阻塞打包）。
2. ``python pr_6_main.py`` / ``python pr_6_main.py --selftest`` 启动 GUI 或自检。
"""

import argparse
import csv
import hashlib
import itertools
import json
import os
import pickle
import shutil
import sys
import time

import numpy as np
from pr_2_image_recognition import collect_images
from pr_1_config import (PROFILE_CLASSES, EDGE_SUPPORT_GATE, MIN_COLUMN_HEIGHT, MIN_AVG_WIDTH,
                         MIN_ASPECT_RATIO, parse_ground_truth, recognition_cache_tag as cache_version_tag)
HERE = os.path.dirname(os.path.abspath(__file__))

from pr_1_config import APP_TITLE, APP_VERSION, EXE_NAME


def ensure_app_icon(target_dir):
    """在 target_dir 下生成/复用 app_icon.ico，返回图标路径或 None。

    幂等：目标文件已存在且非空时直接复用（支持手动替换图标后重新打包）。
    生成全程 try/except：PIL 缺失或写入失败时返回 None，打包继续。
    """
    from pathlib import Path

    target_dir = Path(target_dir)
    icon_path = target_dir / "app_icon.ico"
    try:
        if icon_path.is_file() and icon_path.stat().st_size > 0:
            return icon_path
    except OSError:
        pass
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        print("提示：PIL 不可用，跳过图标生成（打包继续，EXE 使用默认图标）。")
        return None
    try:
        size = 256
        img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        # 深蓝灰圆角底板
        draw.rounded_rectangle([8, 8, 247, 247], radius=40, fill=(30, 41, 59, 255))
        # 白色柱状剖面轮廓：T-top 柱形（顶部略宽的台面 + 竖直侧壁 + 底部）
        # 归一化坐标基于 256 画布，居中构图
        left, right = 88, 168          # 柱身两侧
        top, bottom = 64, 196          # 柱顶/柱底
        cap_l, cap_r = 74, 182         # 顶部 cap（T-top 横杠）
        cap_h = 22
        body = (236, 240, 246, 255)    # 近白柱身
        draw.rectangle([cap_l, top, cap_r, top + cap_h], fill=body)          # 顶部横杠
        draw.polygon([(left, top + cap_h), (right, top + cap_h),
                      (right - 6, bottom), (left + 6, bottom)], fill=body)   # 柱身（微内收）
        # 两侧细灰虚线示意轮廓边界
        edge = (148, 163, 184, 255)
        for yy in range(top + cap_h + 12, bottom - 8, 22):
            draw.line([(left - 12, yy), (left - 12, yy + 10)], fill=edge, width=3)
            draw.line([(right + 12, yy), (right + 12, yy + 10)], fill=edge, width=3)
        # 底部基线（衬底界面）
        draw.line([(40, bottom + 12), (215, bottom + 12)], fill=(226, 232, 240, 255), width=6)
        img.save(str(icon_path), format="ICO",
                 sizes=[(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
        return icon_path
    except (OSError, ValueError) as exc:
        print("提示：图标生成失败（" + str(exc) + "），打包继续，EXE 使用默认图标。")
        return None


def build_standalone_exe():
    """以当前解释器离线打包 GUI；不下载、不安装任何依赖。"""
    import importlib.util
    import shutil
    import subprocess
    import tempfile
    from pathlib import Path

    required = {"numpy": "NumPy", "cv2": "OpenCV", "tkinter": "Tkinter",
                "PyInstaller": "PyInstaller"}
    # Matplotlib 为可选依赖——pr_4/pr_5 已做降级处理，缺失时
    # 只是 Baseline 对比图与直线量测剖面不可用，识别与 profile 判定完整。
    optional = {"matplotlib": "Matplotlib（Baseline 对比图 / 直线量测灰度剖面）"}
    missing = [label for module, label in required.items() if importlib.util.find_spec(module) is None]
    if missing:
        print("无法离线打包，当前 Python 环境缺少：" + "、".join(missing))
        print("请先从离线安装介质安装依赖，或直接使用已打包的 EXE。程序不会联网安装。")
        return 1
    missing_opt = [label for module, label in optional.items() if importlib.util.find_spec(module) is None]
    if missing_opt:
        print("提示：缺少可选依赖 " + "、".join(missing_opt) +
              "，打包出的程序中对应绘图功能将不可用（识别与判定不受影响）；"
              "在装有该依赖的环境重新打包即可获得完整功能。")
    # numpy>=1.24 即可打包运行（cv2/matplotlib 兼容）；不强制 2.x。
    try:
        source = Path(__file__).resolve()
    except (OSError, PermissionError):
        # UNC 网络路径上 resolve 可能失败（WinError 59/5），退回普通绝对路径。
        source = Path(os.path.abspath(__file__))
    project_dir = source.parent
    output = project_dir / "dist"
    temp_dir = Path(tempfile.mkdtemp(prefix="pr_build_"))
    try:
        # 在本地临时目录构建，规避 UNC 共享上 PyInstaller 的慢/失败。
        for py in sorted(project_dir.glob("pr_*.py")):
            shutil.copy2(py, temp_dir / py.name)
        local_source = temp_dir / source.name
        build_dir = temp_dir / "build"
        build_dir.mkdir(exist_ok=True)
        version_file = build_dir / "version_info.txt"
        # PyInstaller 要求 filevers/prodvers 恰好 4 段（三段式版本号补零到 4 段）。
        parts = [int(v) for v in APP_VERSION.split(".")]
        version_tuple = tuple((parts + [0, 0, 0, 0])[:4])
        version_file.write_text(
            "VSVersionInfo(ffi=FixedFileInfo(filevers=" + repr(version_tuple) +
            ", prodvers=" + repr(version_tuple) + ", mask=0x3f, flags=0x0, OS=0x40004, "
            "fileType=0x1, subtype=0x0, date=(0, 0)), kids=[StringFileInfo([StringTable('040904B0', ["
            f"StringStruct('FileDescription', '{APP_TITLE}'), StringStruct('FileVersion', '{APP_VERSION}'), "
            f"StringStruct('ProductName', 'PR profile analyzer'), StringStruct('ProductVersion', '{APP_VERSION}')"
            "])]), VarFileInfo([VarStruct('Translation', [1033, 1200])])])", encoding="utf-8")
        local_dist = temp_dir / "dist"
        command = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--onefile", "--windowed",
                   "--noupx", "--name", EXE_NAME, "--version-file", str(version_file),
                   "--distpath", str(local_dist), "--workpath", str(build_dir),
                   "--specpath", str(build_dir)]
        for module in ("scipy", "pandas", "IPython", "pytest", "torch", "PyQt5", "PyQt6", "PySide6"):
            command.extend(["--exclude-module", module])
        # 拆分后为多模块：显式把 pr_* 收进 onefile。
        for module in ("pr_1_config", "pr_2_image_recognition", "pr_3_contour_calc",
                       "pr_4_contour_compare", "pr_5_gui"):
            command.extend(["--hidden-import", module])
        # 应用图标：本地临时目录生成（规避 UNC 写入），成功才加 --icon。
        icon = ensure_app_icon(temp_dir)
        if icon is not None:
            command.extend(["--icon", str(icon)])
            try:
                shutil.copy2(icon, project_dir / "app_icon.ico")
            except OSError as exc:
                print("提示：图标拷回项目目录失败（" + str(exc) + "），仅本次打包使用。")
        print("仅使用当前 PY 文件离线打包（本地临时目录），输出：" + str(output), flush=True)
        result = subprocess.run(command + [str(local_source)], cwd=str(temp_dir), check=False)
        if result.returncode == 0:
            exe_file = local_dist / (EXE_NAME + ".exe")
            if not exe_file.is_file():
                print("打包未生成预期 EXE：" + str(exe_file))
                return 1
            output.mkdir(parents=True, exist_ok=True)
            final_exe = output / exe_file.name
            shutil.copy2(exe_file, final_exe)
            print("打包完成：" + str(final_exe))
        return result.returncode
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


# 标签验证与参数扫描
LABEL_CN = dict(PROFILE_CLASSES)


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
    stat = os.stat(image_path)
    identity = f"{os.path.normcase(os.path.abspath(image_path))}|{stat.st_size}|{stat.st_mtime_ns}"
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()[:24] + ".pkl"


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
                          for key in ("t_top_nm", "top_rounding_nm", "top_loss_nm",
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
        verdict = match_verdict(gt, labels) if result["included_count"] else "unassessable"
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


def validation_main(argv=None):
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


# 轮廓质量审计
WEAK_SOURCES = {"binary_fallback", "top_weak_keep_seed"}
# 纳入 baseline 的 edge_support 门槛（与 pr_3 纳入条件一致，单一来源 pr_1_config）
# 柱宽离群判定：|w − 中位宽| > 离群比例 × 中位宽（粘连/分裂征兆）
WIDTH_OUTLIER_RATIO = 0.5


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


def audit_main(argv=None):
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
        if os.path.isdir(d):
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


# 配对导出
BACKUP_DIR_NAME = "备用"


def clear_outputs(out_dir):
    """清空输出目录旧识别图与索引（只删这两类，不动原图）。"""
    removed = 0
    if os.path.isdir(out_dir):
        for name in os.listdir(out_dir):
            if name == "索引.csv" or (name.endswith("_result.png")):
                try:
                    os.remove(os.path.join(out_dir, name))
                    removed += 1
                except OSError:
                    pass
    os.makedirs(out_dir, exist_ok=True)
    return removed


def unique_names(path, used):
    stem, ext = os.path.splitext(os.path.basename(path))
    base = stem
    suffix = 1
    while base.casefold() in used:
        suffix += 1
        base = f"{stem}__{suffix}"
    used.add(base.casefold())
    return base + ext, base + "_result.png"


def export_main(argv=None):
    parser = argparse.ArgumentParser(description="批量导出原图+识别图成对到同一文件夹")
    parser.add_argument("--dirs", nargs="*", default=None,
                        help="图片目录列表（默认：脚本目录 + 备用/）")
    parser.add_argument("--out", default=None,
                        help="输出目录（默认：脚本目录/识别结果图）")
    args = parser.parse_args(argv)

    import pr_2_image_recognition as rec
    import pr_3_contour_calc as calc

    dirs = [os.path.abspath(d) for d in args.dirs] if args.dirs else [
        HERE, os.path.join(HERE, BACKUP_DIR_NAME)]
    out_dir = os.path.abspath(args.out) if args.out else os.path.join(HERE, "识别结果图")
    removed = clear_outputs(out_dir)
    if removed:
        print(f"已清空旧输出 {removed} 个文件")
    cache_dir = os.path.join(HERE, "audit_out", "audit_cache")

    images = []
    for d in dirs:
        if os.path.isdir(d):
            images.extend(collect_images(d))
    # 防自拾取：--dirs 指向上次输出目录时过滤掉其中的图片
    images = [p for p in images
              if os.path.dirname(os.path.abspath(p)) != os.path.abspath(out_dir)]
    # 同名去重（同目录重复传入时）
    seen, uniq_images = set(), []
    for p in images:
        key = os.path.normcase(os.path.abspath(p))
        if key not in seen:
            seen.add(key)
            uniq_images.append(p)
    images = uniq_images
    if not images:
        print(f"目录中没有图片：{dirs}")
        return 1
    print(f"待导出 {len(images)} 张图 -> {out_dir}")

    used = set()
    rows = []
    ok_list, fail_list = [], []
    for path in images:
        name = os.path.basename(path)
        dir_tag = BACKUP_DIR_NAME if os.path.dirname(os.path.abspath(path)) != os.path.abspath(
            args.dirs[0] if args.dirs else HERE) else "主"
        t0 = time.time()
        try:
            data, from_cache = audit_identify(path, cache_dir)
            columns = data["columns"]
            nm_per_px = data["nm_per_px"]
            # 取与识别坐标对齐的图（识别轮廓即在此图上检测）
            img, _binary, _aux = rec.preprocess_image(path, on_stage=None)
            # 重算分类构造横幅（与 export_detection_outputs 公共函数一致）
            morph = calc.build_morphology(columns, nm_per_px)
            banner = rec.banner_from_morphology(morph)
            px = calc.render_main_image(img, columns, 1.0, banner=banner)
            src_name, res_name = unique_names(path, used)
            shutil.copy2(path, os.path.join(out_dir, src_name))
            res_path = os.path.join(out_dir, res_name)
            if not rec.imwrite_unicode(res_path, px):
                raise OSError(f"写入失败：{res_path}")
            dt = time.time() - t0
            ok_list.append(res_name)
            labels_cn = "+".join(data.get("labels_cn") or [])
            rating = data.get("rating") or (morph.get("classification") or {}).get("rating") or 0
            gt_key, _gt_hit = parse_ground_truth(name)
            rows.append({
                "原图文件名": src_name,
                "识别图文件名": res_name,
                "目录": dir_tag,
                "柱数": len(columns),
                "纳入数": data.get("included_count"),
                "程序判定": labels_cn,
                "GT": gt_key or "",
                "星级": "★" * int(rating) if rating else "0",
                "缓存": "是" if from_cache else "否",
                "耗时s": f"{dt:.2f}",
            })
            print(f"[OK] {src_name} + {res_name}（柱数={len(columns)}, 判定={labels_cn or '-'}, "
                  f"{'缓存' if from_cache else '识别'} {dt:.1f}s）")
        except Exception as exc:
            fail_list.append(name)
            print(f"[失败] {name}: {type(exc).__name__}: {exc}")

    # ---- 索引.csv ----
    if rows:
        csv_path = os.path.join(out_dir, "索引.csv")
        headers = ["原图文件名", "识别图文件名", "目录", "柱数", "纳入数",
                   "程序判定", "GT", "星级", "缓存", "耗时s"]
        with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=headers)
            writer.writeheader()
            for row in rows:
                writer.writerow(row)
        print(f"索引：{csv_path}")

    print(f"\n汇总：成功 {len(ok_list)} / 失败 {len(fail_list)}（共 {len(images)}）")
    for item in fail_list:
        print("  失败：", item)
    print("输出文件夹：", out_dir)
    return 0 if not fail_list else 1


def batch_main(argv):
    parser = argparse.ArgumentParser(description="识别指定文件夹内全部图片，逐图保存结果和十步说明。")
    parser.add_argument("folder", nargs="?", default=HERE, help="图片所在目录")
    args = parser.parse_args(argv)
    if not os.path.isdir(args.folder):
        parser.error(f"图片目录不存在：{args.folder}")
    from pr_2_image_recognition import process_image
    from pr_3_contour_calc import classification_text

    paths = collect_images(args.folder)
    if not paths:
        print("文件夹内没有可识别的图片")
        return 1
    failures = 0
    for index, path in enumerate(paths, 1):
        try:
            payload = process_image(path)
            morph = payload["stats"]["morphology"]
            print(f"[{index}/{len(paths)}] {os.path.basename(path)}  "
                  f"{morph['included_count']}/{len(payload['columns'])} 个完整结构纳入，"
                  f"{classification_text(morph['classification'])}", flush=True)
        except Exception as exc:
            failures += 1
            print(f"[失败] {path}  {exc}", file=sys.stderr, flush=True)
    return int(failures > 0)


def main():
    args = sys.argv[1:]
    commands = {"--batch": batch_main, "--validate": validation_main,
                "--audit": audit_main, "--export": export_main}
    if args and args[0] in commands:
        raise SystemExit(commands[args[0]](args[1:]))
    if args in (["-h"], ["--help"]):
        print("python pr_6_main.py [--batch 文件夹 | --validate | --audit | --export | --selftest | --build-exe]")
        return
    if "--build-exe" in args and not getattr(sys, "frozen", False):
        raise SystemExit(build_standalone_exe())
    from pr_5_gui import gui_main
    gui_main()


if __name__ == "__main__":
    main()
