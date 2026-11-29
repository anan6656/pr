# -*- coding: utf-8 -*-
"""pr_10_export_results -- 批量导出原图+识别图到同一文件夹（测试工具，不随 EXE 打包）。

对脚本目录 + 备用/ 的全部图片批量识别并 judge profile，把【原图 .tif】与
【识别结果图】成对平铺写入 <脚本目录>/识别结果图/：
  · 原图：shutil.copy2 原样复制（字节级保真，保留元数据）
  · 识别图：{stem}_result.png（半透明填充 + 轮廓 + PR{n} 标签 + 坐标轴 +
    顶部 profile 分类横幅：分类 + 星级 + 各类柱计数）
  · 索引.csv：原图文件名 | 识别图文件名 | 目录 | 柱数 | 纳入数 | 程序判定 |
    GT | 星级 | 缓存 | 耗时s
成对关系靠命名配对（X.tif ↔ X_result.png），资源管理器排序天然相邻。
运行开始清空输出目录旧 *_result.png 与 索引.csv，重复运行输出不翻倍。

识别复用 pr_9 的 audit_identify（pickle 缓存，识别过的图秒级返回）；横幅
经 pr_2.banner_from_morphology 构造，与 export_detection_outputs 一致。

用法：
  python pr_10_export_results.py                # 默认导出全部 29 张
  python pr_10_export_results.py --dirs <目录...> --out <目录>
仅使用当前 Python 环境的 NumPy / OpenCV，不联网、不下载。
"""

import argparse
import csv
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from pr_8_profile_validation import collect_images  # noqa: E402
from pr_1_config import parse_ground_truth  # noqa: E402

# 备用目录名（与 pr_9 默认一致）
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


def unique_names(stem, used, dir_tag):
    """平铺命名消歧：stem 冲突时加目录来源后缀。返回 (原图名, 识别图名)。"""
    base = stem
    if base in used and used[base] != dir_tag:
        base = f"{stem}__{dir_tag}"
    used[base] = dir_tag
    return f"{base}.tif", f"{base}_result.png"


def main(argv=None):
    parser = argparse.ArgumentParser(description="批量导出原图+识别图成对到同一文件夹")
    parser.add_argument("--dirs", nargs="*", default=None,
                        help="图片目录列表（默认：脚本目录 + 备用/）")
    parser.add_argument("--out", default=None,
                        help="输出目录（默认：脚本目录/识别结果图）")
    args = parser.parse_args(argv)

    import pr_9_recognition_audit as pr9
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
        images.extend(p for p in collect_images(d)
                      if os.path.abspath(p) != os.path.abspath(d)
                      or True)  # collect_images 只返回文件，此处保持原样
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

    used = {}  # stem -> dir_tag（平铺命名消歧）
    rows = []
    ok_list, fail_list = [], []
    for path in images:
        name = os.path.basename(path)
        dir_tag = BACKUP_DIR_NAME if os.path.dirname(os.path.abspath(path)) != os.path.abspath(
            args.dirs[0] if args.dirs else HERE) else "主"
        t0 = time.time()
        try:
            data, from_cache = pr9.audit_identify(path, cache_dir)
            columns = data["columns"]
            nm_per_px = data["nm_per_px"]
            # 取与识别坐标对齐的图（识别轮廓即在此图上检测）
            img, _binary, _aux = rec.preprocess_image(path, on_stage=None)
            # 重算分类构造横幅（与 export_detection_outputs 公共函数一致）
            morph = calc.build_morphology(columns, nm_per_px)
            banner = rec.banner_from_morphology(morph)
            px = calc.render_main_image(img, columns, 1.0, banner=banner)
            src_name, res_name = unique_names(os.path.splitext(name)[0], used, dir_tag)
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


if __name__ == "__main__":
    sys.exit(main())
