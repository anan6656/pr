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

import os
import sys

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


def main():
    if "--build-exe" in sys.argv[1:] and not getattr(sys, "frozen", False):
        raise SystemExit(build_standalone_exe())

    from pr_5_gui import gui_main
    gui_main()


if __name__ == "__main__":
    main()
