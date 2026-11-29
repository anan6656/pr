# -*- coding: utf-8 -*-
"""pr_5_gui -- 前端 UI 层：Tkinter 主界面、帮助窗口与 Baseline 对比窗口。

依赖方向（单向）：
pr_1_config -> pr_2_image_recognition -> pr_3_contour_calc -> pr_4_contour_compare -> 本模块。
运行时可变参数通过 ``_sync_param`` 同步到所有已导入该参数的模块
（``core`` 即 ``pr_1_config``），保持参数修改全模块生效。
"""

import contextlib
import copy
from pathlib import Path
import json
import math
import os
import queue
import shutil
import sys
import threading
import traceback

import tkinter as tk
from tkinter import ttk, messagebox, filedialog

import cv2
import numpy as np

import pr_1_config as core
from pr_1_config import (
    ABOUT_HELP,
    APP_TITLE,
    BASELINE_HELP,
    FILE_TAG_HELP,
    FORMULA_HELP,
    MATPLOTLIB_AVAILABLE,
    MORPHOMETRY,
    MORPHOLOGY_DEFINITION,
    PIPELINE_HELP,
    PROFILE_FORMULA_HELP,
    PROFILE_HELP,
    QUICKSTART_HELP,
    RESULT_BANNER_H,
    ROUGHNESS_KEYS,
    SCALE_HELP,
    SHAPE_HELP,
    STEP_HELP,
    AXIS_MARGIN_L,
    AXIS_MARGIN_B,
    PANEL_W,
    PR_COLORS,
    image_key,
    read_image_scale,
    save_image_scale,
    validate_scale,
)
from pr_2_image_recognition import (
    collect_images, image_result_dir, load_detection_result, update_detection_result, to_gray8,
    imwrite_unicode,
    imread_unicode,
    process_image,
    process_image_roi,
)
from pr_3_contour_calc import (
    _finite_number,
    _num,
    build_morphology,
    compare_morphologies,
    classification_text,
    square_baseline,
)
from pr_4_contour_compare import (
    _sample_caption,
    draw_baseline_figure,
    export_baseline_for_app,
    export_baseline_report,
)

if MATPLOTLIB_AVAILABLE:
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


# 可见参数保留宽度先验；其余由图像证据自动确定。
PARAM_DESC = {}
MAIN_PARAMS = [
    ("AUTO_CD_ESTIMATE_PX", "Line CD (px，0=自动)", "float", 0, 100000, 1),
    ("AUTO_CD_TOLERANCE_PX", "允许误差 ±(px)", "float", 1, 10000, 1),
]
PARAM_DESC.update({
    "AUTO_CD_ESTIMATE_PX": "完整柱 Line CD 的大致边界距离（px）。填 0 时由候选柱的中位宽自动估计。",
    "AUTO_CD_TOLERANCE_PX": "用户先验的半宽范围。输出会同时列出 ±1 倍用户范围与 ±2 倍候选保护范围；边缘残柱/软候选还会自动放宽。",
})

_MUTABLE_PARAM_MODULES = None


def _sync_param(attr, value):
    """把运行时可变参数同步到所有已导入它的模块，保持拆分前单模块语义。"""
    global _MUTABLE_PARAM_MODULES
    if _MUTABLE_PARAM_MODULES is None:
        import pr_3_contour_calc as _calc
        import pr_2_image_recognition as _recog
        _MUTABLE_PARAM_MODULES = [_calc, _recog]
    setattr(core, attr, value)
    for mod in _MUTABLE_PARAM_MODULES:
        if attr in vars(mod):
            setattr(mod, attr, value)




class HelpWindow(tk.Toplevel):
    """内置、可搜索的分主题帮助；不依赖外部说明文件。"""

    def __init__(self, app, title, content):
        super().__init__(app)
        self.title(APP_TITLE + " · 帮助")
        self.geometry(f"{min(1050, self.winfo_screenwidth()-80)}x{min(760, self.winfo_screenheight()-110)}")
        self.topics = {"快速上手": QUICKSTART_HELP, "每图比例尺": SCALE_HELP,
                       "Baseline 对比": BASELINE_HELP, "识别流程": PIPELINE_HELP,
                       "统计公式": FORMULA_HELP, "Profile 计算公式": PROFILE_FORMULA_HELP,
                       "step1–10 算法详解": STEP_HELP, "形貌指标公式": MORPHOLOGY_DEFINITION,
                       "灰度曲线与量测说明": PROFILE_HELP, "输出文件说明": FILE_TAG_HELP, "关于": ABOUT_HELP}
        self.query = tk.StringVar()
        self.font_size = 11
        top = ttk.Frame(self, padding=12)
        top.pack(fill="x")
        ttk.Label(top, text="使用帮助", font=("Microsoft YaHei UI", 15, "bold")).pack(side="left", padx=(0, 20))
        ttk.Label(top, text="搜索").pack(side="left")
        self.search_entry = ttk.Entry(top, textvariable=self.query, width=25)
        self.search_entry.pack(side="left", padx=8, fill="x", expand=True)
        ttk.Button(top, text="A−", width=4, command=lambda: self._zoom(-1)).pack(side="left", padx=3)
        ttk.Button(top, text="A+", width=4, command=lambda: self._zoom(1)).pack(side="left")
        body = ttk.Frame(self, padding=(12, 0, 12, 12))
        body.pack(fill="both", expand=True)
        self.nav = ttk.Treeview(body, show="tree", selectmode="browse", height=10)
        self.nav.column("#0", width=180, stretch=False)
        self.nav.pack(side="left", fill="y", padx=(0, 12))
        frame = ttk.Frame(body)
        frame.pack(side="left", fill="both", expand=True)
        self.box = tk.Text(frame, wrap="word", relief="flat", bg="white", fg="#20334a",
                           padx=22, pady=18, spacing1=3, spacing3=8, font=("Microsoft YaHei UI", self.font_size))
        sb = ttk.Scrollbar(frame, orient="vertical", command=self.box.yview)
        self.box.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.box.pack(fill="both", expand=True)
        self.box.tag_configure("title", font=("Microsoft YaHei UI", 17, "bold"), foreground="#14675e", spacing3=20)
        self.box.tag_configure("heading", font=("Microsoft YaHei UI", 12, "bold"), foreground="#2463aa", spacing1=12, spacing3=8)
        self.box.tag_configure("match", background="#ffec9b")
        self.nav.bind("<<TreeviewSelect>>", self._render)
        self.query.trace_add("write", self._filter)
        self.bind("<Control-f>", lambda _e: self.search_entry.focus_set())
        self.select_topic(title, content)

    def select_topic(self, title, content):
        self.topics[title] = content
        self.query.set("")
        self._filter()
        self.nav.selection_set(title)
        self.nav.see(title)
        self._render()
        self.lift()

    def _filter(self, *_args):
        selected = self.nav.selection()
        self.nav.delete(*self.nav.get_children())
        term = self.query.get().strip().casefold()
        for title, content in self.topics.items():
            if not term or term in (title + content).casefold():
                self.nav.insert("", "end", iid=title, text=title)
        choices = self.nav.get_children()
        if choices:
            self.nav.selection_set(selected[0] if selected and selected[0] in choices else choices[0])
        self._render()

    def _render(self, _event=None):
        import re
        self.box.configure(state="normal")
        self.box.delete("1.0", "end")
        selected = self.nav.selection()
        if not selected:
            self.box.insert("end", "未找到相关主题，请换一个关键词。")
        else:
            title = selected[0]
            self.box.insert("end", title + "\n", "title")
            for line in self.topics[title].splitlines():
                if line and set(line.strip()) <= {"=", "-"}:
                    continue
                heading = line.startswith("## ") or bool(re.match(r"^(\d+[.、]|[一二三四五六七八九]、|■)", line))
                self.box.insert("end", line.removeprefix("## ") + "\n", "heading" if heading else "body")
            term, start = self.query.get().strip(), "1.0"
            if term:
                while True:
                    found = self.box.search(term, start, nocase=True, stopindex="end")
                    if not found:
                        break
                    start = f"{found}+{len(term)}c"
                    self.box.tag_add("match", found, start)
        self.box.configure(state="disabled")

    def _zoom(self, change):
        self.font_size = min(16, max(9, self.font_size + change))
        self.box.configure(font=("Microsoft YaHei UI", self.font_size))
        self.box.tag_configure("heading", font=("Microsoft YaHei UI", self.font_size + 1, "bold"))


def comparison_sample(payload, name=None, nm_per_px=None):
    """保存可独立对比的坐标快照，不保留整张图像；比例尺与该次识别绑定。"""
    import copy
    columns = copy.deepcopy(payload["columns"])
    scale = nm_per_px if nm_per_px is not None else payload["stats"]["morphology"]["nm_per_px"]
    source = os.path.abspath(payload["path"])
    mode = "ROI" if payload.get("roi") else "自动"
    return {"name": name or f"{os.path.basename(source)} · {mode}", "source": source, "mode": mode,
            "columns": columns, "nm_per_px": float(scale), "roi": payload.get("roi"),
            "quality_warnings": payload["stats"].get("quality_warnings",[])}


def sample_morphology(sample, selection="平均轮廓"):
    columns = sample["columns"]
    if selection != "平均轮廓":
        columns = [col for col in columns if ("Via" if col.get("geometry")=="opening" else "PR")+str(col["label"]) == selection]
    result = build_morphology(columns, sample["nm_per_px"])
    result.update(name=sample["name"] + (" · " + selection if selection != "平均轮廓" else ""),
                  source=sample["source"], mode=(f"ROI {sample['roi']}" if sample.get("roi") else sample["mode"]),
                  kind="image", selection=selection, quality_warnings=sample.get("quality_warnings",[]))
    return result


class BaselineWindow(tk.Toplevel):
    """多图片/ROI 的独立对比视图；工作线程只分析图像，Tk 更新由主线程轮询。"""

    def __init__(self, app):
        super().__init__(app)
        self.app = app
        self.title("Baseline 对比 · 平均轮廓与形貌量值")
        self.geometry(f"{min(1400, self.winfo_screenwidth()-80)}x{min(920, self.winfo_screenheight()-110)}")
        self.minsize(min(1000, self.winfo_screenwidth()-80), min(680, self.winfo_screenheight()-110))
        self.samples = []
        self.report = None
        self.report_dir = None
        self.busy = False
        self.messages = queue.Queue()
        self.protocol("WM_DELETE_WINDOW", self._close)
        self.last_report_dir = None
        self._base_identity = None
        self.status = tk.StringVar(value="添加样本后可计算对比。")
        header = tk.Frame(self, bg="#173c40")
        header.pack(fill="x")
        tk.Label(header,text="Baseline 轮廓对比",bg="#173c40",fg="white",
                 font=("Microsoft YaHei UI",16,"bold")).pack(side="left",padx=18,pady=10)
        self.summary = tk.StringVar()
        tk.Label(header,textvariable=self.summary,bg="#173c40",fg="#cbe9df",
                 font=("Microsoft YaHei UI",10)).pack(side="right",padx=20)
        self.pages = ttk.Notebook(self)
        self.pages.pack(fill="both",expand=True,padx=12,pady=(10,0))
        setup = ttk.Frame(self.pages,padding=12)
        self.results_page = ttk.Frame(self.pages)
        self.pages.add(setup,text="样本与基准")
        self.pages.add(self.results_page,text="对比结果",state="disabled")
        library = ttk.LabelFrame(setup,text="参与对比的样本",padding=10)
        setup.columnconfigure(0,weight=1)
        setup.rowconfigure(0,weight=1)
        library.grid(row=0,column=0,sticky="nsew")
        toolbar = ttk.Frame(library)
        toolbar.pack(fill="x",pady=(0,8))
        self.buttons = []
        for title,command in (("添加图片…",self._add_images),("选取已有结果…",self._select_saved_results),
                              ("编辑名称与标定",self._edit_sample),("移除所选",self._remove_samples)):
            button = ttk.Button(toolbar,text=title,command=command)
            button.pack(side="left",padx=(0,6))
            self.buttons.append(button)
        self.remove_all_button = ttk.Button(toolbar, text="移除所有", command=self._remove_all_samples)
        self.remove_all_button.pack(side="left", padx=(0, 6))
        self.buttons.append(self.remove_all_button)
        self.use_selected = ttk.Button(toolbar,text="将所选设为基准",command=self._choose_selected_base)
        self.use_selected.pack(side="right")
        self.buttons.append(self.use_selected)
        grid = ttk.Frame(library)
        grid.pack(fill="both",expand=True)
        grid.rowconfigure(0,weight=1)
        grid.columnconfigure(0,weight=1)
        self.sample_tree = ttk.Treeview(grid,columns=("scale","count","mode","source"),selectmode="extended")
        self.sample_tree.heading("#0",text="样本名称")
        self.sample_tree.column("#0",width=230,minwidth=130)
        for key,title,width in (("scale","标定 (nm/px)",105),("count","纳入 / 总数",90),
                                ("mode","区域",92),("source","原始文件",380)):
            self.sample_tree.heading(key,text=title)
            self.sample_tree.column(key,width=width,stretch=key=="source")
        self.sample_tree.grid(row=0,column=0,sticky="nsew")
        for direction,axis in (("vertical","y"),("horizontal","x")):
            scroll = ttk.Scrollbar(grid,orient=direction,command=getattr(self.sample_tree,axis+"view"))
            self.sample_tree.configure(**{axis+"scrollcommand":scroll.set})
            scroll.grid(row=int(axis=="x"),column=int(axis=="y"),sticky="ew" if axis=="x" else "ns")
        self.sample_tree.tag_configure("stripe",background="#edf5f3")
        self.sample_tree.bind("<Double-1>", lambda _e: self._edit_sample())
        self.sample_tree.bind("<<TreeviewSelect>>",lambda _e:self._sync_controls())
        settings = ttk.LabelFrame(setup,text="比较基准 B0",padding=12)
        settings.grid(row=1,column=0,sticky="ew",pady=(12,0))
        modebar = ttk.Frame(settings)
        modebar.pack(side="left",anchor="n",padx=(0,20))
        self.base_mode = tk.StringVar(value="标准方波")
        for mode in ("标准方波","PR 样本"):
            ttk.Radiobutton(modebar,text=mode,value=mode,variable=self.base_mode,command=self._base_changed).pack(anchor="w")
        self.standard_fields = ttk.Frame(settings)
        self.pr_fields = ttk.Frame(settings)
        self.cd,self.height = tk.StringVar(value="60"),tk.StringVar(value="100")
        for text,var in (("目标 CD (nm)",self.cd),("目标高度 (nm)",self.height)):
            ttk.Label(self.standard_fields,text=text).pack(side="left",padx=(0,5))
            ttk.Entry(self.standard_fields,textvariable=var,width=8).pack(side="left",padx=(0,18))
        self.base_name,self.base_column = tk.StringVar(),tk.StringVar(value="平均轮廓")
        self.base_combo = ttk.Combobox(self.pr_fields,textvariable=self.base_name,state="readonly",width=38)
        self.base_combo.pack(side="left",padx=(0,8))
        self.base_combo.bind("<<ComboboxSelected>>",self._base_changed)
        self.column_combo = ttk.Combobox(self.pr_fields,textvariable=self.base_column,state="readonly",width=12)
        self.column_combo.pack(side="left")
        self.standard_fields.pack(side="left")
        commands = ttk.Frame(setup)
        commands.grid(row=2,column=0,sticky="ew",pady=(12,0))
        self.preview_button = ttk.Button(commands,text="计算并查看",style="Accent.TButton",command=self._preview)
        self.preview_button.pack(side="right")
        self.combined_button = ttk.Button(commands,text="计算并导出报告",command=self._compare)
        self.combined_button.pack(side="right",padx=8)
        self.buttons.extend([self.preview_button,self.combined_button])
        result_bar = ttk.Frame(self.results_page, padding=(10, 8, 10, 0))
        result_bar.pack(fill="x")
        ttk.Label(result_bar, text="结果筛选").pack(side="left", padx=(0, 8))
        self.result_sample = tk.StringVar(value="全部样本")
        self.result_sample_combo = ttk.Combobox(result_bar, textvariable=self.result_sample,
                                               state="disabled", width=35, values=("全部样本",))
        self.result_sample_combo.pack(side="left", fill="x", expand=True)
        self.result_sample_combo.bind("<<ComboboxSelected>>", self._refresh_result_views)
        ttk.Label(result_bar, text="图表同步筛选 · 导出全部", foreground="#52657b").pack(side="left", padx=10)
        ttk.Button(result_bar,text="评分与公式",command=lambda: self.app._show_doc("评分与公式",core.BASELINE_SCORE_HELP+"\n\n"+FORMULA_HELP)).pack(side="right")
        self.export_button = ttk.Button(result_bar,text="导出报告",style="Accent.TButton",command=self._export)
        self.export_button.pack(side="right",padx=5)
        self.buttons.append(self.export_button)
        panes = ttk.Notebook(self.results_page)
        self.result_notebook = panes
        panes.pack(fill="both", expand=True, padx=10, pady=8)
        scores_frame = ttk.Frame(panes,padding=8)
        panes.add(scores_frame,text="六类形貌评分")
        ttk.Label(scores_frame,text="变化分 ≥ +1 为增强，≤ −1 为减弱。越阈柱数只统计有相应几何证据的柱子。",
                  foreground="#385b59").pack(anchor="w",pady=(0,8))
        score_body = ttk.Frame(scores_frame)
        score_body.pack(fill="both",expand=True)
        score_body.rowconfigure(0,weight=1)
        score_body.columnconfigure(0,weight=1)
        spec = (("id","样本",65),("shape","形貌",108),("ref","B0 分",72),("score","样本分",72),
                ("delta","Δ (nm)",82),("threshold","样本门槛 (nm)",115),("votes","越阈 / 有效",96),
                ("change","变化分",78),("verdict","相对 B0",105))
        self.score_tree = ttk.Treeview(score_body,show="headings",columns=[k for k,_,_ in spec])
        for k,title,width in spec:
            self.score_tree.heading(k,text=title)
            self.score_tree.column(k,width=width,minwidth=55,anchor="center",stretch=k in ("shape","verdict"))
        self.score_tree.grid(row=0,column=0,sticky="nsew")
        for axis in ("x","y"):
            scroll = ttk.Scrollbar(score_body,orient="horizontal" if axis=="x" else "vertical",
                                   command=getattr(self.score_tree,axis+"view"))
            self.score_tree.configure(**{axis+"scrollcommand":scroll.set})
            scroll.grid(row=int(axis=="x"),column=int(axis=="y"),sticky="ew" if axis=="x" else "ns")
        self.score_tree.tag_configure("增强",foreground="#9a3f1f",background="#fff4e9")
        self.score_tree.tag_configure("减弱",foreground="#155b78",background="#eaf5f9")
        self.score_tree.tag_configure("缺少可比证据",foreground="#68777a")
        self.score_tree.bind("<<TreeviewSelect>>",self._score_selected)
        plot_frame = ttk.Frame(panes)
        panes.add(plot_frame, text="轮廓与形貌增减图")
        plot_bar = ttk.Frame(plot_frame, padding=(8, 6))
        plot_bar.pack(fill="x")
        ttk.Label(plot_bar, text="形貌增减显示").pack(side="left", padx=(0, 10))
        self.delta_view = tk.StringVar(value="点柱状图")
        for view in ("点柱状图", "表格"):
            ttk.Radiobutton(plot_bar, text=view, value=view, variable=self.delta_view,
                            command=self._refresh_result_plot).pack(side="left", padx=(0, 12))
        ttk.Label(plot_bar, text="Δ = 样本 − B0 · 多样本可用上方筛选查看",
                  foreground="#52657b").pack(side="left", padx=10)
        self.figure = self.canvas = None
        if MATPLOTLIB_AVAILABLE:
            self.figure = Figure(figsize=(10, 3.5), dpi=100)
            self.canvas = FigureCanvasTkAgg(self.figure, master=plot_frame)
            self.canvas.get_tk_widget().pack(fill="both", expand=True)
        table = ttk.Frame(panes)
        panes.add(table, text="全部指标与逐柱统计")
        table_bar = ttk.Frame(table, padding=(0, 6))
        table_bar.grid(row=0, column=0, columnspan=2, sticky="ew")
        self.table_view = tk.StringVar(value="横向比较")
        self.table_value = tk.StringVar(value="实测值 (nm)")
        for title, var, choices, width in (("查看方式", self.table_view, ("横向比较", "形貌对比", "样本明细", "逐柱数值"), 12),
                                           ("横向数值", self.table_value, ("实测值 (nm)", "增减量 Δ (nm)", "变化率 (%)"), 17)):
            ttk.Label(table_bar, text=title).pack(side="left", padx=(0, 6))
            combo = ttk.Combobox(table_bar, textvariable=var, state="readonly", values=choices, width=width)
            combo.pack(side="left", padx=(0, 12))
            combo.bind("<<ComboboxSelected>>", self._refresh_result_table)
            if var is self.table_value:
                self.table_value_combo = combo
        self.expand_buttons = []
        for caption, opened in (("展开", True), ("折叠", False)):
            button = ttk.Button(table_bar, text=caption, command=lambda value=opened: self._expand_results(value))
            button.pack(side="left", padx=3)
            self.expand_buttons.append(button)
        self.result_tree = ttk.Treeview(table, show="tree headings", selectmode="browse")
        sy = ttk.Scrollbar(table, orient="vertical", command=self.result_tree.yview)
        sx = ttk.Scrollbar(table, orient="horizontal", command=self.result_tree.xview)
        self.result_tree.configure(yscrollcommand=sy.set, xscrollcommand=sx.set)
        self.result_tree.grid(row=1, column=0, sticky="nsew")
        sy.grid(row=1, column=1, sticky="ns")
        sx.grid(row=2, column=0, sticky="ew")
        table.rowconfigure(1, weight=1)
        table.columnconfigure(0, weight=1)
        self.result_tree.tag_configure("increase", foreground="#b34d21")
        self.result_tree.tag_configure("decrease", foreground="#17639d")
        self.result_tree.tag_configure("group", background="#e8eff7", foreground="#174675", font=("Microsoft YaHei UI", 10, "bold"))
        self.result_tree.tag_configure("stripe", background="#f3f6fa")
        self.result_tree.tag_configure("excluded", foreground="#7b8795")
        self.result_tree.bind("<ButtonRelease-1>", self._result_clicked)
        footer = ttk.Frame(self)
        footer.pack(side="bottom",fill="x",before=self.pages,padx=10,pady=(2,5))
        context_frame = ttk.Frame(self.results_page, padding=(10, 0))
        context_frame.pack(side="bottom",fill="x",before=panes)
        self.result_context = tk.Text(context_frame, height=2, wrap="word", relief="flat", bg="#f3f6fa",
                                      fg="#52657b", font=("Microsoft YaHei UI", 9), padx=8, pady=4, state="disabled")
        context_scroll = ttk.Scrollbar(context_frame, orient="vertical", command=self.result_context.yview)
        self.result_context.configure(yscrollcommand=context_scroll.set)
        context_scroll.pack(side="right", fill="y")
        self.result_context.pack(fill="x")
        self.open_button = ttk.Button(footer,text="打开上次报告",command=self._open_folder)
        self.open_button.pack(side="right")
        ttk.Label(footer,textvariable=self.status,padding=(8,5),wraplength=760).pack(side="left",fill="x",expand=True)
        for var in (self.cd, self.height, self.base_mode, self.base_name, self.base_column):
            var.trace_add("write", self._invalidate)
        self._add_cached()
        self._poll_job = self.after(100, self._poll)

    def _sync_controls(self):
        if not self.winfo_exists():
            return
        n = len(self.samples)
        is_pr = self.base_mode.get()=="PR 样本"
        selected = len(self.sample_tree.selection())
        comparables = n - int(is_pr and self.base_combo.current()>=0)
        self.summary.set(f"{n} 个样本   ·   {max(comparables,0)} 个待比较")
        for button in self.buttons:
            button.state(["disabled"] if self.busy else ["!disabled"])
        if not self.busy:
            self.buttons[2].state(["!disabled"] if selected==1 else ["disabled"])
            self.buttons[3].state(["!disabled"] if selected else ["disabled"])
            self.remove_all_button.state(["!disabled"] if n else ["disabled"])
            self.use_selected.state(["!disabled"] if selected==1 else ["disabled"])
            for button in (self.preview_button,self.combined_button):
                button.state(["!disabled"] if comparables>0 and (not is_pr or n>=2) else ["disabled"])
            self.export_button.state(["!disabled"] if self.report else ["disabled"])
        self.open_button.state(["!disabled"] if self.last_report_dir else ["disabled"])

    def _choose_selected_base(self):
        sel = self.sample_tree.selection()
        if len(sel)==1:
            self.base_combo.current(int(sel[0]))
            self.base_mode.set("PR 样本")
            self._base_changed()

    def _score_selected(self,_event=None):
        rows = self.score_tree.selection()
        if rows and self.report:
            sid = self.score_tree.item(rows[0],"values")[0]
            self._show_result_context([s for s in self.report["samples"] if s["sample_id"]==sid])

    def _refresh_scores(self):
        self.score_tree.delete(*self.score_tree.get_children())
        ids = {s["sample_id"] for s in self._selected_report_samples()}
        for row in self.report["shape_comparisons"]:
            if row["sample_id"] not in ids:
                continue
            obs, ref = row["sample"],row["baseline"]
            values=(row["sample_id"],row["title"],_num(ref["score"]),_num(obs["score"]),_num(row["delta_nm"],True),
                    _num(obs["threshold_nm"]),f"{obs['above']} / {obs['valid']}",
                    _num(row["change_score"],True),row["verdict"])
            self.score_tree.insert("","end",values=values,tags=(row["verdict"],))

    def _invalidate(self, *_args):
        self.report = None
        self.report_dir = None
        self.score_tree.delete(*self.score_tree.get_children())
        self.pages.select(0)
        self.pages.tab(1,state="disabled")
        self.result_tree.delete(*self.result_tree.get_children())
        self.result_sample.set("全部样本")
        self.result_sample_combo.configure(values=("全部样本",), state="disabled")
        self._show_result_context([])
        if self.figure is not None:
            self.figure.clear()
            self.canvas.draw_idle()
        self.status.set("选好基准后，点击「计算并查看」。" if self.samples else "添加图片或载入已分析的整图、ROI。")
        self._sync_controls()

    def _selected_report_samples(self):
        if self.report is None:
            return []
        index = self.result_sample_combo.current() - 1
        return [self.report["samples"][index]] if 0 <= index < len(self.report["samples"]) else self.report["samples"]

    def _show_result_context(self, samples):
        lines = []
        for sample in samples:
            base_line = (f"{sample['sample_id']} · {sample['name']}  |  {sample.get('source', '标准方波')}  |  "
                         f"{sample.get('mode', '理想轮廓')} · {sample.get('selection', '平均轮廓')}  |  "
                         f"纳入 {sample['included_count']} / 排除 {sample['excluded_count']} 柱")
            if sample.get("kind") == "square":
                base_line += "  |  方波基准（理想轮廓）"
            else:
                cls = sample.get("classification") or {}
                if cls.get("label_cn"):
                    counts = sample.get("classification_counts") or {}
                    counts_txt = "、".join(f"{k}×{v}" for k, v in counts.items()) if counts else ""
                    base_line += f"  |  {classification_text(cls)}" + (f"（{counts_txt}）" if counts_txt else "")
            lines.append(base_line)
        self.result_context.configure(state="normal")
        self.result_context.delete("1.0", "end")
        self.result_context.insert("end", "\n".join(lines) or "计算后显示样本编号与完整来源；点击表格可查看对应样本。")
        self.result_context.configure(state="disabled")

    def _refresh_result_views(self, _event=None):
        if self.report is None:
            return
        self._refresh_scores()
        self._refresh_result_table()
        self._refresh_result_plot()

    def _refresh_result_plot(self):
        if self.report is None or self.figure is None:
            return
        samples = self._selected_report_samples()
        sample_id = samples[0]["sample_id"] if self.result_sample_combo.current() > 0 else None
        view = "table" if self.delta_view.get() == "表格" else "bars"
        draw_baseline_figure(self.report, self.figure, sample_id=sample_id, delta_view=view)
        self.canvas.draw_idle()

    def _refresh_result_table(self, _event=None):
        tree = self.result_tree
        tree.delete(*tree.get_children())
        view = self.table_view.get()
        self.table_value_combo.configure(state="readonly" if view == "横向比较" else "disabled")
        for button in self.expand_buttons:
            button.configure(state="disabled" if view == "横向比较" else "normal")
        if self.report is None:
            return
        samples = self._selected_report_samples()
        baseline = self.report["baseline"]
        self._show_result_context([baseline] + samples)
        tree.heading("#0", text="形貌 / 指标" if view == "横向比较" else "样本 / 指标（可展开）")
        tree.column("#0", width=275, minwidth=200, stretch=False)
        if view == "横向比较":
            columns = [("B0", "B0 · Baseline (nm)", 170)] + [(s["sample_id"], _sample_caption(s, 18), 195) for s in samples]
        elif view == "形貌对比":
            columns = [("cls", "形貌", 120)] + [(k, title + " Δ(nm)", 130) for k, title in core.MORPH_SHAPES] + [("dominant", "较基准主导项", 160)]
        elif view == "样本明细":
            columns = [("ref", "B0 (nm)", 85), ("value", "样本值 (nm)", 95), ("delta", "增减 Δ (nm)", 100),
                       ("pct", "变化 (%)", 85), ("mean", "逐柱均值 (nm)", 110), ("sd", "逐柱标准差", 100),
                       ("n", "有效柱数", 75), ("hits", "≥阈值柱数", 85), ("basis", "计算依据", 150)]
        else:
            # 单位取 MORPHOMETRY 自带字段（新增的百分比类指标不会误标 nm）
            columns = [("included", "是否纳入 / 原因", 185)] + [
                (k, title + (f" ({unit})" if unit else ""), max(125, len(title)*12))
                for k, title, unit in MORPHOMETRY]
        tree.configure(columns=[key for key, _, _ in columns], displaycolumns="#all")
        from tkinter import font as tkfont
        heading_font = tkfont.Font(font=ttk.Style(self).lookup("Treeview.Heading", "font") or ("Microsoft YaHei UI", 10, "bold"))
        for key, title, width in columns:
            tree.heading(key, text=title)
            tree.column(key, width=max(width, heading_font.measure(title)+24), minwidth=60,
                        stretch=False, anchor="w" if key in ("basis", "included") else "e")
        lookup = {(r["sample_id"], r["metric"]): r for r in self.report["rows"]}
        if view == "横向比较":
            field = {"实测值 (nm)": "value", "增减量 Δ (nm)": "delta", "变化率 (%)": "percent"}[self.table_value.get()]
            for i, (key, title, unit) in enumerate(MORPHOMETRY):
                tree.insert("", "end", iid=key, text=title, values=[_num(baseline["metrics"].get(key))] +
                            [_num(lookup[(s["sample_id"], key)][field], field != "value") for s in samples],
                            tags=("stripe",) if i % 2 else ())
        elif view == "形貌对比":
            shape_defs = core.MORPH_SHAPES
            for i, sample in enumerate([baseline] + samples):
                sid = sample["sample_id"]
                cls_txt = "方波基准" if sample.get("kind") == "square" else \
                    classification_text(sample.get("classification") or {})
                deltas = []
                for key, _ in shape_defs:
                    ref, value = baseline["metrics"].get(key), sample["metrics"].get(key)
                    ok = _finite_number(value) and _finite_number(ref)
                    deltas.append(float(value) - float(ref) if ok else None)
                dominant = "—"
                if sid != "B0":
                    finite = [d for d in deltas if d is not None]
                    if finite:
                        max_i = max(range(len(deltas)),
                                    key=lambda j: deltas[j] if deltas[j] is not None else float("-inf"))
                        d = deltas[max_i]
                        dominant = f"{shape_defs[max_i][1]} {d:+.2f}" if abs(d) > 1e-9 else "与基准持平"
                    else:
                        dominant = "—"
                row_vals = [cls_txt] + [_num(d, True) if d is not None else "—" for d in deltas] + [dominant]
                tags = ("group",) if sid == "B0" else (("stripe",) if i % 2 else ())
                tree.insert("", "end", iid=sid, text=_sample_caption(sample, 60), values=row_vals, tags=tags)
        else:
            for sample in [baseline] + samples:
                sid = sample["sample_id"]
                tree.insert("", "end", iid=sid, text=_sample_caption(sample, 60), open=True, tags=("group",))
                if view == "逐柱数值":
                    for i, col in enumerate(sample["per_column"]):
                        tree.insert(sid, "end", iid=f"{sid}:{i}", text=col["label"],
                                    values=["纳入" if col["included"] else col["reason"]] +
                                           [_num(col["metrics"].get(k)) for k, _, _ in MORPHOMETRY],
                                    tags=(("stripe",) if i % 2 else ()) + (() if col["included"] else ("excluded",)))
                else:
                    for i, (key, title, _) in enumerate(MORPHOMETRY):
                        stats = sample["summary"][key]
                        row = lookup.get((sid, key))
                        delta, pct = (row["delta"], row["percent"]) if row else (None, None)
                        values = (_num(baseline["metrics"].get(key)), _num(sample["metrics"].get(key)),
                                  _num(delta, True), _num(pct, True), _num(stats["mean"]), _num(stats["std"]),
                                  stats["n"], stats["above_1nm"], "逐柱原生采样均值" if key in ROUGHNESS_KEYS else "平均坐标轮廓")
                        tag = ("increase" if delta>0 else "decrease") if delta else ""
                        tree.insert(sid, "end", iid=f"{sid}:{key}", text=title, values=values,
                                    tags=(("stripe",) if i % 2 else ()) + ((tag,) if tag else ()))



    def _expand_results(self, opened):
        for iid in self.result_tree.get_children():
            if self.result_tree.get_children(iid):
                self.result_tree.item(iid, open=opened)

    def _result_clicked(self, event):
        if self.report is None:
            return
        sid = None
        if self.table_view.get() == "横向比较":
            column = self.result_tree.identify_column(event.x)
            if column and column != "#0":
                sid = self.result_tree["columns"][int(column[1:])-1]
        else:
            row = self.result_tree.identify_row(event.y)
            sid = row.split(":")[0] if row else None
        if sid:
            self._show_result_context([s for s in [self.report["baseline"]] + self.report["samples"] if s["sample_id"] == sid])

    def _base_changed(self, *_args):
        is_pr = self.base_mode.get()=="PR 样本"
        self.standard_fields.pack_forget()
        self.pr_fields.pack_forget()
        (self.pr_fields if is_pr else self.standard_fields).pack(side="left")
        index = self.base_combo.current()
        sample = self.samples[index] if 0<=index<len(self.samples) else None
        identity = (sample["source"],sample["mode"]) if sample else None
        choices = ["平均轮廓"]
        if sample:
            choices.extend(("Via" if c.get("geometry")=="opening" else "PR")+str(c["label"])
                           for c in sample["columns"] if not c.get("clipped") and c.get("edge_support",1.)>=core.EDGE_SUPPORT_GATE)
        self.column_combo.configure(values=choices)
        if self._base_identity!=identity or self.base_column.get() not in choices:
            self.base_column.set(choices[0])
        self._base_identity = identity
        self._invalidate()

    def _refresh_samples(self):
        self.sample_tree.delete(*self.sample_tree.get_children())
        names = []
        base_index = 0
        for i,sample in enumerate(self.samples):
            count = sum(len(c["ranges"])>=8 and not c.get("clipped") and c.get("edge_support",1.)>=core.EDGE_SUPPORT_GATE
                        for c in sample["columns"])
            self.sample_tree.insert("","end",iid=str(i),text=sample["name"],tags=("stripe",) if i%2 else (),
                                    values=(f"{sample['nm_per_px']:.6g}",f"{count}/{len(sample['columns'])}",
                                            sample["mode"],sample["source"]))
            names.append(f"{i+1}. {sample['name']}")
            if (sample["source"],sample["mode"])==self._base_identity:
                base_index=i
        self.base_combo.configure(values=names)
        if names:
            self.base_combo.current(base_index)
        else:
            self.base_name.set("")
        self._base_changed()

    def _upsert_sample(self, sample):
        import copy
        for old in self.samples:
            if (old["source"], old["mode"]) == (sample["source"], sample["mode"]):
                old.update(copy.deepcopy(sample), name=old["name"])
                return
        self.samples.append(copy.deepcopy(sample))

    def _select_saved_results(self):
        if self.busy or self.app.running:
            return
        # 当前会话（包括其他目录）和当前图片目录中保存的整图、ROI 按路径和模式去重。
        items = dict(self.app._comparison_samples)
        for path in self.app._list_images():
            source = os.path.abspath(path)
            for mode, directory in (("自动","整图"),("ROI","ROI")):
                if (image_result_dir(source)/directory/"manifest.json").is_file():
                    items.setdefault((source,mode),None)
        if not items:
            self.status.set("当前文件夹没有已保存结果。可用「添加图片…」识别样本。")
            return
        dialog = tk.Toplevel(self)
        dialog.title("选取已有识别结果")
        dialog.transient(self)
        dialog.geometry("760x455")
        body = ttk.Frame(dialog,padding=12)
        body.pack(fill="both",expand=True)
        ttk.Label(body,text="选择整图或 ROI，按 Ctrl 或 Shift 可多选。").pack(anchor="w",pady=(0,8))
        frame = ttk.Frame(body)
        frame.pack(fill="both",expand=True)
        tree = ttk.Treeview(frame,columns=("mode","folder"),selectmode="extended")
        tree.heading("#0",text="图片")
        tree.heading("mode",text="区域")
        tree.heading("folder",text="文件夹")
        tree.column("#0",width=265)
        tree.column("mode",width=62,stretch=False)
        tree.column("folder",width=260)
        bar = ttk.Scrollbar(frame,orient="vertical",command=tree.yview)
        tree.configure(yscrollcommand=bar.set)
        bar.pack(side="right",fill="y")
        tree.pack(fill="both",expand=True)
        keys=list(items)
        for i,(src,mode) in enumerate(keys):
            tree.insert("","end",iid=str(i),text=os.path.basename(src),values=(mode,os.path.dirname(src)))
            if src==self.app._selected_image_path():
                tree.selection_add(str(i))
                tree.see(str(i))
        def add_selected():
            indices = tree.selection()
            if not indices:
                return
            requested = [keys[int(index)] for index in indices]
            dialog.destroy()
            self.busy = True
            self.app._set_running(True)
            self._sync_controls()
            def worker():
                errors = []
                try:
                    for idx,(path,mode) in enumerate(requested,1):
                        self.messages.put(("status",f"载入 {idx}/{len(requested)} · {os.path.basename(path)}"))
                        try:
                            sample = items[(path,mode)]
                            if sample is None:
                                raw = imread_unicode(path)
                                if raw is None:
                                    raise ValueError("原图无法读取")
                                image = cv2.cvtColor(to_gray8(raw),cv2.COLOR_GRAY2BGR)
                                payload = load_detection_result(path,"_user" if mode=="ROI" else "_tool",image)
                                if payload is None:
                                    raise ValueError("结果文件缺失")
                                scale = read_image_scale(path)
                                sample = comparison_sample(payload,nm_per_px=scale["nm"]/scale["pixels"])
                            self.messages.put(("sample",sample))
                        except (OSError,ValueError,KeyError,cv2.error) as exc:
                            errors.append(f"{os.path.basename(path)} · {exc}")
                finally:
                    self.messages.put(("done",errors))
            threading.Thread(target=worker,daemon=True).start()
        actions = ttk.Frame(body)
        actions.pack(fill="x",pady=(10,0))
        ttk.Button(actions,text="全选",command=lambda:tree.selection_set(tree.get_children())).pack(side="left")
        ttk.Button(actions,text="加入对比",style="Accent.TButton",command=add_selected).pack(side="right")
        tree.bind("<Double-1>",lambda e:add_selected())
        dialog.bind("<Escape>",lambda e:dialog.destroy())
        dialog.bind("<Return>",lambda e:add_selected())
        dialog.grab_set()

    def _add_cached(self):
        if self.busy:
            return
        for sample in self.app._comparison_samples.values():
            self._upsert_sample(sample)
        self._refresh_samples()

    def _remove_samples(self):
        if self.busy:
            return
        for index in sorted((int(i) for i in self.sample_tree.selection()), reverse=True):
            del self.samples[index]
        self._refresh_samples()

    def _remove_all_samples(self):
        if self.busy or not self.samples:
            return
        self.samples.clear()
        self._refresh_samples()
        self.status.set("已移除本次对比的所有样本。")

    def _edit_sample(self):
        if self.busy or self.app.running or len(self.sample_tree.selection()) != 1:
            return
        sample = self.samples[int(self.sample_tree.selection()[0])]
        dialog = tk.Toplevel(self)
        dialog.title("样本名称与比例尺")
        dialog.transient(self)
        name, scale = tk.StringVar(value=sample["name"]), tk.StringVar(value=str(sample["nm_per_px"]))
        for row, title, var in ((0, "PR 类型 / 名称", name), (1, "该图 nm/px", scale)):
            ttk.Label(dialog, text=title).grid(row=row, column=0, padx=12, pady=10)
            ttk.Entry(dialog, textvariable=var, width=38).grid(row=row, column=1, padx=12, pady=10)
        def save():
            try:
                value = float(scale.get())
                if not math.isfinite(value) or value <= 0 or not name.get().strip():
                    raise ValueError("名称不能为空，nm/px 必须为正数")
                current_scale = read_image_scale(sample["source"])
                self.app._apply_image_scale(sample["source"], {
                    "pixels": current_scale["pixels"],
                    "nm": value * current_scale["pixels"],
                })
                sample.update(name=name.get().strip(), nm_per_px=value)
                cached = self.app._comparison_samples.get((sample["source"], sample["mode"]))
                if cached:
                    cached["name"] = sample["name"]
                self._refresh_samples()
                dialog.destroy()
            except Exception as exc:
                messagebox.showerror("参数错误", str(exc), parent=dialog)
        ttk.Button(dialog, text="保存", command=save).grid(row=2, column=1, sticky="e", padx=12, pady=10)
        dialog.grab_set()



    def _add_images(self):
        if self.busy or self.app.running:
            messagebox.showinfo("正在分析", "请等待当前分析完成。", parent=self)
            return
        paths = filedialog.askopenfilenames(parent=self, title="选择多款 PR 图像", filetypes=[("图像", "*.tif *.tiff *.png *.jpg *.bmp"), ("所有文件", "*.*")])
        if not paths:
            return
        try:
            self.app._collect_params()
            scales = {path: read_image_scale(path) for path in paths}
        except Exception as exc:
            messagebox.showerror("参数错误", str(exc), parent=self)
            return
        self.busy = True
        self.app._set_running(True)
        for button in self.buttons:
            button.configure(state="disabled")
        self.status.set("正在识别所选图片，并保存各阶段过程图…")
        def worker():
            errors = []
            try:
                for path in paths:
                    self.messages.put(("status", f"正在识别 {os.path.basename(path)}…"))
                    try:
                        payload = process_image(path, scale=scales[path])
                        self.messages.put(("payload", payload))
                    except Exception as exc:
                        errors.append(f"{os.path.basename(path)}：{exc}")
            finally:
                self.messages.put(("done", errors))
        threading.Thread(target=worker, daemon=True).start()

    def _poll(self):
        try:
            while True:
                kind, value = self.messages.get_nowait()
                if kind == "payload":
                    self.app._cache_payload(value)
                    self._upsert_sample(comparison_sample(value))
                elif kind == "sample":
                    self._upsert_sample(value)
                elif kind == "export_done":
                    report, folder, error = value
                    self.busy = False
                    self.app._set_running(False)
                    if error:
                        self.status.set("导出未完成 · "+error)
                        messagebox.showerror("报告导出失败",error,parent=self)
                    else:
                        self.last_report_dir = folder
                        if report is self.report:
                            self.report_dir = folder
                        self.status.set("报告已保存 · "+folder)
                    self._sync_controls()
                    self.app._resume_pending_work()
                elif kind == "status":
                    self.status.set(value)
                elif kind == "done":
                    self.busy = False
                    self.app._set_running(False)
                    for button in self.buttons:
                        button.configure(state="normal")
                    self._refresh_samples()
                    self.status.set("导入完成。请核对每张图的比例尺后计算对比。" + (" 失败：" + "；".join(value) if value else ""))
                    self.app._resume_pending_work()
        except queue.Empty:
            pass
        self._poll_job = self.after(100, self._poll)

    def _preview(self):
        if self.busy or self.app.running:
            return
        try:
            if self.base_mode.get() == "标准方波":
                baseline = square_baseline(float(self.cd.get()), float(self.height.get()))
                samples = self.samples
            else:
                index = self.base_combo.current()
                if index < 0:
                    raise ValueError("请选择 PR baseline")
                baseline = sample_morphology(self.samples[index], self.base_column.get())
                samples = [s for i,s in enumerate(self.samples) if i != index]
            if not samples:
                raise ValueError("请至少添加一个待比较样本（PR baseline 需要另一项样本）")
            results, excluded = [], []
            for sample in samples:
                result = sample_morphology(sample)
                if result["included_count"]:
                    results.append(result)
                else:
                    excluded.append(sample["name"])
            if not results:
                raise ValueError("所有样本均无完整柱。请在主界面用 ROI 识别后添加已分析结果。")
            report = compare_morphologies(baseline, results)
            report["skipped_samples"] = excluded
            self.report, self.report_dir = report, None
            self.pages.tab(1,state="normal")
            self.pages.select(1)
            self.result_notebook.select(0)
            self.result_sample_combo.configure(state="readonly", values=["全部样本"] + [_sample_caption(s, 70) for s in report["samples"]])
            self.result_sample_combo.current(0)
            self._refresh_result_views()
            self.status.set(f"已对比 {len(results)} 个样本。" + (" 跳过无完整轮廓的样本　" + "、".join(excluded) if excluded else ""))
            self._sync_controls()
            return True
        except Exception as exc:
            messagebox.showerror("无法完成对比", str(exc), parent=self)

    def _compare(self):
        """保留一键计算并导出的入口，也可先单独预览。"""
        if self._preview():
            self._export()

    def _export(self):
        if self.busy or self.app.running or self.report is None:
            return
        report = self.report
        self.busy = True
        self.app._set_running(True)
        self._sync_controls()
        self.status.set("正在生成全部样本的 CSV、JSON 和对比图…")
        def worker():
            try:
                folder = export_baseline_for_app(report)
                self.messages.put(("export_done",(report,folder,None)))
            except Exception as exc:
                self.messages.put(("export_done",(report,None,str(exc))))
        threading.Thread(target=worker, daemon=True).start()

    def _open_folder(self):
        if self.last_report_dir and os.path.isdir(self.last_report_dir):
            os.startfile(self.last_report_dir)

    def _close(self):
        if self.busy:
            self.status.set("当前任务完成后可关闭窗口。")
            return
        self.after_cancel(self._poll_job)
        self.destroy()



class App(tk.Tk):
    def __init__(self):
        super().__init__()

        self.title(APP_TITLE + " · 柱体识别与精密测量")
        screen_w, screen_h = self.winfo_screenwidth(), self.winfo_screenheight()
        self.geometry(f"{min(1600, screen_w - 60)}x{min(960, screen_h - 90)}")
        self.minsize(min(1050, screen_w - 60), min(680, screen_h - 90))

        self.q = queue.Queue()
        self.running = False
        self.last_dir = core.INPUT_DIR

        self._orig_bgr = None
        self._tool_bgr = None
        self._user_bgr = None
        self._photos = []
        self._scale = 1.0
        self._img_x = 0
        self._img_y = 0
        self._ow = 0
        self._oh = 0
        self._resize_job = None
        # 最近一次 _tool 综合图包含的柱子数量，用于在 _user 图先到达时
        # 预估 _tool 综合图的固有拼图尺寸，保证缩放比稳定不跳变
        self._n_columns = 0

        self._roi = None
        self._drag = None

        # 多量测共存：每条记录 {"id", "type": "dist"|"angle", "points", "active"}
        self._measures = []
        self._measure_next_id = 1
        # 直线量测拖拽状态。_measure_drag 为 (id, 0/1) 时表示正在拖动某条量测的 A/B。
        self._measure_drag = None
        self._measure_creating = None
        self._measure_moved = False
        self._measure_preview_point = None
        self._line_profile_data = None
        self._line_profile_selected_x = None
        self._m2_preview = None

        # 灰度曲线：模式（直线 / 横向行 / 纵向列）、选点、量测端点
        self._profile_meta = {"mode": "line"}
        self._profile_pick = None
        self._profile_span = []
        # Matplotlib 曲线上的可拖拽对象："pick"、"span0" 或 "span1"。
        self._profile_drag = None

        self._last_img_name = None
        self._analysis_cache = {"tool": None, "user": None}
        self._file_cache = {}
        self._last_image_path = None
        self._loading_scale = False
        self._pending_scale_paths = set()
        self._pending_scale_edits = {}
        self._file_list_paths = {}
        self._comparison_samples = {}
        self._baseline_window = None
        self._help_window = None
        self._display_scale = validate_scale()
        self._last_stat_src = {"tool": None, "user": None}
        self._analyzed = []

        self._live_job = None
        self._live_dirty = False
        self._scale_job = None
        self._scale_dirty = False

        self._build_ui()
        self._refresh_files()
        self._load_selected_scale()
        self.combo.bind("<<ComboboxSelected>>", self._show_selection)
        self._show_selection()

        # 识别参数变化 -> 防抖重识别
        for var in self.spins.values():
            var.trace_add("write", self._schedule_live)

        # 比例尺变化 -> 只重导出/重统计，不做检测
        for var in self.scale_vars.values():
            var.trace_add("write", self._on_scale_var_change)

        self._queue_job = self.after(80, self._drain_queue)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # -----------------------------------------------------------------
    # UI
    # -----------------------------------------------------------------



    def _build_ui(self):
        try:
            ttk.Style(self).theme_use("clam")
        except Exception:
            pass

        try:
            st = ttk.Style(self)
            st.configure(".", font=("Microsoft YaHei UI", 9), background="#f4f7f8", foreground="#19383e")
            st.configure("TButton", padding=(10, 6))
            st.configure("Accent.TButton", background="#08786f", foreground="white", font=("Microsoft YaHei UI", 9, "bold"))
            st.map("Accent.TButton", background=[("active", "#065e56"), ("disabled", "#bbc6d4")])
            st.configure("Treeview", rowheight=27, background="white", fieldbackground="white")
            st.configure("Treeview.Heading", font=("Microsoft YaHei UI", 9, "bold"), padding=5)
            st.configure("TNotebook.Tab", padding=(16, 7))
            st.configure(
                "TLabelframe.Label",
                font=("Microsoft YaHei UI", 9, "bold"),
                foreground="#14675e"
            )
        except Exception:
            pass

        menubar = tk.Menu(self, tearoff=0)
        menubar.add_command(label="Baseline 对比", command=self._open_baseline)
        help_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="帮助", menu=help_menu)
        help_menu.add_command(label="快速上手", command=lambda: self._show_doc("快速上手", QUICKSTART_HELP))
        help_menu.add_command(label="每图比例尺", command=lambda: self._show_doc("每图比例尺", SCALE_HELP))
        help_menu.add_command(label="Baseline 对比指南", command=lambda: self._show_doc("Baseline 对比", BASELINE_HELP))
        help_menu.add_separator()
        help_menu.add_command(
            label="识别流程（含纵向扫描）",
            command=self._show_pipeline
        )
        help_menu.add_command(label="参数说明", command=self._show_params_help)
        help_menu.add_command(
            label="统计公式",
            command=lambda: self._show_doc("统计公式", FORMULA_HELP)
        )
        help_menu.add_command(
            label="Profile 计算公式",
            command=lambda: self._show_doc("Profile 计算公式", PROFILE_FORMULA_HELP)
        )
        help_menu.add_command(
            label="step1–10 算法详解",
            command=lambda: self._show_doc("step1–10 算法详解", STEP_HELP)
        )
        help_menu.add_separator()
        help_menu.add_command(
            label="形貌判定说明",
            command=lambda: self._show_doc("形貌判定说明", SHAPE_HELP)
        )
        help_menu.add_command(
            label="灰度曲线与量测说明",
            command=lambda: self._show_doc("灰度曲线与量测说明", PROFILE_HELP)
        )
        help_menu.add_command(
            label="输出文件说明",
            command=lambda: self._show_doc("输出文件说明", FILE_TAG_HELP)
        )
        help_menu.add_separator()
        help_menu.add_command(label="关于", command=self._show_about)
        self.config(menu=menubar)

        header = tk.Frame(self, bg="#123b40")
        header.pack(fill="x")
        tk.Label(header, text="PR 截面分析", font=("Microsoft YaHei UI", 16, "bold"),
                 fg="white", bg="#123b40").pack(side="left", padx=15, pady=6)
        self.folder_summary = tk.StringVar()
        tk.Label(header, textvariable=self.folder_summary, fg="#c0e6df", bg="#123b40",
                 font=("Microsoft YaHei UI", 10)).pack(side="right", padx=16)
        top = ttk.Frame(self)
        top.pack(fill="x", padx=10, pady=(8, 4))

        ttk.Label(top, text="图像文件夹：").pack(side="left")

        default_dir = core.INPUT_DIR
        if getattr(sys, "frozen", False):
            default_dir = os.path.dirname(os.path.abspath(sys.executable))
            if os.path.basename(default_dir).lower() == "dist" and not collect_images(default_dir):
                default_dir = os.path.dirname(default_dir)

        self.var_dir = tk.StringVar(value=default_dir)
        self.entry_dir = ttk.Entry(top, textvariable=self.var_dir, width=32)
        self.entry_dir.pack(side="left", padx=4)

        ttk.Button(top, text="浏览文件夹", command=self._browse_dir).pack(side="left")
        ttk.Button(top, text="选择图片", command=self._browse_file).pack(side="left", padx=4)

        self.var_sel = tk.StringVar()
        self.combo = ttk.Combobox(
            top,
            textvariable=self.var_sel,
            state="readonly",
            width=18
        )
        self.combo.pack(side="left", padx=(8, 2), fill="x", expand=True)
        self.entry_dir.bind("<Return>", lambda e: (self._refresh_files(), self._show_selection()))

        actions = ttk.Frame(self)
        actions.pack(fill="x", padx=10, pady=(0, 6))
        self.btn_run1 = ttk.Button(
            actions,
            style="Accent.TButton",
            text="识别当前图片",
            command=self._start_single
        )
        self.btn_run1.pack(side="left", padx=4)

        self.btn_run_all = ttk.Button(
            actions,
            text="识别整个文件夹",
            command=self._start_batch
        )
        self.btn_run_all.pack(side="left", padx=2)

        self.btn_open = ttk.Button(
            actions,
            text="查看结果目录",
            command=self._open_output
        )
        self.btn_open.pack(side="left", padx=4)

        body = ttk.Panedwindow(self, orient="horizontal")
        body.pack(fill="both", expand=True, padx=10, pady=(2, 4))

        # 左
        left = ttk.Frame(body, width=300)
        body.add(left, weight=0)
        left.pack_propagate(False)

        advanced = ttk.Frame(left)
        advanced_open = tk.BooleanVar(value=False)
        def toggle_advanced():
            if advanced_open.get():
                advanced.pack(fill="x", after=toggle_button)
            else:
                advanced.pack_forget()
        toggle_button = ttk.Checkbutton(left, text="高级识别参数", variable=advanced_open,
                                        command=toggle_advanced)
        toggle_button.pack(anchor="w", padx=6, pady=(3, 0))
        pf = ttk.LabelFrame(advanced, text="柱宽与极性")
        pf.pack(fill="x", padx=4, pady=(2, 6))

        self.spins = {}

        for i, spec in enumerate(MAIN_PARAMS):
            attr, name, kind, lo, hi, inc = spec
            row = i
            col = 0

            cell = ttk.Frame(pf)
            cell.grid(row=row, column=col, sticky="w", padx=6, pady=3)

            ttk.Label(cell, text=name).pack(side="left")

            var = tk.StringVar(value=str(getattr(core, attr)))
            tk.Spinbox(
                cell,
                from_=lo,
                to=hi,
                increment=inc,
                width=7,
                textvariable=var,
                font=("Segoe UI", 10)
            ).pack(side="left", padx=3)

            self.spins[attr] = var

        ttk.Label(
            pf,
            text=(
                "binary 粗定位 → 行列灰度精修。"
                "整图保留完整边柱。每图仅保存最近一次成功识别的 ROI。"
            ),
            foreground="#666666",
            wraplength=266,
            justify="left"
        ).grid(
            row=len(MAIN_PARAMS),
            column=0,
            columnspan=2,
            sticky="w",
            padx=8,
            pady=(4, 6)
        )

        polarity_row = ttk.Frame(advanced)
        polarity_row.pack(fill="x", padx=10, pady=(0, 8))
        ttk.Label(polarity_row, text="柱体明暗").pack(side="left")
        self.var_polarity = tk.StringVar(value={"bright": "亮柱（推荐）", "dark": "暗柱", "auto": "自动（需核对）"}[core.PILLAR_POLARITY])
        self.combo_polarity = ttk.Combobox(polarity_row, textvariable=self.var_polarity, state="readonly", width=18,
                                          values=("亮柱（推荐）", "暗柱", "自动（需核对）"))
        self.combo_polarity.pack(side="left", padx=6)
        self.var_polarity.trace_add("write", self._schedule_live)
        sf = ttk.LabelFrame(left, text="当前图片标定")
        sf.pack(fill="x", padx=4)

        self.scale_vars = {}
        self.scale_widgets = []

        for attr, name, lo, hi, inc in [
            ("SCALE_PIXELS", "比例尺长度(px)", 1, 100000, 1),
            ("SCALE_NM", "实际长度(nm)", 0.01, 100000, 0.5),
        ]:
            cell = ttk.Frame(sf)
            cell.pack(fill="x", padx=8, pady=3)

            ttk.Label(cell, text=name).pack(side="left")

            var = tk.StringVar(value=str(getattr(core, attr)))
            spin = tk.Spinbox(
                cell,
                from_=lo,
                to=hi,
                increment=inc,
                width=10,
                textvariable=var,
                font=("Segoe UI", 10)
            )
            spin.pack(side="left", padx=4)
            self.scale_widgets.append(spin)

            self.scale_vars[attr] = var

        self.lbl_scale_info = ttk.Label(sf, text="")
        self.lbl_scale_info.pack(anchor="w", padx=8, pady=(0, 3))



        ttk.Label(
            sf,
            text="双击列表里的 nm/px，输入比例尺后按 Enter。",
            foreground="#777777",
            wraplength=266,
            justify="left"
        ).pack(anchor="w", padx=8, pady=(2, 6))

        ttk.Button(sf, text="打开当前图的识别步骤", command=self._open_process).pack(fill="x", padx=8, pady=5)
        self._update_scale_info()

        hf = ttk.LabelFrame(left, text="图片列表")
        hf.pack(fill="both", expand=True, padx=4, pady=(8, 4))

        file_body = ttk.Frame(hf)
        file_body.pack(fill="both", expand=True, padx=5, pady=4)
        self.lst_files = ttk.Treeview(file_body, columns=("scale","state"), height=7, selectmode="browse")
        self.lst_files.heading("#0", text="图像")
        self.lst_files.column("#0", width=142, minwidth=85, stretch=True)
        self.lst_files.heading("scale", text="nm/px")
        self.lst_files.column("scale", width=78, minwidth=60, stretch=False, anchor="e")
        self.lst_files.heading("state", text="状态")
        self.lst_files.column("state", width=60, minwidth=48, stretch=False, anchor="e")
        file_scroll = ttk.Scrollbar(file_body, orient="vertical", command=self.lst_files.yview)
        self.lst_files.configure(yscrollcommand=file_scroll.set)
        self.lst_files.pack(side="left", fill="both", expand=True)
        file_scroll.pack(side="right", fill="y")
        self.lst_files.bind("<<TreeviewSelect>>", self._on_pick_file)
        self.lst_files.bind("<Double-1>", self._list_scale_edit)
        self.btn_image_scale = ttk.Button(hf, text="设置所选图比例尺…", command=self._edit_image_scale)
        self.btn_image_scale.pack(fill="x", padx=6, pady=(0, 5))

        # 中
        mid = ttk.Frame(body)
        body.add(mid, weight=1)
        self.frm_mid = mid

        tools = ttk.Frame(mid)
        tools.pack(fill="x", pady=(0, 2))
        roi_actions = ttk.Frame(mid)
        roi_actions.pack(fill="x", pady=(0, 3))

        self.var_canvas_tool = tk.StringVar(value="roi")

        for text, value in [
            ("框选区域", "roi"),
            ("直线量测", "dist"),
            ("角度量测", "angle"),
        ]:
            ttk.Radiobutton(
                tools,
                text=text,
                value=value,
                variable=self.var_canvas_tool,
                command=self._on_tool_change
            ).pack(side="left", padx=(0, 10))

        self.btn_roi_run = ttk.Button(
            roi_actions,
            text="识别最新 ROI",
            command=self._start_roi
        )
        self.btn_roi_run.pack(side="right")

        self.btn_roi_clear = ttk.Button(
            roi_actions,
            text="清除标记",
            command=self._clear_canvas_marks
        )
        self.btn_roi_clear.pack(side="right", padx=8)

        self.lbl_roi_info = ttk.Label(
            mid,
            text=(
                "在原图拖出矩形，再点「识别最新 ROI」。"
            ),
            foreground="#555555"
        )
        self.lbl_roi_info.pack(fill="x", pady=(0, 2))

        workspace = ttk.Frame(mid)
        workspace.pack(fill="both", expand=True)
        workspace.columnconfigure(0, weight=1)
        workspace.rowconfigure(0, weight=1, uniform="images")
        workspace.rowconfigure(1, weight=1, uniform="images")
        orig_row = ttk.Panedwindow(workspace, orient="horizontal")
        orig_row.grid(row=0, column=0, sticky="nsew")

        self.frm_orig = ttk.LabelFrame(orig_row, text="原始图像")
        orig_row.add(self.frm_orig, weight=1)

        self.cv_orig = tk.Canvas(
            self.frm_orig,
            bg="#f2f4f7",
            highlightthickness=0,
            cursor="crosshair"
        )
        self.cv_orig.pack(fill="both", expand=True)
        self._bind_canvas()

        self.frm_line_profile = None
        if MATPLOTLIB_AVAILABLE:
            self.frm_line_profile = ttk.LabelFrame(
                orig_row,
                text="实时灰度曲线"
            )
            orig_row.add(self.frm_line_profile, weight=1)

            ctl = ttk.Frame(self.frm_line_profile)
            ctl.pack(fill="x", padx=4, pady=(4, 0))
            pos_ctl = ttk.Frame(self.frm_line_profile)
            pos_ctl.pack(fill="x", padx=4, pady=2)

            self.var_profile_mode = tk.StringVar(value="直线剖面")
            ttk.Combobox(
                ctl,
                textvariable=self.var_profile_mode,
                state="readonly",
                width=11,
                values=("直线剖面", "横向行剖面", "纵向列剖面")
            ).pack(side="left")
            self.var_profile_mode.trace_add("write", self._on_profile_mode_change)

            ttk.Label(pos_ctl, text="行 y / 列 x：").pack(side="left", padx=(8, 0))
            self.var_profile_pos = tk.StringVar(value="0")
            self.spn_profile_pos = tk.Spinbox(
                pos_ctl,
                from_=0,
                to=0,
                width=6,
                textvariable=self.var_profile_pos,
                command=self._on_profile_pos_change
            )
            self.spn_profile_pos.pack(side="left")
            self.spn_profile_pos.bind("<Return>", self._on_profile_pos_edit)
            self.spn_profile_pos.bind("<FocusOut>", self._on_profile_pos_edit)

            ttk.Button(
                ctl,
                text="清除量测",
                command=self._clear_profile_measure
            ).pack(side="right")

            self._line_profile_fig = Figure(
                figsize=(4, 2.2),
                dpi=100,
                facecolor="#f7f9fc",
                edgecolor="#d6dee8",
            )
            self._line_profile_ax = self._line_profile_fig.add_subplot(111)
            self._line_profile_canvas = FigureCanvasTkAgg(
                self._line_profile_fig,
                master=self.frm_line_profile
            )
            self._line_profile_canvas.get_tk_widget().configure(
                background="#f7f9fc",
                highlightthickness=0,
            )
            self._line_profile_canvas.get_tk_widget().pack(fill="both", expand=True)
            self._line_profile_canvas.mpl_connect(
                "button_press_event",
                self._on_profile_click
            )
            self._line_profile_canvas.mpl_connect(
                "motion_notify_event",
                self._on_profile_motion
            )
            self._line_profile_canvas.mpl_connect(
                "button_release_event",
                self._on_profile_release
            )

            self.lbl_profile_info = ttk.Label(
                self.frm_line_profile,
                text=(
                    "曲线交互：单击定位；Shift+单击/右键选两点；"
                    "拖动橙色端点可同步调整图片测量线。"
                ),
                foreground="#555555",
                wraplength=420,
                justify="left"
            )
            self.lbl_profile_info.pack(fill="x", padx=4, pady=(0, 4))

        result_row = ttk.Frame(workspace)
        result_row.grid(row=1, column=0, sticky="nsew", pady=(8, 0))

        self.frm_tool = ttk.LabelFrame(result_row, text="整图轮廓 · 右键管理柱子")
        self.frm_tool.pack(side="left", fill="both", expand=True, padx=(0, 2))
        # 锁定面板尺寸，稍后动态设置为正方形
        self.frm_tool.pack_propagate(False)



        self.lbl_tool = tk.Label(
            self.frm_tool,
            text="（尚无自动识别结果）",
            bg="white",
            fg="#999999",
            anchor="nw",
        )
        # 固定锚点为左上角，避免与 _user 预览尺寸不同时位置跳动
        self.lbl_tool.pack(fill="both", expand=True)
        # 锁定面板尺寸：只随窗口布局变化，不随图片请求尺寸反馈伸缩，
        # 否则"大图撑大面板->缩放变小->面板回弹"会循环，预览忽大忽小
        self.frm_tool.pack_propagate(False)
        # 左键点击结果图删除命中的柱子（重编号/重统计/重渲染）
        self.lbl_tool.bind("<Button-3>", lambda e: self._on_result_label_click("_tool", e))

        tool_btns = ttk.Frame(self.frm_tool)
        tool_btns.pack(pady=3)
        self.btn_restore_tool = ttk.Button(
            tool_btns,
            text="撤销轮廓排除",
            command=lambda: self._restore_columns("_tool"),
            state="disabled",
        )
        self.btn_restore_tool.pack(side="left", padx=(0, 4))
        ttk.Button(
            tool_btns,
            text="保存预览图…",
            command=lambda: self._save_preview_img("tool")
        ).pack(side="left")

        self.frm_user = ttk.LabelFrame(result_row, text="最新 ROI · 右键管理柱子")
        self.frm_user.pack(side="left", fill="both", expand=True, padx=(2, 0))
        # 锁定面板尺寸，稍后动态设置为正方形
        self.frm_user.pack_propagate(False)

        self.lbl_user = tk.Label(
            self.frm_user,
            text="（尚无人工识别结果）",
            bg="white",
            fg="#999999",
            anchor="nw",
        )
        # 固定锚点为左上角，与 _tool 预览保持一致
        self.lbl_user.pack(fill="both", expand=True)
        # 与 frm_tool 相同：锁定面板尺寸，保证两预览区域大小恒定
        self.frm_user.pack_propagate(False)
        # ROI 结果图同样支持点击删除柱子
        self.lbl_user.bind("<Button-3>", lambda e: self._on_result_label_click("_user", e))

        user_btns = ttk.Frame(self.frm_user)
        user_btns.pack(pady=3)
        self.btn_restore_user = ttk.Button(
            user_btns,
            text="撤销轮廓排除",
            command=lambda: self._restore_columns("_user"),
            state="disabled",
        )
        self.btn_restore_user.pack(side="left", padx=(0, 4))
        ttk.Button(
            user_btns,
            text="保存预览图…",
            command=lambda: self._save_preview_img("user")
        ).pack(side="left")

        mid.bind("<Configure>", self._on_mid_resize)
        # 初始化预览区为正方形
        self._resize_preview_squares()

        # 右
        right = ttk.Notebook(body, width=390)
        body.add(right, weight=0)
        right.pack_propagate(False)

        self._stat_blocks = {}
        for kind, title in [
            ("tool", "整图测量"),
            ("user", "最新 ROI 测量"),
        ]:
            blk = self._make_stats_block(right, kind, title)
            right.add(blk["frame"], text="自动统计" if kind == "tool" else "ROI 统计")
            blk["save"].configure(
                command=lambda k=kind: self._save_stats_txt(k)
            )
            self._stat_blocks[kind] = blk

        # 底
        bar = ttk.Frame(self)
        bar.pack(fill="x", side="bottom", padx=10, pady=(0, 6))

        self.var_status = tk.StringVar(value="就绪")
        ttk.Label(bar, textvariable=self.var_status).pack(side="left")

        self.pbar = ttk.Progressbar(
            bar,
            mode="determinate",
            length=260,
            maximum=100
        )
        self.pbar.pack(side="right", padx=(10, 4))

        self.lbl_pct = ttk.Label(bar, text="0%", width=5)
        self.lbl_pct.pack(side="right")

    def _make_stats_block(self, parent, kind, title):
        frame = ttk.LabelFrame(parent, text=title)

        summary_var = tk.StringVar(value="（尚无结果）")
        ttk.Label(
            frame,
            textvariable=summary_var,
            foreground="#555555",
            wraplength=345
        ).pack(anchor="w", padx=6, pady=(2, 0))

        body = ttk.Frame(frame)
        body.pack(fill="both", expand=True, padx=4, pady=2)

        tree = ttk.Treeview(
            body,
            columns=("avg",),
            show="tree headings",
            selectmode="none"
        )

        tree.heading("#0", text="计算项")
        tree.column("#0", width=170, minwidth=130, anchor="w", stretch=True)

        ys = ttk.Scrollbar(body, orient="vertical", command=tree.yview)
        xs = ttk.Scrollbar(body, orient="horizontal", command=tree.xview)
        tree.configure(yscrollcommand=ys.set, xscrollcommand=xs.set)

        tree.grid(row=0, column=0, sticky="nsew")
        ys.grid(row=0, column=1, sticky="ns")
        xs.grid(row=1, column=0, sticky="ew")

        body.grid_rowconfigure(0, weight=1)
        body.grid_columnconfigure(0, weight=1)

        foot = ttk.Frame(frame)
        foot.pack(fill="x", padx=4, pady=(0, 3))

        save = ttk.Button(foot, text="保存统计表另存为…")
        save.pack(side="left")

        return {
            "frame": frame,
            "tree": tree,
            "var": summary_var,
            "save": save,
        }

    def _folder(self):
        f = self.var_dir.get().strip().strip('"')
        return os.path.normpath(f or core.INPUT_DIR)

    def _list_images(self):
        folder = self._folder()
        if not os.path.isdir(folder):
            return []
        return collect_images(folder)

    def _refresh_files(self):
        names = [os.path.basename(p) for p in self._list_images()]
        self.folder_summary.set(f"当前文件夹   {len(names)} 张图片")
        self.combo["values"] = names

        if names and self.var_sel.get() not in names:
            self.var_sel.set(names[0])
        elif not names:
            self.var_sel.set("")

        self._scan_existing_results()
        self._load_selected_scale()

    def _scan_existing_results(self):
        folder = self._folder()
        if not os.path.isdir(folder):
            return

        for p in self._list_images():
            stem = os.path.splitext(os.path.basename(p))[0]
            cand_dirs = [image_result_dir(p) / "整图", image_result_dir(p) / "ROI", folder, os.path.join(folder, stem)]
            found = False

            for d in cand_dirs:
                if not os.path.isdir(d):
                    continue

                for fn in os.listdir(d):
                    if fn.startswith(stem + "_") and fn.endswith("_result.png"):
                        found = True
                        break

                if found:
                    break

            if found and os.path.abspath(p) not in self._analyzed:
                self._analyzed.append(os.path.abspath(p))

        self._refresh_analyzed_list()

    def _refresh_analyzed_list(self):
        self._file_list_paths = {}
        for i, entry in enumerate(self._list_images()):
            path = os.path.abspath(entry)
            if os.path.dirname(image_key(path)) != image_key(self._folder()):
                continue
            state = "已识别" if path in self._analyzed else "待识别"
            iid = str(i)
            self._file_list_paths[iid] = path
            scale = read_image_scale(path)
            options = dict(text=os.path.basename(path), values=(f"{scale['nm']/scale['pixels']:.6g}",state))
            if self.lst_files.exists(iid):
                self.lst_files.item(iid, **options)
            else:
                self.lst_files.insert("", "end", iid=iid, **options)
        for iid in self.lst_files.get_children():
            if iid not in self._file_list_paths:
                self.lst_files.delete(iid)

    def _selected_image_path(self):
        name = self.var_sel.get()
        return os.path.abspath(os.path.join(self._folder(), name)) if name else None

    def _set_scale_fields(self, scale):
        self._loading_scale = True
        try:
            self.scale_vars["SCALE_PIXELS"].set(f"{scale['pixels']:.12g}")
            self.scale_vars["SCALE_NM"].set(f"{scale['nm']:.12g}")
            self._update_scale_info()
        finally:
            self._loading_scale = False



    def _load_selected_scale(self, _event=None):
        if self._pending_scale_edits and not self.running:
            self._flush_scale_edits(refresh=False)
            self.after(80, self._run_scale_refresh)
        if hasattr(self, "scale_vars") and self._selected_image_path():
            self._set_scale_fields(read_image_scale(self._selected_image_path()))

    def _scale_from_fields(self):
        def number(key):
            return float(self.scale_vars[key].get().strip().replace("，", ".").replace(",", "."))
        return validate_scale({"pixels": number("SCALE_PIXELS"), "nm": number("SCALE_NM")})

    def _apply_image_scale(self, path, scale, refresh=True):
        if self.running:
            raise ValueError("请等待当前分析完成后修改比例尺")
        path = os.path.abspath(path)
        scale = save_image_scale(path, scale)
        if self._last_image_path and image_key(path) == image_key(self._last_image_path):
            self._display_scale = scale
        if self._selected_image_path() and image_key(path) == image_key(self._selected_image_path()):
            self._set_scale_fields(scale)
        self._pending_scale_paths.add(path)
        for sample in self._comparison_samples.values():
            if image_key(sample["source"]) == image_key(path):
                sample["nm_per_px"] = scale["nm"] / scale["pixels"]
        win = self._baseline_window
        if win is not None and win.winfo_exists():
            for sample in win.samples:
                if image_key(sample["source"]) == image_key(path):
                    sample["nm_per_px"] = scale["nm"] / scale["pixels"]
            win._refresh_samples()
        self._refresh_analyzed_list()
        if refresh:
            self._run_scale_refresh()
        self._refresh_line_profile_live()
        self._redraw_marks()

    def _flush_scale_edits(self, refresh=True):
        if self._scale_job is not None:
            self.after_cancel(self._scale_job)
            self._scale_job = None
        if self.running:
            self._scale_dirty = True
            return
        for key, (path, scale) in list(self._pending_scale_edits.items()):
            self._apply_image_scale(path, scale, refresh=False)
            del self._pending_scale_edits[key]
        if refresh:
            self._run_scale_refresh()

    def _list_scale_edit(self, event):
        if self.running or self.lst_files.identify_region(event.x,event.y) != "cell":
            return
        iid = self.lst_files.identify_row(event.y)
        if self.lst_files.identify_column(event.x) != "#1":
            return self._edit_image_scale(event)
        path = self._file_list_paths.get(iid)
        if not path:
            return
        box = self.lst_files.bbox(iid, "scale")
        if not box:
            return
        prior = getattr(self, "_scale_cell", None)
        if prior is not None and prior.winfo_exists():
            prior.destroy()
        field = ttk.Entry(self.lst_files, justify="right")
        self._scale_cell = field
        x,y,w,h = box
        field.place(x=x,y=y,width=w,height=h)
        scale = read_image_scale(path)
        field.insert(0, f"{scale['nm']/scale['pixels']:.12g}")
        field.selection_range(0, "end")
        field.focus_set()
        def commit(_event):
            try:
                ratio = float(field.get().strip().replace("，",".").replace(",","."))
                self._apply_image_scale(path, {"pixels":scale["pixels"],"nm":ratio*scale["pixels"]})
            except (ValueError, OSError) as exc:
                self.var_status.set(f"比例尺未保存 · {exc}")
                field.selection_range(0, "end")
                return "break"
            field.destroy()
            return "break"
        field.bind("<Return>", commit)
        field.bind("<Escape>", lambda e: field.destroy())
        field.bind("<FocusOut>", lambda e: field.destroy() if field.winfo_exists() else None)
        return "break"


    def _edit_image_scale(self, _event=None):
        if self.running:
            return
        selected = self.lst_files.selection()
        path = self._file_list_paths.get(selected[0]) if selected else self._selected_image_path()
        if not path:
            return
        scale = read_image_scale(path)
        dialog = tk.Toplevel(self)
        dialog.title("本图比例尺 · " + os.path.basename(path))
        dialog.transient(self)
        frame = ttk.Frame(dialog, padding=16)
        frame.pack(fill="both", expand=True)
        ttk.Label(frame, text=os.path.basename(path), font=("Microsoft YaHei UI", 11, "bold")).grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 12))
        px, nm = tk.StringVar(value=f"{scale['pixels']:g}"), tk.StringVar(value=f"{scale['nm']:g}")
        for row, title, variable in ((1,"标尺像素长度 (px)",px),(2,"标尺实际长度 (nm)",nm)):
            ttk.Label(frame,text=title).grid(row=row,column=0,sticky="w",pady=6,padx=(0,12))
            ttk.Entry(frame,textvariable=variable,width=16).grid(row=row,column=1,pady=6)
        ttk.Label(frame,text="只更新这张图的自动 / ROI 结果和 Baseline 数据。\n标定保存在图片目录，重开软件仍有效。",foreground="#5b6b7d").grid(row=3,column=0,columnspan=2,sticky="w",pady=12)
        def save():
            try:
                self._apply_image_scale(path,{"pixels":float(px.get()),"nm":float(nm.get())})
                dialog.destroy()
            except Exception as exc:
                messagebox.showerror("无法保存比例尺",str(exc),parent=dialog)
        ttk.Button(frame,text="保存本图标定",command=save,style="Accent.TButton").grid(row=4,column=1,sticky="e")
        dialog.grab_set()

    def _browse_dir(self):
        if self.running:
            return
        d = filedialog.askdirectory(
            initialdir=self._folder(),
            title="选择包含图片的文件夹"
        )
        if d:
            self.var_dir.set(os.path.normpath(d))
            self._refresh_files()
            self._show_selection()

    def _browse_file(self):
        if self.running:
            return
        f = filedialog.askopenfilename(
            initialdir=self._folder(),
            title="选择 PR 图像",
            filetypes=[
                ("TIF 图像", "*.tif *.tiff *.TIF *.TIFF"),
                ("PNG 图像", "*.png *.PNG"),
                ("JPG 图像", "*.jpg *.jpeg *.JPG *.JPEG"),
                ("BMP 图像", "*.bmp *.BMP"),
                ("所有文件", "*.*")
            ]
        )
        if f:
            self.var_dir.set(os.path.dirname(f))
            self._refresh_files()
            self.var_sel.set(os.path.basename(f))
            self._show_selection()

    def _on_pick_file(self, _evt=None):
        if self.running:
            return
        selected = self.lst_files.selection()
        if not selected:
            return
        path = self._file_list_paths.get(selected[0])
        if not path:
            return
        self.var_sel.set(os.path.basename(path))
        self._show_selection()

    def _show_selection(self, _event=None):
        if self.running:
            return
        path = self._selected_image_path() if self.var_sel.get() else None
        self._load_selected_scale()
        if not path or not os.path.isfile(path):
            self._last_stat_src = {"tool": None, "user": None}
            for block in self._stat_blocks.values():
                block["var"].set("等待选择图片")
                block["tree"].delete(*block["tree"].get_children())
            self._orig_bgr = self._tool_bgr = self._user_bgr = None
            self._last_image_path = self._last_img_name = self._roi = None
            self._analysis_cache = {"tool": None, "user": None}
            self.frm_tool.configure(text="整图轮廓 · 右键管理柱子")
            self.frm_user.configure(text="最新 ROI · 右键管理柱子")
            self.cv_orig.delete("all")
            self._put_previews()
            self.lbl_tool.configure(image="", text="等待整图识别")
            self.lbl_user.configure(image="", text="等待框选 ROI")
            self.var_status.set("选择包含截面图片的文件夹。")
            return
        caches = dict(self._file_cache.get(image_key(path), {}))
        original = next((p["img"] for p in caches.values()), None)
        if original is None:
            raw = imread_unicode(path)
            if raw is None:
                self.var_status.set("无法读取 " + os.path.basename(path))
                return
            original = cv2.cvtColor(to_gray8(raw), cv2.COLOR_GRAY2BGR)
        self._show_input(path, original)
        errors = []
        for tag in ("_tool", "_user"):
            try:
                payload = caches.get(tag) or load_detection_result(path, tag, original)
                if payload is not None:
                    self._set_preview(tag, original, payload["paint"], os.path.basename(path), payload)
            except (OSError, KeyError, ValueError, cv2.error) as exc:
                errors.append(str(exc))
        self._redraw_preview()
        if errors:
            self.var_status.set("读取历史结果失败 · " + " / ".join(errors))
        elif not any(self._analysis_cache.values()):
            self.var_status.set(f"已选中 {os.path.basename(path)} · 可识别整图或框选 ROI。")

    # -----------------------------------------------------------------
    # 参数收集与比例尺标定
    # -----------------------------------------------------------------

    def _collect_params(self):
        folder = self._folder()
        if not os.path.isdir(folder):
            raise ValueError("图像文件夹不存在")

        _sync_param("INPUT_DIR", folder)
        _sync_param("PILLAR_POLARITY", {"亮柱（推荐）": "bright", "暗柱": "dark", "自动（需核对）": "auto"}[self.var_polarity.get()])

        for attr, name, kind, *_ in MAIN_PARAMS:
            raw = self.spins[attr].get().strip().replace("，", ".").replace(",", ".")
            value = int(float(raw)) if kind == "int" else float(raw)

            if not math.isfinite(float(value)):
                raise ValueError(f"{name} 必须是有限数值")
            if attr == "AUTO_CD_ESTIMATE_PX" and value < 0:
                raise ValueError("估计 Line CD 只能填 0 或正数")
            if attr == "AUTO_CD_TOLERANCE_PX" and value <= 0:
                raise ValueError("允许误差必须大于 0 px")

            _sync_param(attr, value)

        self._collect_scale_only()

    def _collect_scale_only(self):
        self._flush_scale_edits(refresh=False)
        scale = self._scale_from_fields()
        path = self._selected_image_path()
        if path:
            previous = read_image_scale(path)
            if previous != scale:
                self._apply_image_scale(path, scale, refresh=False)
        _sync_param("INPUT_DIR", self._folder())

    def _update_scale_info(self):
        try:
            px = float(self.scale_vars["SCALE_PIXELS"].get())
            nm = float(self.scale_vars["SCALE_NM"].get())
            if px > 0:
                self.lbl_scale_info.configure(
                    text=f"换算：1 px = {nm / px:.6f} nm"
                )
                return
        except Exception:
            pass

        self.lbl_scale_info.configure(text="换算：请输入有效数值")

    # -----------------------------------------------------------------
    # 实时识别 / 比例尺轻量刷新
    # -----------------------------------------------------------------

    def _params_are_valid(self):
        for var in list(self.spins.values()) + list(self.scale_vars.values()):
            try:
                value = float(
                    var.get().strip()
                    .replace("，", ".")
                    .replace(",", ".")
                )
                if not math.isfinite(value):
                    return False
            except Exception:
                return False
        try:
            if float(self.spins["AUTO_CD_ESTIMATE_PX"].get()) < 0:
                return False
            if float(self.spins["AUTO_CD_TOLERANCE_PX"].get()) <= 0:
                return False
            if float(self.scale_vars["SCALE_PIXELS"].get()) <= 0:
                return False
            if float(self.scale_vars["SCALE_NM"].get()) <= 0:
                return False
        except Exception:
            return False
        return True

    def _schedule_live(self, *_args):
        if not self._last_img_name:
            return

        if not self._params_are_valid():
            return



        if self.running:
            self._live_dirty = True
            return

        if self._live_job is not None:
            self.after_cancel(self._live_job)

        self._live_job = self.after(320, self._run_live)

    # -----------------------------------------------------------------
    # 任务调度与执行（防抖 / 后台线程 / 队列消费）
    # -----------------------------------------------------------------

    def _run_live(self):
        self._live_job = None

        if self.running or not self._last_img_name:
            return

        p = self._last_image_path
        if not os.path.isfile(p):
            return

        self._start_jobs(
            [{"path": p, "mode": "full", "roi": None}],
            f"参数变化 → 自动重识别：{self._last_img_name}"
        )

    def _on_scale_var_change(self, *_args):
        if self._loading_scale:
            return
        self._update_scale_info()
        path = self._selected_image_path()
        if not path:
            return
        try:
            scale = self._scale_from_fields()
        except ValueError:
            self._pending_scale_edits.pop(image_key(path), None)
            if self._scale_job is not None:
                self.after_cancel(self._scale_job)
                self._scale_job = None
            return
        self._pending_scale_edits[image_key(path)] = (path, scale)
        if self.running:
            self._scale_dirty = True
            return
        if self._scale_job is not None:
            self.after_cancel(self._scale_job)
        def apply():
            self._scale_job = None
            try:
                self._flush_scale_edits()
            except Exception as exc:
                self.var_status.set("标定未保存：" + str(exc))
        self._scale_job = self.after(500, apply)

    def _run_scale_refresh(self):
        if self.running:
            self._scale_dirty = True
            return
        paths = list(self._pending_scale_paths)
        self._pending_scale_paths.clear()
        if not paths:
            return
        jobs = [(payload, read_image_scale(path)) for path in paths
                for payload in self._file_cache.get(image_key(path), {}).values()]
        if not jobs:
            self.var_status.set("本图比例尺已保存；下次分析将使用新标定。")
            return
        self._set_running(True)
        self.var_status.set("按各图独立比例尺更新尺寸、形貌和输出…")
        def worker():
            try:
                for payload, scale in jobs:
                    updated = update_detection_result(payload, payload["columns"], scale=scale)
                    self.q.put(("rescaled",updated))
                self.q.put(("scale_done",None))
            except Exception:
                self.q.put(("scale_done",traceback.format_exc()))
        threading.Thread(target=worker,daemon=True).start()

    # -----------------------------------------------------------------
    # 运行
    # -----------------------------------------------------------------

    def _make_cb(self, out_tag):
        def cb(orig, paint, name, payload):
            self.q.put(("img", out_tag, orig, paint, name, payload))
        return cb

    def _start_jobs(self, jobs, label):
        if self.running:
            return

        try:
            self._collect_params()
        except Exception as e:
            messagebox.showerror("参数错误", str(e))
            return

        if not jobs:
            return

        for j in jobs:
            if not os.path.isfile(j["path"]):
                messagebox.showwarning("提示", f"文件不存在：{j['path']}")
                return
            j["scale"] = read_image_scale(j["path"])

        self._set_running(True)
        self.last_dir = core.INPUT_DIR

        self.var_status.set(label)
        self.pbar.configure(maximum=len(jobs), value=0)
        self.lbl_pct.configure(text="0%")

        threading.Thread(
            target=self._worker,
            args=(jobs,),
            daemon=True
        ).start()

    def _start_single(self):
        name = self.var_sel.get()
        if not name:
            messagebox.showwarning("提示", "请先选择图像")
            return

        p = os.path.join(self._folder(), name)
        self._start_jobs(
            [{"path": p, "mode": "full", "roi": None}],
            f"准备分析：{name}"
        )

    def _start_batch(self):
        paths = self._list_images()
        if not paths:
            messagebox.showwarning("提示", "没有可识别的图片")
            return

        jobs = [
            {"path": p, "mode": "full", "roi": None}
            for p in paths
        ]

        self._start_jobs(
            jobs,
            f"准备批量分析：{len(paths)} 张"
        )

    def _start_roi(self):
        if self._roi is None or self._orig_bgr is None:
            messagebox.showwarning("提示", "请先框选 ROI")
            return

        if not self._last_img_name:
            return

        p = self._last_image_path
        if not os.path.isfile(p):
            messagebox.showwarning("提示", f"文件不存在：{p}")
            return

        self._start_jobs(
            [{
                "path": p,
                "mode": "roi",
                "roi": self._roi
            }],
            f"ROI 识别：{self._last_img_name}"
        )

    def _worker(self, jobs):
        total = len(jobs)
        ok = 0
        fails = []

        with open(os.devnull, "w", encoding="utf-8") as sink, \
                contextlib.redirect_stdout(sink), \
                contextlib.redirect_stderr(sink):

            for i, job in enumerate(jobs, 1):
                name = os.path.basename(job["path"])
                self.q.put(("prog", i, total, name))

                try:
                    if job["mode"] == "roi":
                        process_image_roi(
                            job["path"],
                            job["roi"],
                            on_image=self._make_cb("_user"), scale=job["scale"]
                        )
                    else:
                        process_image(
                            job["path"],
                            on_image=self._make_cb("_tool"), scale=job["scale"]
                        )

                    ok += 1
                except Exception:
                    tb = traceback.format_exc().strip().splitlines()
                    why = tb[-1] if tb else "未知错误"
                    fails.append(f"{name}: {why}")

        self.q.put(("done", ok, total, fails))



    def _set_running(self, on):
        self.running = bool(on)
        state = "disabled" if on else "normal"

        for widget in (
            self.btn_run1,
            self.btn_run_all,
            self.btn_open,
            self.btn_roi_run,
            self.btn_roi_clear,
            self.btn_image_scale,
            self.entry_dir,
            *self.scale_widgets,
        ):
            widget.configure(state=state)

        self.combo.configure(
            state="disabled" if on else "readonly"
        )
        self.lst_files.state(["disabled"] if on else ["!disabled"])

    # -----------------------------------------------------------------
    # 预览
    # -----------------------------------------------------------------

    def _bgr_to_photo(self, bgr):
        """
        直接让 OpenCV 按 BGR 编码 PNG。
        不再先 BGR->RGB 再交给 cv2.imencode，避免红蓝交换。
        """
        ok, buf = cv2.imencode(".png", bgr)
        if not ok:
            return None
        return tk.PhotoImage(data=buf.tobytes())

    def _cache_payload(self, payload):
        path = os.path.abspath(payload["path"])
        self._file_cache.setdefault(image_key(path), {})[payload["tag"]] = payload
        sample = comparison_sample(payload)
        key = (sample["source"], sample["mode"])
        previous = self._comparison_samples.get(key)
        if previous:
            sample["name"] = previous["name"]
        self._comparison_samples[key] = sample
        if path not in self._analyzed:
            self._analyzed.append(path)
        self._refresh_analyzed_list()
        win = self._baseline_window
        if win is not None and win.winfo_exists():
            import copy
            for old in win.samples:
                if (old["source"], old["mode"]) == key:
                    name = old["name"]
                    old.update(copy.deepcopy(sample), name=name)
                    win._refresh_samples()
                    break

    def _show_input(self, path, orig):
        name = os.path.basename(path)
        changed = self._last_image_path is None or image_key(self._last_image_path) != image_key(path)

        if changed:
            self._roi = None
            self._measures = []
            self._measure_drag = None
            self._measure_creating = None
            self._measure_moved = False
            self._measure_preview_point = None
            self._m2_preview = None
            self._tool_bgr = self._user_bgr = None
            self._analysis_cache = {"tool": None, "user": None}
            self.frm_tool.configure(text="整图轮廓 · 右键管理柱子")
            self.frm_user.configure(text="最新 ROI · 右键管理柱子")
            self._last_stat_src = {"tool": None, "user": None}
            for button in (self.btn_restore_tool, self.btn_restore_user):
                button.configure(state="disabled")
            self._n_columns = 0
            for block in self._stat_blocks.values():
                block["tree"].delete(*block["tree"].get_children())
                block["var"].set("（尚无结果）")
            self._line_profile_data = None
            self._profile_meta = {"mode": "line"}
            self._profile_pick = None
            self._profile_span = []
            self._profile_drag = None

        self._last_img_name = name
        self._last_image_path = path
        self._display_scale = read_image_scale(path)
        self.var_dir.set(os.path.dirname(path))
        self.var_sel.set(os.path.basename(path))
        self.combo.configure(values=[os.path.basename(p) for p in self._list_images()])
        self._set_scale_fields(self._display_scale)
        self.frm_orig.configure(text="原始图像 · " + name)
        self._orig_bgr = orig


    def _set_preview(self, tag, orig, paint, name, payload):
        if self._file_cache.get(image_key(payload["path"]), {}).get(tag) is not payload:
            payload = dict(payload, paint=paint)
            self._cache_payload(payload)
        path = os.path.abspath(payload["path"])
        self._show_input(path, orig)
        if tag == "_tool":
            self._tool_bgr = paint
            self._analysis_cache["tool"] = payload
            # 记录本次综合图的柱数，供 _tool 未到达时预估拼图尺寸
            try:
                self._n_columns = len(payload.get("columns", []) or [])
            except Exception:
                self._n_columns = 0
        else:
            self._user_bgr = paint
            self._analysis_cache["user"] = payload

        self._redraw_preview()

        kind = "tool" if tag == "_tool" else "user"
        self._populate_stats_tree(kind, payload["stats"])
        count = len(payload["columns"])
        restored_count = len(payload.get("columns_original", payload["columns"]))
        self._restore_button(tag).configure(state="normal" if count<restored_count else "disabled")

        self._last_stat_src[kind] = payload.get("stats_path")

        verdict = classification_text(payload["stats"]["morphology"]["classification"])
        frame = self.frm_tool if kind == "tool" else self.frm_user
        frame.configure(text=("整图" if kind == "tool" else "最新 ROI") + " · " + verdict)
        self.var_status.set(f"{name} · {len(payload['columns'])} 个结构 · {verdict}")

    def _redraw_preview(self):
        self._resize_job = None
        self.cv_orig.delete("all")
        self._photos = []

        if self._orig_bgr is None:
            return

        self.update_idletasks()

        oh, ow = self._orig_bgr.shape[:2]
        self._ow = ow
        self._oh = oh

        cw = max(self.cv_orig.winfo_width() - 4, 60)
        ch = max(self.cv_orig.winfo_height() - 4, 60)

        s = min(2.0, cw / ow, ch / oh)
        s = max(s, 0.02)
        self._scale = s

        draw = self._orig_bgr
        if abs(s - 1.0) > 0.001:
            draw = cv2.resize(
                draw,
                (max(1, int(ow * s)), max(1, int(oh * s))),
                interpolation=cv2.INTER_AREA
            )

        ph = self._bgr_to_photo(draw)
        if ph is not None:
            self._photos.append(ph)
            self._img_x = max(0, (cw - draw.shape[1]) // 2)
            self._img_y = max(0, (ch - draw.shape[0]) // 2)
            self.cv_orig.create_image(self._img_x, self._img_y, anchor="nw", image=ph)

        self._put_previews()
        self._redraw_marks()

        # 原图重绘后同步刷新灰度剖面（行/列模式会随图像尺寸更新）
        if MATPLOTLIB_AVAILABLE and hasattr(self, "var_profile_mode"):
            self._update_profile_series()
            self._draw_line_profile()
            self._draw_profile_overlay()

    def _tool_full_size(self, main_h, main_w):
        """按 render_combined 的拼图方式计算 _tool 综合图的固有尺寸。

        综合图 = 主图(含左轴 AXIS_MARGIN_L/下轴 AXIS_MARGIN_B)
                 + 底部 x 投影条(profile_h=120)
                 + 右侧逐柱 y 面板(每根 PANEL_W=100)。
        只依赖主图尺寸与柱子数量，与消息到达顺序无关，
        用于在 _tool 图尚未到达时预估缩放比，避免预览跳变。
        """
        n = max(int(self._n_columns or 0), 0)
        # 主图顶部含 RESULT_BANNER_H 横幅条（render_combined 主图整体加高）
        return main_h + 120 + RESULT_BANNER_H, main_w + PANEL_W * n

    @staticmethod
    def _label_client_size(label, frame):
        """取预览 Label 的实际可用客户区尺寸（像素）。

        Label 以 fill=both+expand 塞进 pack_propagate(False) 的
        LabelFrame，其 winfo_width/height 即图片可显示区域；窗口尚未
        布局（返回 1）或异常时回退到 "frame-8/-42" 旧估算。
        """
        try:
            lw = int(label.winfo_width())
            lh = int(label.winfo_height())
        except Exception:
            lw = lh = 0
        if lw > 8 and lh > 8:
            return max(lw - 2, 80), max(lh - 2, 60)
        fw = max(frame.winfo_width() - 8, 80)
        fh = max(frame.winfo_height() - 42, 60)
        return fw, fh

    def _put_previews(self):
        """tool 与 user 两个预览使用同一缩放比例，保证两边主图一样大、位置固定。

        _tool 综合图在主图右侧拼了逐柱面板（PANEL_W×柱数）、底部拼了
        投影条（120px），_user 图只有主图。缩放比按"_tool 综合图恰好
        放进其面板"计算（_tool 图更大，天然是受限的那张），再套用到
        两张整图上。这样：
        - 两预览的主图显示尺寸一致；
        - 缩放比只取决于面板大小与图像内容，与 _tool/_user 消息的
          到达顺序无关，预览不再忽大忽小；
        - 配合 anchor="nw"，图固定在各自面板左上角。
        """



        pairs = [
            ("tool", self._tool_bgr, self.frm_tool, self.lbl_tool),
            ("user", self._user_bgr, self.frm_user, self.lbl_user),
        ]

        # 确定参与统一缩放的"_tool 侧"整图尺寸：
        # 优先用已到达的 _tool 综合图；未到达时按固有拼图尺寸预估。
        tool_h = tool_w = None
        if self._tool_bgr is not None:
            tool_h, tool_w = self._tool_bgr.shape[:2]
        elif self._orig_bgr is not None:
            oh, ow = self._orig_bgr.shape[:2]
            tool_h, tool_w = self._tool_full_size(oh, ow + AXIS_MARGIN_L)

        if tool_h is None:
            # 两图都未就绪：清空 user 预览后返回
            if self._user_bgr is None:
                self.lbl_user.configure(image="", text="（尚无人工识别结果）")
            return

        # 改用 Label 实际客户区（winfo_*）计算统一缩放比，
        # 旧的 "frame-8/-42" 估算值偏大，预览图底部/右侧会被裁切。
        lw_t, lh_t = self._label_client_size(self.lbl_tool, self.frm_tool)
        common = max(0.02, min(2.0, lw_t / tool_w, lh_t / tool_h))

        for kind, bgr, frame, label in pairs:
            if bgr is None:
                label.configure(image="", text=(
                    "（尚无自动识别结果）" if kind == "tool"
                    else "（尚无人工识别结果）"
                ))
                continue

            h, w = bgr.shape[:2]
            s = common
            # 兜底：若统一缩放后仍超出自身面板（面板被压得很小），
            # 再按自身 fit 收缩，防止溢出
            lw, lh = self._label_client_size(label, frame)
            s = min(s, max(0.02, min(2.0, lw / w, lh / h)))

            draw = bgr
            if abs(s - 1.0) > 0.001:
                draw = cv2.resize(
                    draw,
                    (max(1, int(w * s)), max(1, int(h * s))),
                    interpolation=cv2.INTER_AREA
                )

            ph = self._bgr_to_photo(draw)
            if ph is not None:
                label._preview_scale = (draw.shape[1]/w, draw.shape[0]/h)
                self._photos.append(ph)
                label.configure(image=ph, text="")

    def _resize_preview_squares(self):
        """将两个预览区设为正方形，边长取可用宽度的 1/2 减去间隔。"""
        # 获取父容器的可用宽度
        parent = self.frm_tool.master
        row_width = parent.winfo_width()
        if row_width <= 0:
            # 如果父容器还未布局好，尝试用需求宽度
            row_width = parent.winfo_reqwidth()
        if row_width <= 0:
            return
        # 每个预览区的可用宽度约为 (总宽 - 间隔) / 2，再减去一点边距
        margin = 6  # 稍微减小边距，使预览区更大
        total_gap = 2  # 两个预览区之间的间隔
        square_size = (row_width - total_gap) // 2 - margin
        square_size = max(100, min(square_size, 760, max(100, parent.winfo_height() - 10)))  # 上限 760，大屏预览更大

        # 设置两个 LabelFrame 为正方形
        self.frm_tool.configure(width=square_size, height=square_size)
        self.frm_user.configure(width=square_size, height=square_size)

    def _on_mid_resize(self, _evt=None):
        # 先更新正方形尺寸
        self._resize_preview_squares()
        # 再重绘预览
        if self._orig_bgr is not None and self._resize_job is None:
            self._resize_job = self.after(120, self._redraw_preview)

    # -----------------------------------------------------------------
    # 结果预览图点击删除柱子（人工剔除误识别柱，可"恢复全部"）
    # -----------------------------------------------------------------

    def _restore_button(self, tag):
        return self.btn_restore_tool if tag == "_tool" else self.btn_restore_user

    def _label_click_to_main(self, label, event, main_w, main_h):
        """把结果预览 Label 上的点击坐标映射到主图内容像素坐标。

        预览图以 anchor="nw" 固定在 Label 左上角，缩放比按
        _put_previews 同款方式现算（Label 客户区 / 整图尺寸）。
        预览 paint = 主图（左轴 AXIS_MARGIN_L + 下轴 AXIS_MARGIN_B，
        带分类横幅时顶部再加 RESULT_BANNER_H）。主图内容区由原图尺寸
        (main_w, main_h) 与 paint 尺寸差定位：x 从 AXIS_MARGIN_L 起，
        y 从 paint 高 − main_h − AXIS_MARGIN_B 起（自动适配有无横幅）。
        点击落在主图内容区时返回主图坐标 (x, y)，否则 None。
        """
        bgr = self._tool_bgr if label is self.lbl_tool else self._user_bgr
        if bgr is None or main_w <= 0 or main_h <= 0:
            return None
        ih, iw = bgr.shape[:2]
        frame = self.frm_tool if label is self.lbl_tool else self.frm_user
        lw, lh = self._label_client_size(label, frame)
        if iw <= 0 or ih <= 0 or lw <= 0 or lh <= 0:
            return None
        sx, sy = getattr(label, "_preview_scale", (min(lw/iw,lh/ih),)*2)
        inset = label.winfo_pixels(label.cget("borderwidth")) + label.winfo_pixels(label.cget("highlightthickness"))
        px = (event.x-inset)/sx
        py = (event.y-inset)/sy
        # 主图内容区：左轴右侧；y 起点按 paint 与原图的高度差推得
        # （有横幅 = RESULT_BANNER_H，无横幅 = 0，两种布局都正确）
        y0 = ih - main_h - AXIS_MARGIN_B
        x0 = AXIS_MARGIN_L
        if y0 < 0 or not (x0 <= px < x0 + main_w and y0 <= py < y0 + main_h):
            return None
        return px - x0, py - y0

    def _on_result_label_click(self, tag, event):
        if self.running:
            return
        kind = "tool" if tag == "_tool" else "user"
        payload = self._analysis_cache.get(kind)
        if not payload:
            return
        label = self.lbl_tool if kind == "tool" else self.lbl_user
        h, w = payload["img"].shape[:2]
        point = self._label_click_to_main(label, event, w, h)
        hit = next((c for c in payload["columns"] if point is not None and
                    cv2.pointPolygonTest(c["contour"],point,False) >= 0),None)
        originals = payload.get("columns_original",payload["columns"])
        if not hasattr(self, "_column_menu"):
            self._column_menu = tk.Menu(self, tearoff=False)
        menu = self._column_menu
        menu.delete(0,"end")
        if hit is not None:
            name = ("Via" if hit.get("geometry") == "opening" else "PR") + str(hit["label"])
            menu.add_command(label=f"删除 {name} 并重算统计", command=lambda: self._delete_column_at(tag, hit))
        else:
            menu.add_command(label="在柱体轮廓内右键可删除", state="disabled")
        menu.add_command(label="恢复此图已删除的柱子", command=lambda: self._restore_columns(tag),
                         state="normal" if len(originals)>len(payload["columns"]) else "disabled")
        try:
            menu.tk_popup(event.x_root,event.y_root)
        finally:
            menu.grab_release()

    def _delete_column_at(self, tag, col):
        kind = "tool" if tag == "_tool" else "user"
        payload = self._analysis_cache.get(kind)
        if self.running or not payload or not any(c is col for c in payload["columns"]):
            return
        self._recompute_after_manual_edit(payload, tag, [c for c in payload["columns"] if c is not col])

    def _recompute_after_manual_edit(self, payload, tag, cols):
        try:
            updated = update_detection_result(payload, cols)
        except (OSError, ValueError, cv2.error) as exc:
            self.var_status.set(f"无法保存柱子选择 · {exc}")
            return
        self._set_preview(tag, updated["img"], updated["paint"], os.path.basename(updated["path"]), updated)
        self.var_status.set(f"已更新轮廓和统计 · 保留 {len(cols)} 个结构")

    def _restore_columns(self, tag):
        payload = self._analysis_cache.get("tool" if tag == "_tool" else "user")
        if not self.running and payload and "columns_original" in payload:
            self._recompute_after_manual_edit(payload, tag, payload["columns_original"])

    # -----------------------------------------------------------------
    # 画布交互（ROI 框选 / 测距 / 角度标注）
    # -----------------------------------------------------------------

    def _bind_canvas(self):
        self.cv_orig.bind("<ButtonPress-1>", self._cv_press)
        self.cv_orig.bind("<B1-Motion>", self._cv_move)
        self.cv_orig.bind("<ButtonRelease-1>", self._cv_release)
        self.cv_orig.bind("<Motion>", self._cv_hover)
        self.cv_orig.bind("<ButtonPress-3>", self._cv_right_press)

    def _tool(self):
        return self.var_canvas_tool.get()

    def _cv_to_orig(self, ex, ey):
        ox = int((ex - self._img_x) / max(self._scale, 1e-12))
        oy = int((ey - self._img_y) / max(self._scale, 1e-12))

        ox = min(max(ox, 0), max(0, self._ow - 1))
        oy = min(max(oy, 0), max(0, self._oh - 1))

        return ox, oy

    def _orig_to_cv(self, x, y):
        return (
            x * self._scale + self._img_x,
            y * self._scale + self._img_y
        )

    def _canvas_point_inside_image(self, ex, ey):
        """判断画布事件是否落在当前原图，而不是右侧/底部留白。"""
        if self._orig_bgr is None or self._ow <= 0 or self._oh <= 0:
            return False
        x0, y0 = float(self._img_x), float(self._img_y)
        x1 = x0 + float(self._ow) * float(self._scale)
        y1 = y0 + float(self._oh) * float(self._scale)
        return x0 <= float(ex) < x1 and y0 <= float(ey) < y1

    def _cv_right_press(self, e):
        """右键单击某条量测：弹出菜单删除该条（多量测共存时的删除入口）。"""
        if self.running or self._orig_bgr is None:
            return
        if not self._canvas_point_inside_image(e.x, e.y):
            return
        if not self._measures:
            return

        t = self._tool()
        types = ("dist",) if t == "dist" else ("angle",) if t == "angle" else None
        if types is None:
            return

        mid, idx = self._hit_measure(e.x, e.y, types=types)
        if mid is None:
            return

        m = self._measure_by_id(mid)
        if m is None:
            return

        menu = tk.Menu(self.cv_orig, tearoff=0)
        menu.add_command(
            label=f"删除该量测 ({m['type']})",
            command=lambda: self._delete_measure(mid),
        )
        try:
            menu.tk_popup(e.x_root, e.y_root)
        finally:
            menu.grab_release()

    def _delete_measure(self, mid):
        m = self._measure_by_id(mid)
        if m is None:
            return
        self._measures.remove(m)
        # 删除后把激活权交给最近一条同类量测（若存在）。
        if self._measures and not self._active_measure():
            self._measures[-1]["active"] = True
        self._measure_drag = None
        self._measure_creating = None
        self._measure_moved = False
        self._measure_preview_point = None
        self._m2_preview = None
        self._redraw_marks()
        # 激活量测变化后刷新直线剖面（若处于直线剖面模式）。
        self._refresh_profile_after_image_measure_change()

    def _on_tool_change(self):
        self._drag = None
        self._measure_drag = None
        self._measure_creating = None
        self._measure_moved = False
        self._measure_preview_point = None
        self._m2_preview = None

        t = self._tool()

        # 多量测共存：切换工具只清掉未完成的量测，已完成的全部保留
        # （dist 需 2 点、angle 需 3 点），激活权交给新工具类型的量测。
        keep = []
        for m in self._measures:
            done = (len(m["points"]) >= 3 if m["type"] == "angle"
                    else len(m["points"]) >= 2)
            if done:
                keep.append(m)
        self._measures = keep
        if self._measures:
            want = "dist" if t == "dist" else "angle" if t == "angle" else None
            if not any(m.get("active") and m["type"] == want
                       for m in self._measures):
                for m in self._measures:
                    m["active"] = False
                for m in reversed(self._measures):
                    if m["type"] == want:
                        m["active"] = True
                        break

        if t == "dist":
            self._roi = None
        else:
            self._roi = None

        self._profile_span = []
        self._profile_pick = None
        self._profile_drag = None
        if (MATPLOTLIB_AVAILABLE and hasattr(self, "var_profile_mode")
                and self.var_profile_mode.get() == "直线剖面"):
            self._line_profile_data = None
            self._profile_meta = {"mode": "line"}
        self._redraw_marks()
        if MATPLOTLIB_AVAILABLE and hasattr(self, "var_profile_mode"):
            self._draw_line_profile()
            self._draw_profile_overlay()

    def _clear_canvas_marks(self):
        self._roi = None
        self._measures = []
        self._measure_next_id = 1
        self._drag = None
        self._measure_drag = None
        self._measure_creating = None
        self._measure_moved = False
        self._measure_preview_point = None
        self._m2_preview = None
        self._line_profile_selected_x = None
        self._profile_span = []
        self._profile_pick = None
        self._profile_drag = None
        if (MATPLOTLIB_AVAILABLE and hasattr(self, "var_profile_mode")
                and self.var_profile_mode.get() == "直线剖面"):
            self._line_profile_data = None
            self._profile_meta = {"mode": "line"}
        self._redraw_marks()
        if MATPLOTLIB_AVAILABLE and hasattr(self, "var_profile_mode"):
            self._draw_line_profile()
            self._draw_profile_overlay()

    def _snap_point(self, base, target):
        bx, by = base
        tx, ty = target

        dx = tx - bx
        dy = ty - by

        if dx == 0 and dy == 0:
            return target, None

        angle = math.atan2(abs(dy), abs(dx))
        tol = math.radians(5.0)

        if angle < tol:
            return (tx, by), "H"

        if angle > math.pi / 2 - tol:
            return (bx, ty), "V"

        return target, None

    # ---------------- 多量测辅助 ----------------

    def _measure_by_id(self, mid):
        for m in self._measures:
            if m["id"] == mid:
                return m
        return None

    def _active_measure(self, types=None):
        """返回当前激活的量测（可按类型过滤），没有则 None。"""
        for m in reversed(self._measures):
            if not m.get("active"):
                continue
            if types is not None and m["type"] not in types:
                continue
            return m
        return None

    def _activate_measure(self, mid):
        for m in self._measures:
            m["active"] = (m["id"] == mid)

    def _point_to_segment_dist(self, p, a, b):
        """点到线段的最短距离（原图坐标，与屏幕像素同域比较）。"""
        px, py = float(p[0]), float(p[1])
        ax, ay = float(a[0]), float(a[1])
        bx, by = float(b[0]), float(b[1])
        dx, dy = bx - ax, by - ay
        seg2 = dx * dx + dy * dy
        if seg2 <= 1e-12:
            return math.hypot(px - ax, py - ay)
        t = ((px - ax) * dx + (py - ay) * dy) / seg2
        t = max(0.0, min(1.0, t))
        return math.hypot(px - (ax + t * dx), py - (ay + t * dy))

    def _hit_measure(self, ex, ey, types=None):
        """返回 (量测id, 端点索引或None)；未命中返回 (None, None)。

        端点以原图坐标保存，命中半径用屏幕像素计算，避免缩放后难以拖动。
        """
        if not self._measures:
            return None, None
        radius = max(10.0, min(24.0, 9.0 + 5.0 * float(self._scale)))
        line_thr = max(6.0, 8.0 * float(self._scale))

        best_mid, best_idx, best_d = None, None, float("inf")
        for m in reversed(self._measures):
            if types is not None and m["type"] not in types:
                continue
            pts = m["points"]
            for i, (x, y) in enumerate(pts):
                cx, cy = self._orig_to_cv(x, y)
                d = math.hypot(float(ex) - cx, float(ey) - cy)
                if d <= radius and d < best_d:
                    best_mid, best_idx, best_d = m["id"], i, d
            if best_mid is not None:
                continue
            if m["type"] == "dist" and len(pts) >= 2:
                d = self._point_to_segment_dist(
                    self._cv_to_orig(ex, ey), pts[0], pts[1])
                if d <= line_thr:
                    return m["id"], None
            elif m["type"] == "angle" and len(pts) >= 2:
                d1 = self._point_to_segment_dist(
                    self._cv_to_orig(ex, ey), pts[0], pts[1])
                d2 = self._point_to_segment_dist(
                    self._cv_to_orig(ex, ey), pts[1], pts[2]) if len(pts) >= 3 else 1e18
                if min(d1, d2) <= line_thr:
                    return m["id"], None
        if best_mid is not None:
            return best_mid, best_idx
        return None, None

    def _nearest_measure_endpoint(self, ex, ey):
        """兼容旧调用：返回 (量测id, 端点索引) 或 None。"""
        mid, idx = self._hit_measure(ex, ey, types=("dist",))
        if mid is None or idx is None:
            return None
        return (mid, idx)

    def _cv_press(self, e):
        if self.running or self._orig_bgr is None:
            return

        if not self._canvas_point_inside_image(e.x, e.y):
            return

        t = self._tool()

        if t == "roi":
            self._drag = (e.x, e.y)
            return

        p = self._cv_to_orig(e.x, e.y)

        if t == "dist":
            pending = self._active_measure(types=("dist",))
            if pending and len(pending["points"]) == 1 and p != pending["points"][0]:
                target, _ = self._snap_point(pending["points"][0],p)
                pending["points"].append(target)
                self._measure_preview_point = None
                self._refresh_line_profile_live()
                self._redraw_marks()
                return
            # 已有量测时，优先命中端点并进入拖拽；命中线身则仅激活；
            # 点在空白处才开始一条新量测（不再覆盖旧量测）。
            mid, idx = self._hit_measure(e.x, e.y, types=("dist",))
            if mid is not None and idx is not None:
                self._measure_drag = (mid, idx)
                self._measure_creating = None
                self._measure_moved = False
                self._m2_preview = None
                self._activate_measure(mid)
                return
            if mid is not None:
                # 点在线身上：只激活该量测，剖面随之切换。
                self._measure_drag = None
                self._measure_creating = None
                self._measure_moved = False
                self._m2_preview = None
                self._activate_measure(mid)
                self._refresh_profile_after_image_measure_change(
                    activate_line=True)
                self._redraw_marks()
                return

            self._measure_drag = None
            m = {"id": self._measure_next_id, "type": "dist",
                 "points": [p], "active": True}
            self._measure_next_id += 1
            for other in self._measures:
                other["active"] = False
            self._measures.append(m)
            self._measure_creating = m["id"]
            self._measure_moved = False
            self._measure_preview_point = p

            # 直线量测：A/B 一确定就立刻刷新灰度剖面（实时）
            self._refresh_line_profile_live()
            self._redraw_marks()
            return

        if t == "angle":
            act = self._active_measure(types=("angle",))
            if act is None or len(act["points"]) == 3:
                mid, idx = self._hit_measure(e.x,e.y,types=("angle",))
                if mid is not None:
                    self._activate_measure(mid)
                    self._measure_drag = (mid,idx) if idx is not None else None
                    self._redraw_marks()
                    return
                act = {"id":self._measure_next_id, "type":"angle", "points":[]}
                self._measure_next_id += 1
                self._measures.append(act)
                self._activate_measure(act["id"])
            if act["points"]:
                p, _ = self._snap_point(act["points"][-1],p)
            act["points"].append(p)
            self._measure_preview_point = None
            self._redraw_marks()

    def _cv_move(self, e):
        if self.running or self._orig_bgr is None:
            return

        t = self._tool()

        if t == "roi" and self._drag is not None:
            self._redraw_marks()

            x0, y0 = self._drag
            self.cv_orig.create_rectangle(
                x0, y0, e.x, e.y,
                outline="#ff3333",
                width=2,
                dash=(5, 3),
                tags="ovl"
            )
            return

        # 直线量测：新建中（A 已定、B 未定）时，鼠标移动即实时刷新灰度剖面
        if t == "dist" and self._measure_creating is not None:
            m = self._measure_by_id(self._measure_creating)
            if m is not None:
                p, _ = self._snap_point(m["points"][0], self._cv_to_orig(e.x, e.y))
                self._measure_moved = True
                self._measure_preview_point = p
                self._draw_dist_preview(p)
                return

        if t == "angle" and self._measure_drag is not None:
            mid, idx = self._measure_drag
            self._measure_by_id(mid)["points"][idx] = self._cv_to_orig(e.x,e.y)
            self._redraw_marks()
            return
        # 拖动已有量测的端点，图片、距离和灰度曲线同步更新。
        if t == "dist" and self._measure_drag is not None:
            m = self._measure_by_id(self._measure_drag[0])
            if m is not None and len(m["points"]) >= 2:
                idx = self._measure_drag[1]
                p = self._cv_to_orig(e.x, e.y)
                other = m["points"][1 - idx]
                p, _ = self._snap_point(other, p)
                m["points"][idx] = p
                self._m2_preview = None
                self._refresh_profile_after_image_measure_change()
                self._redraw_marks()

    def _cv_hover(self, e):
        """单击 A 后无需按住鼠标，也持续预览 A→光标的灰度曲线。"""
        if not self.running and self._tool()=="angle" and self._orig_bgr is not None:
            m = self._active_measure(types=("angle",))
            if m and len(m["points"])==2 and self._canvas_point_inside_image(e.x,e.y):
                self._measure_preview_point, _ = self._snap_point(m["points"][-1],self._cv_to_orig(e.x,e.y))
                self._redraw_marks()
            return
        if (self.running or self._orig_bgr is None or self._tool() != "dist"
                or self._measure_creating is not None
                or self._measure_drag is not None):
            return
        m = self._active_measure(types=("dist",))
        if m is None or len(m["points"]) != 1:
            return
        if not self._canvas_point_inside_image(e.x, e.y):
            return
        p, _ = self._snap_point(m["points"][0], self._cv_to_orig(e.x, e.y))
        self._measure_preview_point = p
        self._draw_dist_preview(p)

    def _cv_release(self, e):
        if self._measure_creating is not None:
            m = self._measure_by_id(self._measure_creating)
            if (m is not None and self._measure_moved
                    and len(m["points"]) >= 1):
                p, _ = self._snap_point(
                    m["points"][0], self._cv_to_orig(e.x, e.y))
                if p != m["points"][0]:
                    m["points"].append(p)
            self._measure_creating = None
            self._measure_moved = False
            self._measure_preview_point = None
            self._m2_preview = None
            self._refresh_profile_after_image_measure_change(activate_line=True)
            self._redraw_marks()
            return

        if self._measure_drag is not None:
            # Button release 也取一次最终坐标，避免松开时漏掉最后一个 motion 事件。
            m = self._measure_by_id(self._measure_drag[0])
            if (self._orig_bgr is not None and m is not None
                    and len(m["points"]) >= 2):
                idx = self._measure_drag[1]
                p = self._cv_to_orig(e.x, e.y)
                if m["type"] == "dist":
                    p, _ = self._snap_point(m["points"][1-idx],p)
                m["points"][idx] = p
                if m["type"] == "dist":
                    self._refresh_profile_after_image_measure_change()
                self._redraw_marks()
            self._measure_drag = None
            return

        if self._tool() != "roi" or self._drag is None:
            return

        x0, y0 = self._drag
        self._drag = None

        ax, ay = self._cv_to_orig(x0, y0)
        bx, by = self._cv_to_orig(e.x, e.y)

        if abs(bx - ax) < 3 and abs(by - ay) < 3:
            self._redraw_marks()
            return

        self._roi = (
            min(ax, bx),
            min(ay, by),
            max(ax, bx),
            max(ay, by),
        )

        self._redraw_marks()

    def _clear_overlays(self):
        self.cv_orig.delete("ovl")

    def _marker(self, x, y, fill, outline=None, radius=4):
        cx, cy = self._orig_to_cv(x, y)
        r = max(2, int(radius))

        self.cv_orig.create_oval(
            cx - r, cy - r,
            cx + r, cy + r,
            fill=fill,
            outline=outline or fill,
            tags="ovl"
        )

    def _redraw_marks(self):
        if self._orig_bgr is None:
            return

        self._clear_overlays()

        t = self._tool()

        if t == "roi" and self._roi is not None:
            x0, y0, x1, y1 = self._roi
            a = self._orig_to_cv(x0, y0)
            b = self._orig_to_cv(x1, y1)

            self.cv_orig.create_rectangle(
                a[0], a[1], b[0], b[1],
                outline="#ff0000",
                width=2,
                dash=(5, 3),
                tags="ovl"
            )

            self.lbl_roi_info.configure(
                text=f"ROI：({x0},{y0}) → ({x1},{y1})  "
                     f"{x1-x0+1}×{y1-y0+1}px",
                foreground="#cc0000"
            )

        self._draw_measurements()

    def _refresh_profile_after_image_measure_change(self, activate_line=False):
        """图片 A/B 变化后刷新直线曲线，并保持 span 的相对位置。"""
        if not MATPLOTLIB_AVAILABLE or not hasattr(self, "var_profile_mode"):
            return

        if self.var_profile_mode.get() != "直线剖面":
            if activate_line:
                self.var_profile_mode.set("直线剖面")
            return

        old_n = len(self._line_profile_data) if self._line_profile_data is not None else 0
        span_f = [float(i) / max(old_n - 1, 1) for i in self._profile_span[:2]]
        pick_f = (float(self._profile_pick) / max(old_n - 1, 1)
                  if self._profile_pick is not None and old_n else None)

        self._update_profile_series()
        new_n = len(self._line_profile_data) if self._line_profile_data is not None else 0
        if new_n:
            self._profile_span = [
                int(min(max(round(f * (new_n - 1)), 0), new_n - 1)) for f in span_f
            ]
            if pick_f is not None:
                self._profile_pick = int(min(max(round(pick_f * (new_n - 1)), 0), new_n - 1))
        else:
            self._profile_span = []
            self._profile_pick = None
        self._draw_line_profile()
        self._draw_profile_overlay()

    def _refresh_line_profile_live(self):
        """新建直线量测时立即切到并刷新直线灰度曲线。"""
        self._refresh_profile_after_image_measure_change(activate_line=True)

    def _draw_dist_preview(self, target):
        """A 已定、鼠标移动中：画 A→光标 的临时连线与实时剖面。"""
        m = self._measure_by_id(self._measure_creating) \
            if self._measure_creating is not None else None
        if m is None:
            m = self._active_measure(types=("dist",))
        if m is None or not m["points"]:
            return
        bx, by = target
        self._measure_preview_point = target
        self._redraw_marks()

        # 实时剖面：A → 当前光标。先保存 preview，再切换模式，避免
        # StringVar trace 在模式切换瞬间把曲线清空。
        if MATPLOTLIB_AVAILABLE and hasattr(self, "var_profile_mode"):
            self._m2_preview = (bx, by)
            try:
                if self.var_profile_mode.get() != "直线剖面":
                    self.var_profile_mode.set("直线剖面")
                self._update_profile_series(preview=(bx, by))
                self._draw_line_profile()
                self._draw_profile_overlay()
            finally:
                self._m2_preview = None

    def _measure_caption(self, x, y, text, tags=("ovl", "measure_value")):
        cv = self.cv_orig
        item = cv.create_text(x, y, text=text, fill="white", font=("Microsoft YaHei UI", 8), tags=tags)
        left, top, right, bottom = cv.bbox(item)
        dx = max(3 - left, min(0, cv.winfo_width() - 3 - right))
        dy = max(3 - top, min(0, cv.winfo_height() - 3 - bottom))
        cv.move(item, dx, dy)
        x0, y0 = self._cv_to_orig(left + dx, top + dy)
        x1, y1 = self._cv_to_orig(right + dx, bottom + dy)
        patch = self._orig_bgr[y0:y1 + 1, x0:x1 + 1]
        if patch.size and np.median(patch) >= 128:
            cv.itemconfigure(item, fill="#172126")

    def _length_text(self, pixels):
        nm = self._px_to_nm(pixels)
        return f"{nm:.2f} nm" if nm is not None else "—"

    def _profile_distance_text(self, pixels, px_digits, nm_digits):
        if self._profile_meta.get("mode") == "line":
            return self._length_text(pixels)
        text = f"{pixels:.{px_digits}f}px"
        nm = self._px_to_nm(pixels)
        return text + (f" ≈ {nm:.{nm_digits}f}nm" if nm is not None else "")

    def _draw_measurements(self):
        tool = self._tool()
        instruction = {"dist":"直线量测 · 点 A、B 或拖出一条线。", "angle":"角度量测 · 依次点击 A、顶点 V、C。"}
        info = instruction.get(tool)
        for m in self._measures:
            active = m.get("active") and tool == m["type"]
            pts = list(m["points"])
            size = 2 if m["type"]=="dist" else 3
            preview = active and len(pts)==size-1 and self._measure_preview_point is not None
            if preview:
                pts.append(self._measure_preview_point)
            coords = [self._orig_to_cv(*p) for p in pts]
            color = "#21a7ff" if m["type"]=="dist" else "#ffab43"
            for i, (a,b) in enumerate(zip(coords, coords[1:])):
                self.cv_orig.create_line(*a,*b,fill=color,width=3 if active else 2,
                                         dash=(4,3) if preview and i==len(coords)-2 else (),tags="ovl")
            for p in pts:
                self._marker(*p,color,radius=4 if active else 3)
            if len(pts)!=size:
                continue
            if m["type"]=="dist":
                a,b = coords
                text = self._length_text(math.dist(*pts))
                x,y = (a[0]+b[0])/2, (a[1]+b[1])/2-12
            else:
                result = self._angle_result({"points":pts})
                if result is None:
                    continue
                text = f"{result[0]:.2f}°"
                x,y = coords[1][0]+23,coords[1][1]-13
            self._measure_caption(x,y,text)
            if active:
                info = text
        if info is not None:
            self.lbl_roi_info.configure(text=info, foreground="#175a7a")

    # -----------------------------------------------------------------
    # 灰度剖面：直线 / 横向行 / 纵向列 + 选点定位 + 曲线量测
    # -----------------------------------------------------------------

    def _on_profile_mode_change(self, *_args):
        self._profile_pick = None
        self._profile_span = []
        self._profile_drag = None
        self._profile_pos_job = None
        self._update_profile_series()
        self._draw_line_profile()
        self._draw_profile_overlay()

    def _on_profile_pos_change(self):
        self._profile_pos_job = None
        self._update_profile_series()
        self._draw_line_profile()
        self._draw_profile_overlay()

    def _on_profile_pos_edit(self, _event=None):
        """Spinbox 键盘输入/失焦时立即更新行列剖面。"""
        if hasattr(self, "_profile_pos_job") and self._profile_pos_job is not None:
            try:
                self.after_cancel(self._profile_pos_job)
            except Exception:
                pass
        self._profile_pos_job = self.after(60, self._on_profile_pos_change)

    def _update_profile_series(self, preview=None):
        """按当前模式重算灰度曲线，并记录 index → 图像坐标 的映射。"""
        if self._orig_bgr is None or not MATPLOTLIB_AVAILABLE:
            return

        mode = self.var_profile_mode.get()

        try:
            pos = int(float(self.var_profile_pos.get()))
        except Exception:
            pos = 0

        h, w = self._orig_bgr.shape[:2]

        if mode == "横向行剖面":
            y = min(max(pos, 0), h - 1)
            data = self._orig_bgr[y, :, 0].astype(np.float32)
            self._profile_meta = {"mode": "row", "pos": y}
            self.spn_profile_pos.configure(to=max(h - 1, 0))
            if str(self.var_profile_pos.get()) != str(y):
                self.var_profile_pos.set(str(y))

        elif mode == "纵向列剖面":
            x = min(max(pos, 0), w - 1)
            data = self._orig_bgr[:, x, 0].astype(np.float32)
            self._profile_meta = {"mode": "col", "pos": x}
            self.spn_profile_pos.configure(to=max(w - 1, 0))
            if str(self.var_profile_pos.get()) != str(x):
                self.var_profile_pos.set(str(x))

        else:
            # 直线剖面：取当前激活的量测端点；鼠标拖动预览时用 preview 端点
            if preview is None:
                preview = getattr(self, "_m2_preview", None)
            m = self._active_measure(types=("dist",))
            a = m["points"][0] if m is not None and len(m["points"]) >= 1 else None
            b = (m["points"][1] if m is not None and len(m["points"]) >= 2
                 else preview)

            if a is None or b is None:
                self._line_profile_data = None
                self._profile_meta = {"mode": "line"}
                return

            ax, ay = a
            bx, by = b

            n = max(2, int(round(math.hypot(bx - ax, by - ay))) + 1)
            xs = np.clip(np.rint(np.linspace(ax, bx, n)).astype(int), 0, w - 1)



            ys = np.clip(np.rint(np.linspace(ay, by, n)).astype(int), 0, h - 1)

            data = self._orig_bgr[ys, xs, 0].astype(np.float32)
            self._profile_meta = {"mode": "line", "a": (ax, ay), "b": (bx, by)}

        self._line_profile_data = data

    def _profile_index_to_xy(self, idx):
        """曲线上的第 idx 个点 → 原始图像坐标 (x, y)。"""
        meta = self._profile_meta or {}
        data = self._line_profile_data

        if data is None or len(data) == 0:
            return None

        idx = int(min(max(int(idx), 0), len(data) - 1))
        mode = meta.get("mode")

        if mode == "row":
            return float(idx), float(meta.get("pos", 0))

        if mode == "col":
            return float(meta.get("pos", 0)), float(idx)

        if mode == "line":
            a, b = meta.get("a"), meta.get("b")
            if not a or not b:
                return None
            t = idx / max(len(data) - 1, 1)
            return (
                a[0] + (b[0] - a[0]) * t,
                a[1] + (b[1] - a[1]) * t,
            )

        return None

    def _profile_index_distance(self, i0, i1):
        """将曲线索引差换算为实际图像像素距离。

        行/列剖面每个样本相隔一个像素；直线剖面为了避免重复取整，
        采样索引按端点欧氏距离均匀铺开。
        """
        i0, i1 = int(i0), int(i1)
        if self._profile_meta.get("mode") == "line":
            a, b = self._profile_meta.get("a"), self._profile_meta.get("b")
            data = self._line_profile_data
            if a and b and data is not None and len(data) > 1:
                return abs(i1 - i0) * math.hypot(b[0] - a[0], b[1] - a[1]) / (len(data) - 1)
        return float(abs(i1 - i0))

    def _profile_title(self):
        meta = self._profile_meta or {}
        mode = meta.get("mode")

        if mode == "row":
            return f"横向行剖面 y={meta.get('pos', 0)}"

        if mode == "col":
            return f"纵向列剖面 x={meta.get('pos', 0)}"

        if mode == "line":
            return "直线剖面"

        return "灰度剖面"

    def _draw_line_profile(self):
        if not MATPLOTLIB_AVAILABLE:
            return

        ax = self._line_profile_ax
        ax.clear()

        # 轻量的卡片式绘图区：白底、低对比网格和统一蓝色曲线，
        # 在深色/浅色 Windows 主题下都保持清晰。
        ax.set_facecolor("#ffffff")
        ax.tick_params(axis="both", colors="#526274", labelsize=8)
        for spine in ax.spines.values():
            spine.set_color("#cbd5e1")
            spine.set_linewidth(0.8)

        data = self._line_profile_data

        if data is None or len(data) < 2:
            ax.set_title(self._profile_title(), fontsize=10)
            ax.set_xlabel("采样索引 index", fontsize=9)
            ax.set_ylabel("Gray", fontsize=9)
            ax.grid(True, alpha=0.25, color="#9aaabd", linewidth=0.6)
            self._line_profile_fig.tight_layout()
            self._line_profile_canvas.draw_idle()
            self._update_profile_info()
            return

        x = np.arange(len(data))
        ax.fill_between(x, data, np.min(data), color="#2f74c0", alpha=0.08)
        ax.plot(
            x,
            data,
            linewidth=1.35,
            color="#1f66ad",
            solid_capstyle="round",
            antialiased=True,
        )
        ax.set_xlabel("采样索引 index", fontsize=9)
        ax.set_ylabel("Gray", fontsize=9)
        ax.grid(True, alpha=0.25, color="#9aaabd", linewidth=0.6)

        title = self._profile_title()

        if self._profile_pick is not None:
            i = int(min(max(self._profile_pick, 0), len(data) - 1))
            ax.axvline(i, color="#00aa55", linestyle="--", linewidth=1)
            ax.plot([i], [data[i]], "o", color="#00aa55")
            ax.annotate(
                f"{float(data[i]):.0f}",
                (i, float(data[i])),
                fontsize=8, ha="center", va="bottom"
            )

        if len(self._profile_span) == 2:
            i0, i1 = sorted(int(v) for v in self._profile_span)
            i0 = int(min(max(i0, 0), len(data) - 1))
            i1 = int(min(max(i1, 0), len(data) - 1))

            ax.axvspan(i0, i1, color="#ff9900", alpha=0.18)
            ax.plot([i0, i1], [data[i0], data[i1]], "o", color="#ff7700")

            dpx = self._profile_index_distance(i0, i1)
            dgray = float(data[i1]) - float(data[i0])

            extra = f"  Δ={self._profile_distance_text(dpx, 3, 2)}  Δgray={dgray:+.0f}"
            ax.set_title(title + extra, fontsize=10)
        else:
            ax.set_title(title, fontsize=10)

        self._line_profile_fig.tight_layout()
        self._line_profile_canvas.draw_idle()
        self._update_profile_info()

    def _update_profile_info(self):
        if not hasattr(self, "lbl_profile_info"):
            return

        data = self._line_profile_data

        if data is None or len(data) < 2:
            self.lbl_profile_info.configure(
                text=(
                    "曲线交互：切换横向行/纵向列查看灰度；"
                    "单击定位，Shift+单击/右键选两点，拖动端点同步图片测量。"
                )
            )
            return

        if self._profile_meta.get("mode") == "line" and self._profile_meta.get("a") and self._profile_meta.get("b"):
            length = self._length_text(math.dist(self._profile_meta["a"], self._profile_meta["b"]))
        else:
            length = f"{len(data) - 1:.2f}px（采样点 {len(data)}）"
        parts = [self._profile_title(), f"长度 {length}"]

        if self._profile_pick is not None:
            i = int(min(max(self._profile_pick, 0), len(data) - 1))
            if self._profile_meta.get("mode") == "line":
                parts.append(f"选点灰度={float(data[i]):.0f}")
            else:
                xy = self._profile_index_to_xy(i)
                if xy:
                    parts.append(f"选点 idx={i} → 图({xy[0]:.0f},{xy[1]:.0f}) 灰度={float(data[i]):.0f}")

        if len(self._profile_span) == 2:
            i0, i1 = sorted(int(v) for v in self._profile_span)
            i0 = int(min(max(i0, 0), len(data) - 1))
            i1 = int(min(max(i1, 0), len(data) - 1))
            dpx = self._profile_index_distance(i0, i1)
            txt = f"量取 Δ={self._profile_distance_text(dpx, 3, 3)}"
            if self._profile_meta.get("mode") != "line":
                p0 = self._profile_index_to_xy(i0)
                p1 = self._profile_index_to_xy(i1)
                if p0 and p1:
                    txt += f"  图({p0[0]:.0f},{p0[1]:.0f})→({p1[0]:.0f},{p1[1]:.0f})"
            txt += f"  Δgray={float(data[i1]) - float(data[i0]):+.0f}"
            parts.append(txt)

        self.lbl_profile_info.configure(text="  |  ".join(parts))

    def _profile_event_index(self, event):
        """把 Matplotlib 事件转换为合法的曲线索引。"""
        data = self._line_profile_data
        if (
            data is None
            or len(data) == 0
            or event is None
            or event.inaxes != self._line_profile_ax
            or event.xdata is None
        ):
            return None
        return int(min(max(int(round(event.xdata)), 0), len(data) - 1))

    def _profile_marker_hit(self, event):
        """查找鼠标附近的曲线标记，返回 pick/span0/span1。"""
        data = self._line_profile_data



        if data is None or len(data) == 0 or event.x is None or event.y is None:
            return None

        candidates = []
        if self._profile_pick is not None:
            candidates.append(("pick", int(self._profile_pick)))
        for j, idx in enumerate(self._profile_span[:2]):
            candidates.append((f"span{j}", int(idx)))

        best = None
        best_d = 16.0 * 16.0
        for name, idx in candidates:
            idx = min(max(idx, 0), len(data) - 1)
            try:
                px, py = self._line_profile_ax.transData.transform(
                    (idx, float(data[idx]))
                )
            except Exception:
                continue
            d = (float(event.x) - px) ** 2 + (float(event.y) - py) ** 2
            if d <= best_d:
                best = name
                best_d = d
        return best

    def _sync_profile_span_to_canvas(self):
        """将曲线量测端点映射到原图覆盖层（不改写采样线 A/B）。"""
        if not self._profile_span:
            return

        # 横向/纵向剖面上的单点也可以直接定位图片；直线剖面需要两点
        # 才能建立一条新的测量线，否则会破坏正在显示的原曲线。
        if self._profile_meta.get("mode") == "line" and len(self._profile_span) < 2:
            return

        points = [self._profile_index_to_xy(i) for i in self._profile_span[:2]]
        points = [p for p in points if p is not None]
        if not points:
            return

        # span 是曲线上的独立量测端点；不要改写直线剖面的采样 A/B，
        # 否则每次 Shift/拖动都会裁短原曲线。调用方统一重绘，避免
        # 拖动过程中一次 motion 触发两次 Matplotlib draw。

    def _on_profile_click(self, event):
        if not MATPLOTLIB_AVAILABLE:
            return

        idx = self._profile_event_index(event)
        if idx is None:
            return

        # 先命中已有端点，随后 motion 事件即可拖动它。
        hit = self._profile_marker_hit(event)
        if event.button == 1 and hit is not None:
            self._profile_drag = hit
            return

        # Shift+单击 / 右键 = 量取线段端点；普通单击 = 选点并在原图定位
        if getattr(event, "key", None) == "shift" or event.button == 3:
            if len(self._profile_span) < 2:
                self._profile_span.append(idx)
            else:
                self._profile_span = [idx]
            self._sync_profile_span_to_canvas()
        else:
            self._profile_pick = idx

        self._draw_line_profile()
        self._draw_profile_overlay()

    def _on_profile_motion(self, event):
        """拖动曲线端点时实时刷新曲线和图片标记。"""
        if not MATPLOTLIB_AVAILABLE or self._profile_drag is None:
            return
        idx = self._profile_event_index(event)
        if idx is None:
            return

        kind = self._profile_drag
        if kind == "pick":
            self._profile_pick = idx
        elif kind == "span0":
            if len(self._profile_span) < 1:
                self._profile_span = [idx]
            else:
                self._profile_span[0] = idx
            self._sync_profile_span_to_canvas()
        elif kind == "span1":
            if len(self._profile_span) < 2:
                self._profile_span = (self._profile_span[:1] + [idx])
            else:
                self._profile_span[1] = idx
            self._sync_profile_span_to_canvas()

        self._draw_line_profile()
        self._draw_profile_overlay()

    def _on_profile_release(self, _event):
        if self._profile_drag is not None:
            self._profile_drag = None
            self._draw_line_profile()
            self._draw_profile_overlay()

    def _clear_profile_measure(self):
        self._profile_span = []
        self._profile_pick = None
        self._profile_drag = None
        # 曲线端点与图片 A/B 是同一份量测状态；清除曲线时同步移除
        # 当前激活的直线量测（其它量测保留），避免用户看到失效的旧距离。
        act = self._active_measure(types=("dist",))
        if act is not None:
            self._measures.remove(act)
        if self._measures:
            self._measures[-1]["active"] = True
        self._measure_drag = None
        self._measure_creating = None
        self._measure_moved = False
        self._measure_preview_point = None
        self._m2_preview = None
        if hasattr(self, "var_profile_mode") and self.var_profile_mode.get() == "直线剖面":
            self._update_profile_series()
        self._draw_line_profile()
        self._draw_profile_overlay()
        self._redraw_marks()

    def _profile_marker(self, x, y, color, text):
        cx, cy = self._orig_to_cv(x, y)

        self.cv_orig.create_oval(
            cx - 4, cy - 4, cx + 4, cy + 4,
            outline=color, width=2, tags="prof"
        )
        self.cv_orig.create_line(cx - 9, cy, cx + 9, cy, fill=color, tags="prof")
        self.cv_orig.create_line(cx, cy - 9, cx, cy + 9, fill=color, tags="prof")
        self.cv_orig.create_text(
            cx + 11, cy - 11,
            text=text, fill=color,
            font=("Microsoft YaHei UI", 8, "bold"),
            tags="prof"
        )

    def _draw_profile_overlay(self):
        """在原图上画出：剖面位置线、选点、量取线段（tag=prof）。"""
        if not hasattr(self, "cv_orig"):
            return

        self.cv_orig.delete("prof")

        if self._orig_bgr is None:
            return

        meta = self._profile_meta or {}
        mode = meta.get("mode")

        if mode == "row":
            y = meta.get("pos", 0)
            a = self._orig_to_cv(0, y)
            b = self._orig_to_cv(max(self._ow - 1, 0), y)
            self.cv_orig.create_line(
                a[0], a[1], b[0], b[1],
                fill="#00aa88", width=1, dash=(6, 3), tags="prof"
            )
        elif mode == "col":
            x = meta.get("pos", 0)
            a = self._orig_to_cv(x, 0)
            b = self._orig_to_cv(x, max(self._oh - 1, 0))
            self.cv_orig.create_line(
                a[0], a[1], b[0], b[1],
                fill="#00aa88", width=1, dash=(6, 3), tags="prof"
            )

        if self._profile_pick is not None:
            xy = self._profile_index_to_xy(self._profile_pick)
            if xy:
                self._profile_marker(xy[0], xy[1], "#00aa55", "P")

        for i, idx in enumerate(self._profile_span[:2]):
            xy = self._profile_index_to_xy(idx)
            if xy:
                self._profile_marker(
                    xy[0], xy[1], "#ff7700",
                    "M1" if i == 0 else "M2"
                )

        if len(self._profile_span) == 2:
            p0 = self._profile_index_to_xy(self._profile_span[0])
            p1 = self._profile_index_to_xy(self._profile_span[1])

            if p0 and p1:
                a = self._orig_to_cv(p0[0], p0[1])
                b = self._orig_to_cv(p1[0], p1[1])

                self.cv_orig.create_line(
                    a[0], a[1], b[0], b[1],
                    fill="#ff7700", width=2, tags="prof"
                )

                dpx = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
                x, y = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2 - 10
                if mode == "line":
                    self._measure_caption(x, y, self._length_text(dpx), tags=("prof", "measure_value"))
                else:
                    self.cv_orig.create_text(x, y, text=self._profile_distance_text(dpx, 1, 2),
                                             fill="#cc5500", font=("Microsoft YaHei UI", 9, "bold"), tags="prof")

    def _angle_result(self, m=None):
        if m is None:
            m = self._active_measure(types=("angle",))
        if m is None or len(m["points"]) < 3:
            return None

        (ax, ay), (vx, vy), (cx, cy) = m["points"][:3]

        ux, uy = ax - vx, ay - vy
        wx, wy = cx - vx, cy - vy

        lu = math.hypot(ux, uy)
        lw = math.hypot(wx, wy)

        if lu <= 0 or lw <= 0:
            return None

        c = (ux * wx + uy * wy) / (lu * lw)
        c = max(-1.0, min(1.0, c))

        return math.degrees(math.acos(c)), lu, lw



    def _px_to_nm(self, px):
        try:
            if not self._last_image_path:
                return None
            scale = self._display_scale
            return px * scale["nm"] / scale["pixels"]
        except Exception:
            return None

    # -----------------------------------------------------------------
    # Stats
    # -----------------------------------------------------------------

    @staticmethod
    def _fmt_stat(desc, value):
        if value is None:
            return "-"

        try:
            v = float(value)
            if not math.isfinite(v):
                return "-"
        except Exception:
            return "-"

        if "角" in desc:
            return f"{v:.2f}"

        if "比值" in desc:
            return f"{v:.4f}"

        return f"{v:.3f}"

    def _populate_stats_tree(self, kind, data):
        blk = self._stat_blocks[kind]
        tree = blk["tree"]
        var = blk["var"]

        tree.delete(*tree.get_children())

        if not data or not data.get("cols"):
            tree.configure(columns=("avg",))
            tree.heading("avg",text="全部柱平均")
            var.set("当前没有参与统计的柱子")
            return

        cols = data["cols"]
        descs = data["desc"]
        rows = data["rows"]
        means = data["means"]

        # 列顺序：全部柱平均 放最前，再 PR1..PRn
        col_ids = ["avg"] + [f"p{i}" for i in range(len(cols))]
        tree.configure(columns=col_ids)

        tree.heading("avg", text="全部柱平均")
        tree.column("avg", width=90, minwidth=80, anchor="e", stretch=False)

        for cid, label in zip(col_ids[1:], cols):
            tree.heading(cid, text=label)
            tree.column(cid, width=68, minwidth=60, anchor="e", stretch=False)

        tree.heading("#0", text="计算项")

        for i, desc in enumerate(descs):
            vals = [self._fmt_stat(desc, means[i])]
            vals += [self._fmt_stat(desc, v) for v in rows[i]]

            tree.insert(
                "",
                "end",
                text=desc,
                values=vals
            )

        var.set(
            classification_text(data["morphology"]["classification"]) + f" · {len(cols)} 个结构"
            + (f" · 已排除两端 {data.get('detection', {}).get('excluded_count', 0)} 根" if data.get("detection", {}).get("exclude_outermost") else "")
            + (f" · 手动删除 {len(data['detection']['manual_excluded_labels'])} 根" if data.get("detection",{}).get("manual_excluded_labels") else "")
            + ("\n" + data.get("detection_warning", "") if data.get("detection_warning") else "")
        )

        morph = data["morphology"]
        tree.tag_configure("profile", foreground="#2463aa")
        per_column = [c["classification"] for c in morph["per_column"]]
        tree.insert("", "end", text="形貌（最多两项）",
                    values=[classification_text(morph["classification"]),
                            *[classification_text(c) for c in per_column]], tags=("profile",))
        for metric, title in core.MORPH_SHAPES:
            key = metric[:-3]
            scores = [item["scores"][key]["score"] for item in [morph["classification"], *per_column]]
            tree.insert("", "end", text=f"{title} 得分（倍）",
                        values=["—" if v is None else f"{v:.2f}" for v in scores])

    # -----------------------------------------------------------------
    # 保存
    # -----------------------------------------------------------------

    def _save_preview_img(self, kind):
        bgr = self._tool_bgr if kind == "tool" else self._user_bgr

        if bgr is None or not self._last_img_name:
            messagebox.showwarning("提示", "没有可保存的预览")
            return

        stem = os.path.splitext(self._last_img_name)[0]
        tag = "tool" if kind == "tool" else "user"

        p = filedialog.asksaveasfilename(
            title="保存预览",
            initialfile=f"{stem}_{tag}_preview.png",
            defaultextension=".png",
            filetypes=[("PNG 图像", "*.png")]
        )

        if p:
            imwrite_unicode(p, bgr)
            self.var_status.set(f"已保存：{p}")

    def _save_stats_txt(self, kind):
        src = self._last_stat_src.get(kind)

        if not src or not os.path.isfile(src):
            messagebox.showwarning("提示", "没有可保存的统计表")
            return

        p = filedialog.asksaveasfilename(
            title="保存统计表",
            initialfile=os.path.basename(src),
            defaultextension=".txt",
            filetypes=[("文本文件", "*.txt")]
        )

        if p:
            shutil.copyfile(src, p)
            self.var_status.set(f"已保存：{p}")

    # -----------------------------------------------------------------
    # Help
    # -----------------------------------------------------------------

    def _show_pipeline(self):
        self._show_doc("识别流程", PIPELINE_HELP)

    def _show_params_help(self):
        lines = ["■ 左侧“识别参数”（改动后会自动防抖重识别）\n"]
        for attr, name, *_ in MAIN_PARAMS:
            lines.append(
                f"■ {name} [{attr}]\n"
                f"  默认：{getattr(core, attr)}\n"
                f"  {PARAM_DESC.get(attr, '')}\n"
            )

        lines.append("■ 柱体明暗\n亮柱（推荐）排除相反极性候选；暗柱需手动指定。\n"
                     "自动模式会比较两种极性，并明确提示人工复核。\n"
                     "候选分数用于排序，不是百分比准确率。\n"
                     "保存识别过程时会输出每一行和每一列的分页曲线及 points.csv。\n")

        lines.append("每图比例尺：在已分析文件列表双击图片设置，标定按图保存；修改后只重算该图的 nm 统计。\n")
        lines.append("方波或 PR 样本比较统一使用 Baseline 对比入口，首页只显示实际测量。\n")
        self._show_doc("参数说明", "\n".join(lines))

    def _show_about(self):
        self._show_doc("关于", ABOUT_HELP)

    def _show_doc(self, title, text):
        if self._help_window is not None and self._help_window.winfo_exists():
            self._help_window.select_topic(title, text)
        else:
            self._help_window = HelpWindow(self, title, text)

    # -----------------------------------------------------------------
    # Queue
    # -----------------------------------------------------------------

    def _resume_pending_work(self):
        if self.running:
            return
        if self._scale_dirty or self._pending_scale_edits or self._pending_scale_paths:
            self._scale_dirty = False
            try:
                self._flush_scale_edits()
            except Exception as exc:
                self.var_status.set("标定未保存：" + str(exc))
            if self.running:
                return
        if self._live_dirty:
            self._live_dirty = False
            self.after(80, self._run_live)

    def _drain_queue(self):
        try:
            while True:
                item = self.q.get_nowait()

                if not isinstance(item, tuple):
                    continue

                kind = item[0]

                if kind == "prog":
                    _, i, total, name = item
                    self.var_status.set(
                        f"正在识别：{name}  第 {i}/{total} 张"
                    )
                    self.pbar.configure(maximum=total, value=i)
                    self.lbl_pct.configure(
                        text=f"{int(i * 100 / max(total, 1))}%"
                    )

                elif kind == "img":
                    _, tag, orig, paint, name, payload = item
                    self._set_preview(
                        tag, orig, paint, name, payload
                    )

                elif kind == "rescaled":
                    payload = item[1]
                    self._cache_payload(payload)
                    if self._last_image_path and image_key(payload["path"]) == image_key(self._last_image_path):
                        self._set_preview(payload["tag"], payload["img"], payload["paint"],
                                          os.path.basename(payload["path"]), payload)

                elif kind == "done":
                    _, ok, total, fails = item
                    self._set_running(False)

                    self.pbar.configure(maximum=total, value=ok)
                    self.lbl_pct.configure(
                        text=f"{int(ok * 100 / max(total, 1))}%"
                    )

                    if fails:
                        self.var_status.set(
                            f"完成：成功 {ok}/{total}；"
                            + " | ".join(fails[:3])
                        )
                    else:
                        self.var_status.set(
                            f"处理完成：{ok}/{total} 张成功"
                        )

                    self._resume_pending_work()

                elif kind == "scale_done":
                    _, err = item
                    self._set_running(False)

                    if err:
                        self.var_status.set(
                            "比例尺重算失败：" + err.strip().splitlines()[-1]
                        )
                    else:
                        self.var_status.set(
                            "比例尺输出与统计已更新；未重新执行图像识别"
                        )

                    self._resume_pending_work()

        except queue.Empty:
            pass

        self._queue_job = self.after(80, self._drain_queue)

    # -----------------------------------------------------------------
    # 外部入口与窗口生命周期（Baseline 窗口 / 过程图 / 输出目录 / 关闭）
    # -----------------------------------------------------------------

    def _open_baseline(self):
        if self._baseline_window is not None and self._baseline_window.winfo_exists():
            self._baseline_window.lift()
            return
        self._baseline_window = BaselineWindow(self)

    def _open_process(self):
        source = self._selected_image_path()
        folders = [p for p in (image_result_dir(source).glob("*") if source else ())
                   if p.name in ("整图", "ROI") and (p / "manifest.json").is_file()]
        if not folders:
            messagebox.showinfo("识别步骤", "先识别当前图片或最新 ROI。")
            return
        path = max(folders, key=lambda p: (p / "manifest.json").stat().st_mtime_ns)
        os.startfile(path)

    def _open_output(self):
        source = self._selected_image_path()
        d = image_result_dir(source) if source else Path(self._folder()) / "识别结果"

        if not os.path.isdir(d):
            messagebox.showwarning("提示", "输出目录不存在")
            return

        try:
            os.startfile(d)
            return
        except Exception:
            pass

        try:
            import subprocess
            if sys.platform == "darwin":
                subprocess.Popen(["open", d])
            else:
                subprocess.Popen(["xdg-open", d])
        except Exception as e:
            messagebox.showwarning(
                "提示",
                f"无法自动打开：{e}\n{d}"
            )

    def destroy(self):
        # 注销本窗口所有 after 回调，避免关闭后继续访问已销毁的 Tcl 控件。
        for job in self.tk.call("after", "info"):
            self.tk.call("after", "cancel", job)
        super().destroy()

    def _on_close(self):
        if not self.running:
            try:
                self._flush_scale_edits(refresh=False)
            except Exception as exc:
                messagebox.showerror("标定未保存", str(exc), parent=self)
                return
        if self.running:
            if not messagebox.askyesno(
                "确认",
                "正在处理，仍要退出吗？"
            ):
                return

        self.destroy()



def run_selftest():
    # 优先验证随工具提供的示例图；仍兼容旧环境中的 pr2.tif。
    if getattr(sys, "frozen", False):
        out_dir = os.path.dirname(os.path.abspath(sys.executable))
    else:
        out_dir = os.path.dirname(os.path.abspath(__file__))

    probe = os.environ.get("PR_PROBE_IMG")
    if not probe:
        probe = next(iter(collect_images(out_dir)), None)
        if probe is None and os.path.basename(out_dir).lower() == "dist":
            probe = next(iter(collect_images(os.path.dirname(out_dir))), None)
        probe = probe or "pr3.tif"
    if not os.path.isabs(probe) and not os.path.isfile(probe):
        local_probe = os.path.join(out_dir, probe)
        if os.path.isfile(local_probe):
            probe = local_probe

    lines = [
        f"numpy={np.__version__}",
        f"opencv={cv2.__version__}",
        f"cwd={os.getcwd()}",
        f"probe={probe}",
    ]

    success = True
    try:
        if not os.path.isfile(probe):
            raise FileNotFoundError("自检需要原图，请设置 PR_PROBE_IMG")
        else:
            payload = process_image(probe)
            lines.append(
                f"process_image ok: n_col={len(payload['columns'])}, "
                f"detected={payload.get('detected_count')}, excluded={payload.get('excluded_count')}, "
                f"detection={payload.get('detection_mode', 'unknown')}, "
                f"variant={payload.get('detection_variant', 'unknown')}, "
                f"confidence={float(payload.get('detection_confidence', -1.0)):.3f}, "
                f"attempts={int(payload.get('detection_attempts', 0))}, "
                f"threshold={payload['threshold_mode']}, "
                f"cd_range={payload.get('cd_range_px')}"
            )
            process_dir = payload["process_dir"]
            if os.path.basename(process_dir) != "整图":
                raise AssertionError("缺少整图步骤目录")
            with open(payload["process_manifest"], encoding="utf-8") as f:
                manifest = json.load(f)
            if manifest.get("status") != "complete":
                raise AssertionError("过程图导出未完成")
            for name, filename in manifest["files"].items():
                path = os.path.join(process_dir, filename)
                if not os.path.isfile(path):
                    raise AssertionError(f"缺少过程文件：{filename}")
                if name.endswith(".png") and imread_unicode(path) is None:
                    raise AssertionError(f"过程图无法读取：{filename}")
            required_steps = range(1, 11 if payload["columns"] else 9)
            for step in required_steps:
                if not any(name.startswith(f"step{step}_") for name in manifest["files"]):
                    raise AssertionError(f"缺少 step{step} 过程图")
            lines.append(f"process_images ok: folder={process_dir}, files={len(manifest['files'])}")
            lines.append(f"manifest={payload['process_manifest']}")
            morph = payload["stats"]["morphology"]
            thresholds = morph.get("thresholds") or {}
            # 形状阈值 + CD 众数；wave 阈值已随周期起伏功能移除，不再输出。
            thr_txt = f"shape {thresholds.get('shape'):.2f}" if thresholds.get("shape") is not None else "shape 无"
            cd_mode = thresholds.get("cd_mode")
            if cd_mode is not None:
                thr_txt += f"/cd_mode {cd_mode:.2f}"
            lines.append(
                "classification ok: "
                f"avg={morph['classification']['label_cn']}, "
                f"counts={morph.get('classification_counts')}, "
                f"thresholds={thr_txt}, "
                f"sigma_noise={morph.get('noise_sigma_nm')}, "
                f"cd_mode={morph.get('cd_mode_nm')}"
            )
            if not MATPLOTLIB_AVAILABLE:
                raise AssertionError("缺少实时灰度曲线 / baseline 绘图依赖 Matplotlib")
            if payload["stats"]["morphology"]["included_count"]:
                sample = sample_morphology(comparison_sample(payload))
                baseline = square_baseline(sample["metrics"]["cd_mean_nm"], sample["metrics"]["height_nm"])
                report = compare_morphologies(baseline, [sample])
                paths = export_baseline_report(report, os.path.join(out_dir, "selftest_baseline"))
                if not os.path.isfile(paths["plot"]):
                    raise AssertionError("未生成 baseline 对比图")
                profiles = report.get("profiles") or {}
                if not profiles.get("baseline") or not profiles.get("samples"):
                    raise AssertionError("compare_morphologies 未返回 profiles（形貌量化对比）")
                if not os.path.isfile(paths.get("classes", "")):
                    raise AssertionError("未生成 profile_classes.csv")
                s_cls = profiles["samples"][0]["classification"]["label_cn"]
                lines.append(
                    f"profiles ok: baseline={profiles['baseline']['classification']['label_cn']}, "
                    f"sample={s_cls}, shape_keys={len(profiles['samples'][0]['shape_metrics'])}"
                )
                lines.append(f"baseline ok: metrics={len(report['rows'])}, complete_pillars={sample['included_count']}")
            probe_roi = os.environ.get("PR_PROBE_ROI")
            if probe_roi:
                roi = tuple(int(v) for v in probe_roi.split(","))
                if len(roi) != 4:
                    raise ValueError("PR_PROBE_ROI 应为 x0,y0,x1,y1")
                roi_payload = process_image_roi(probe, roi)
                expected = os.environ.get("PR_EXPECT_ROI_COLUMNS")
                if expected and len(roi_payload["columns"]) != int(expected):
                    raise AssertionError("ROI 柱数量不符合预期")
                lines.append(f"roi ok: roi={roi}, columns={len(roi_payload['columns'])}, process={roi_payload['process_dir']}")
    except Exception as e:
        success = False
        lines.append(f"FAILED: {e}")
        lines.append(traceback.format_exc())

    out = os.path.join(out_dir, "selftest_ok.txt")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return success


def gui_main():
    if "--selftest" in sys.argv[1:]:
        raise SystemExit(0 if run_selftest() else 1)

    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except (AttributeError, OSError):
            pass
    app = App()
    try:
        # 打包环境/源码目录下均尝试加载 app_icon.ico；失败不影响启动。
        icon = os.path.join(
            os.path.dirname(os.path.abspath(sys.executable if getattr(sys, "frozen", False) else __file__)),
            "app_icon.ico",
        )
        if os.path.isfile(icon):
            app.iconbitmap(icon)
    except Exception:
        pass
    app.mainloop()
