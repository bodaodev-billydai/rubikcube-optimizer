#===vision_to_render.py===
import sys
import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Button
from mpl_toolkits.mplot3d import proj3d

from cube_render import CubeRenderer3D, animate_optimization_comparison
from vision_extractor import (
    RENDER_CORNER_STICKER_IDX,
    RENDER_EDGE_STICKER_IDX,
    adaptive_capacity_clustering,
    detect_initial_control_points,
    lab_to_hex,
    rot_grid,
    sample_faces_from_control_points,
    sticker_code,
    stickers_54_to_vec,
)

def draw_stickers_54_on_ax(ax, labels_54: np.ndarray, palette: tuple[str, ...]):
    """按 54 格独立数组绘制纯净无遮挡的 3D 魔方。"""
    orig_colors = CubeRenderer3D.COLORS
    CubeRenderer3D.COLORS = palette
    try:
        for slot_idx, s_idxs in enumerate(RENDER_CORNER_STICKER_IDX):
            geoms = CubeRenderer3D.CORNER_POSITIONS[slot_idx][0]
            faces = tuple(int(labels_54[i]) for i in s_idxs)
            CubeRenderer3D._draw_stickers(ax, geoms, faces, [])

        for slot_idx, s_idxs in enumerate(RENDER_EDGE_STICKER_IDX):
            geoms = CubeRenderer3D.EDGE_POSITIONS[slot_idx][0]
            faces = tuple(int(labels_54[i]) for i in s_idxs)
            CubeRenderer3D._draw_stickers(ax, geoms, faces, [])

        center_idxs = (4, 13, 22, 31, 40, 49)
        for c_pos, s_idx in enumerate(center_idxs):
            geoms = CubeRenderer3D.CENTER_POSITIONS[c_pos][0]
            CubeRenderer3D._draw_stickers(ax, geoms, (int(labels_54[s_idx]),), [])
    finally:
        CubeRenderer3D.COLORS = orig_colors

def draw_3d_orientation_labels(ax, top_label: str, front_label: str, right_label: str):
    proj_matrix = ax.get_proj()
    for (x, y, z), text, col, bg in [
        ((1.5, 1.5, 3.35), f"▲ 顶: {top_label}", "#1E6BD9", "#F0F6FF"),
        ((1.5, -0.45, 1.3), f"↙ 前: {front_label}", "#D9381E", "#FFF2F0"),
        ((3.45, 1.5, 1.3), f"↘ 右: {right_label}", "#189E4A", "#F0FFF4"),
    ]:
        x2, y2, _ = proj3d.proj_transform(x, y, z, proj_matrix)
        ax.annotate(
            text, xy=(x2, y2), xycoords="data",
            fontsize=8, fontweight="bold", color=col,
            ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.15", fc=bg, ec=col, lw=1),
        )

def make_flipped_labels_54(labels_54: np.ndarray) -> np.ndarray:
    flipped = np.zeros(54, dtype=int)
    mapping = [
        (0, 45, 3), (36, 9, 2), (27, 18, 2),
        (45, 0, 1), (18, 27, 2), (9, 36, 2),
    ]
    for dst_off, src_off, rot_k in mapping:
        flipped[dst_off : dst_off + 9] = rot_grid(labels_54[src_off : src_off + 9].reshape(9, 1), -rot_k).ravel()
    return flipped

class InteractiveCubeVerifier:
    def __init__(self, img_a: np.ndarray, img_b: np.ndarray):
        self.img_a = img_a
        self.img_b = img_b
        self.init_ctrl_a = detect_initial_control_points(img_a)
        self.init_ctrl_b = detect_initial_control_points(img_b)
        self.ctrl_a = self.init_ctrl_a.copy()
        self.ctrl_b = self.init_ctrl_b.copy()

        self.manual_overrides: dict[int, int] = {}
        self.dragging_info: tuple[str, int] | None = None
        self.active_sticker: int | None = None
        self.current_vec: tuple[int, ...] | None = None
        self.palette_hex: tuple[str, ...] = CubeRenderer3D.COLORS

        self.fig = plt.figure(figsize=(10.5, 5.6))
        self.fig.subplots_adjust(left=0.02, right=0.98, top=0.80, bottom=0.11, wspace=0.08, hspace=0.16)

        self.ax_img_a = self.fig.add_subplot(231)
        self.ax_img_b = self.fig.add_subplot(234)
        self.ax_3d_a = self.fig.add_subplot(132, projection="3d")
        self.ax_3d_b = self.fig.add_subplot(133, projection="3d")
        self.ax_legend = self.fig.add_axes([0.36, 0.82, 0.60, 0.055])

        self.ax_3d_a.disable_mouse_rotation()
        self.ax_3d_b.disable_mouse_rotation()

        # 初始化左侧两张原图及持久化矢量图层（永不 clear，确保坐标系与拖拽事件100%稳定）
        self.overlay_artists = {}
        for tag, ax, img, title in [
            ("A", self.ax_img_a, self.img_a, "视角 A (拖黄点调框 | 点中心改色)"),
            ("B", self.ax_img_b, self.img_b, "视角 B (拖黄点调框 | 点中心改色)"),
        ]:
            h, w = img.shape[:2]
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            ax.set_xlim(0, w)
            ax.set_ylim(h, 0)
            ax.set_title(title, fontsize=8.5)
            ax.axis("off")

            (hex_line,) = ax.plot([], [], color="#00FF66", lw=1.6, zorder=5)
            grid_lines = [ax.plot([], [], color="#00FFFF", lw=0.9, alpha=0.75, zorder=5)[0] for _ in range(12)]
            ctrl_scatter = ax.scatter([], [], s=60, c="#FFD60A", edgecolors="#000000", linewidths=1.2, zorder=10)
            sticker_scatter = ax.scatter([], [], s=24, c="white", edgecolors="#222222", linewidths=0.8, zorder=8)
            self.overlay_artists[tag] = {
                "hex_line": hex_line,
                "grid_lines": grid_lines,
                "ctrl_scatter": ctrl_scatter,
                "sticker_scatter": sticker_scatter,
            }

        ax_btn_reset_col = self.fig.add_axes([0.12, 0.02, 0.18, 0.055])
        ax_btn_reset_box = self.fig.add_axes([0.33, 0.02, 0.18, 0.055])
        ax_btn_solve     = self.fig.add_axes([0.58, 0.02, 0.28, 0.055])

        self.btn_reset_col = Button(ax_btn_reset_col, "重置手动改色", color="#F5F5F5", hovercolor="#E0E0E0")
        self.btn_reset_box = Button(ax_btn_reset_box, "重置拖拽边框", color="#F5F5F5", hovercolor="#E0E0E0")
        self.btn_solve     = Button(ax_btn_solve, "求解并播放3D复原动画", color="#D8F3DC", hovercolor="#B7E4C7")

        self.btn_reset_col.on_clicked(self.on_reset_colors)
        self.btn_reset_box.on_clicked(self.on_reset_boxes)
        self.btn_solve.on_clicked(self.on_solve_and_animate)

        self.fig.canvas.mpl_connect("button_press_event", self.on_press)
        self.fig.canvas.mpl_connect("motion_notify_event", self.on_motion)
        self.fig.canvas.mpl_connect("button_release_event", self.on_release)

        self.recompute_and_redraw()
    def update_2d_overlay_geometry(self, tag: str):
        """轻量级纯 2D 矢量更新（耗时 < 1ms），保证鼠标拖拽黄点时绝对丝滑、位置零偏差。"""
        img = self.img_a if tag == "A" else self.img_b
        ctrl = self.ctrl_a if tag == "A" else self.ctrl_b
        _, px_dict, lines_dict = sample_faces_from_control_points(img, ctrl)

        art = self.overlay_artists[tag]
        poly = np.vstack([ctrl[:6], ctrl[0:1]])
        art["hex_line"].set_data(poly[:, 0], poly[:, 1])

        all_segs = [seg for segs in lines_dict.values() for seg in segs]
        for line_obj, (p0, p1) in zip(art["grid_lines"], all_segs):
            line_obj.set_data([p0[0], p1[0]], [p0[1], p1[1]])

        art["ctrl_scatter"].set_offsets(ctrl)

        pts_27 = [pt for face in ("TOP", "LEFT", "RIGHT") for pt in px_dict[face]]
        art["sticker_scatter"].set_offsets(np.array(pts_27, dtype=np.float32))
        self.fig.canvas.draw_idle()

    def on_reset_colors(self, _event):
        self.manual_overrides.clear()
        self.recompute_and_redraw()

    def on_reset_boxes(self, _event):
        self.ctrl_a = self.init_ctrl_a.copy()
        self.ctrl_b = self.init_ctrl_b.copy()
        self.manual_overrides.clear()
        self.recompute_and_redraw()

    def on_solve_and_animate(self, _event):
        if self.current_vec is None:
            print("[提示] 当前魔方状态尚未通过合法性校验，请先调整边框或点击修正错误色块！")
            return
        import subprocess
        import sys
        import time
        from cube_core import SOLVED_VEC, apply_turns_vec, format_turns
        from kociemba_g1_solver import KociembaG1Solver
        from macro_constructive_solver import MachineCornerFirstSolver

        print(f"\n正在求解实拍魔方状态 vec = {self.current_vec} ...")
        t0 = time.perf_counter()

        # 1. 必出公式构造解作为对比基准与100%安全兜底
        macro_solver = MachineCornerFirstSolver(enable_suffix=False)
        raw_sol = macro_solver.solve_raw(self.current_vec, use_suffix=False)

        # 2. 尝试 G1 二阶段近上帝最优解，失败则自动退化为重写优化后的公式解
        opt_sol = None
        try:
            g1_solver = KociembaG1Solver()
            g1_res = g1_solver.solve(self.current_vec)
            if g1_res is not None and apply_turns_vec(self.current_vec, g1_res) == SOLVED_VEC:
                opt_sol = macro_solver.rewriter.optimize(g1_res)
        except Exception as e:
            print(f"[提示] G1求解异常，自动退化为公式构造解: {e}")

        if opt_sol is None:
            opt_sol = macro_solver.rewriter.optimize(raw_sol)
            mode_tag = "公式构造降级解"
        else:
            mode_tag = "G1近上帝最优解"

        assert apply_turns_vec(self.current_vec, opt_sol) == SOLVED_VEC, "求解路径校验失败！"
        dt_ms = (time.perf_counter() - t0) * 1000
        raw_str = format_turns(raw_sol)
        opt_str = format_turns(opt_sol)
        print(f"求解完成 ({mode_tag}: {len(opt_sol)} 步 vs 公式解 {len(raw_sol)} 步, 耗时 {dt_ms:.1f} ms): {opt_str}")

        plt.close(self.fig)
        code = (
            "from cube_core import parse_path_str;"
            "from cube_render import animate_optimization_comparison;"
            f"animate_optimization_comparison('实拍魔方复原对比 (公式 {len(raw_sol)}步 vs {mode_tag} {len(opt_sol)}步)', "
            f"parse_path_str('{raw_str}'), parse_path_str('{opt_str}'), interval_ms=320)"
        )
        subprocess.Popen([sys.executable, "-c", code])

    def on_press(self, event):
        if event.button != 1 and event.button != 3:
            return
        if event.inaxes == self.ax_legend and event.xdata is not None:
            target_f = int(np.clip(np.floor(event.xdata), 0, 5))
            if self.active_sticker is not None:
                self.manual_overrides[self.active_sticker] = target_f
                self.recompute_and_redraw()
            return

        if event.inaxes not in (self.ax_img_a, self.ax_img_b) or event.xdata is None:
            return

        ax = event.inaxes
        view_tag = "A" if ax == self.ax_img_a else "B"
        ctrl = self.ctrl_a if view_tag == "A" else self.ctrl_b

        click_disp = np.array([event.x, event.y], dtype=np.float32)
        ctrl_disp = ax.transData.transform(ctrl)
        dists_ctrl_px = np.hypot(ctrl_disp[:, 0] - click_disp[0], ctrl_disp[:, 1] - click_disp[1])

        min_c_idx = int(np.argmin(dists_ctrl_px))
        if dists_ctrl_px[min_c_idx] <= 16.0:
            self.dragging_info = (view_tag, min_c_idx)
            return

        coords = self.coords_a if view_tag == "A" else self.coords_b
        s_keys = list(coords.keys())
        pts_data = np.array([coords[k] for k in s_keys], dtype=np.float32)
        pts_disp = ax.transData.transform(pts_data)
        dists_s_px = np.hypot(pts_disp[:, 0] - click_disp[0], pts_disp[:, 1] - click_disp[1])

        min_s_pos = int(np.argmin(dists_s_px))
        if dists_s_px[min_s_pos] <= 22.0:
            best_s = s_keys[min_s_pos]
            self.active_sticker = best_s
            step = -1 if event.button == 3 else 1
            cur_f = int(self.labels_54[best_s])
            self.manual_overrides[best_s] = (cur_f + step) % 6
            self.recompute_and_redraw()

    def on_motion(self, event):
        if self.dragging_info is None:
            return
        view_tag, pt_idx = self.dragging_info
        target_ax = self.ax_img_a if view_tag == "A" else self.ax_img_b
        img = self.img_a if view_tag == "A" else self.img_b
        h, w = img.shape[:2]

        # 即便鼠标拖动时轻微滑出子图边缘，依然通过逆变换精确换算数据坐标，防止脱手跑偏
        xdata, ydata = target_ax.transData.inverted().transform((event.x, event.y))
        xdata = float(np.clip(xdata, 0, w - 1))
        ydata = float(np.clip(ydata, 0, h - 1))

        if view_tag == "A":
            self.ctrl_a[pt_idx] = [xdata, ydata]
        else:
            self.ctrl_b[pt_idx] = [xdata, ydata]
        self.update_2d_overlay_geometry(view_tag)

    def on_release(self, _event):
        if self.dragging_info is not None:
            self.dragging_info = None
            # 松开鼠标后再执行一次完整的色彩重采样与 3D 模型刷新
            self.recompute_and_redraw()

    def recompute_and_redraw(self):
        faces_a, px_a, _ = sample_faces_from_control_points(self.img_a, self.ctrl_a)
        faces_b, px_b, _ = sample_faces_from_control_points(self.img_b, self.ctrl_b)

        stk = np.zeros((54, 3), dtype=np.float32)
        stk[0:9]   = faces_a["TOP"]
        stk[36:45] = faces_a["LEFT"]
        stk[27:36] = faces_a["RIGHT"]
        stk[45:54] = rot_grid(faces_b["TOP"], 3)
        stk[9:18]  = rot_grid(faces_b["LEFT"], 2)
        stk[18:27] = rot_grid(faces_b["RIGHT"], 2)

        self.coords_a = {
            offset + i: pt
            for name, offset in (("TOP", 0), ("LEFT", 36), ("RIGHT", 27))
            for i, pt in enumerate(px_a[name])
        }
        self.coords_b = {
            int(s_idx): pt
            for name, (offset, rot_k) in (("TOP", (45, 3)), ("LEFT", (9, 2)), ("RIGHT", (18, 2)))
            for s_idx, pt in zip(np.rot90(np.arange(9).reshape(3, 3) + offset, k=-rot_k).ravel(), px_b[name])
        }

        centroids, _, auto_labels, suspects = adaptive_capacity_clustering(stk)
        self.labels_54 = auto_labels.copy()
        for s_idx, forced_f in self.manual_overrides.items():
            self.labels_54[s_idx] = forced_f

        margins = [s["margin"] for s in suspects]
        thresh = max(float(np.median(margins)), 12.0)
        suspect_set = {s["sticker_idx"] for s in suspects if s["margin"] <= thresh}
        palette_hex = tuple(lab_to_hex(c) for c in centroids)
        self.palette_hex = palette_hex

        vec, status_msg = stickers_54_to_vec(self.labels_54)
        self.current_vec = vec
        is_valid = vec is not None

        for tag, px_dict in (("A", px_a), ("B", px_b)):
            self.update_2d_overlay_geometry(tag)
            art = self.overlay_artists[tag]
            ordered_s_idxs = (
                [0 + i for i in range(9)] + [36 + i for i in range(9)] + [27 + i for i in range(9)]
                if tag == "A"
                else [
                    int(s_idx)
                    for name, (offset, rot_k) in (("TOP", (45, 3)), ("LEFT", (9, 2)), ("RIGHT", (18, 2)))
                    for s_idx in np.rot90(np.arange(9).reshape(3, 3) + offset, k=-rot_k).ravel()
                ]
            )
            face_colors, edge_colors, sizes = [], [], []
            for s_idx in ordered_s_idxs:
                if s_idx in self.manual_overrides:
                    face_colors.append(palette_hex[int(self.labels_54[s_idx])])
                    edge_colors.append("cyan")
                    sizes.append(65)
                elif s_idx in suspect_set:
                    face_colors.append("none")
                    edge_colors.append("#FF3333")
                    sizes.append(45)
                else:
                    face_colors.append("white")
                    edge_colors.append("#222222")
                    sizes.append(16)
            sc = art["sticker_scatter"]
            sc.set_facecolors(face_colors)
            sc.set_edgecolors(edge_colors)
            sc.set_sizes(sizes)

        self.ax_3d_a.clear()
        CubeRenderer3D.setup_ax(self.ax_3d_a, title="3D 视角 A (前上右俯视)")
        self.ax_3d_a.view_init(elev=26, azim=-48)
        draw_stickers_54_on_ax(self.ax_3d_a, self.labels_54, palette_hex)
        draw_3d_orientation_labels(self.ax_3d_a, top_label="U (顶)", front_label="F (前)", right_label="R (右)")

        flipped_labels = make_flipped_labels_54(self.labels_54)
        self.ax_3d_b.clear()
        CubeRenderer3D.setup_ax(self.ax_3d_b, title="3D 视角 B (翻转后俯视)")
        self.ax_3d_b.view_init(elev=26, azim=-48)
        draw_stickers_54_on_ax(self.ax_3d_b, flipped_labels, palette_hex)
        draw_3d_orientation_labels(self.ax_3d_b, top_label="D (原底)", front_label="L (原左)", right_label="B (原后)")

        self.ax_legend.clear()
        self.ax_legend.set_xlim(0, 6)
        self.ax_legend.set_ylim(0, 1)
        self.ax_legend.axis("off")
        legend_labels = ["0: U(顶)", "1: L(左)", "2: B(后)", "3: R(右)", "4: F(前)", "5: D(底)"]
        active_color = int(self.labels_54[self.active_sticker]) if self.active_sticker is not None else -1
        for idx in range(6):
            is_cur = (idx == active_color)
            self.ax_legend.add_patch(plt.Rectangle(
                (idx + 0.06, 0.12), 0.88, 0.76,
                facecolor=palette_hex[idx],
                edgecolor="#00FF00" if is_cur else "#333333",
                linewidth=2.4 if is_cur else 1.0,
            ))
            rv, gv, bv = int(palette_hex[idx][1:3], 16), int(palette_hex[idx][3:5], 16), int(palette_hex[idx][5:7], 16)
            txt_col = "#FFFFFF" if (0.299 * rv + 0.587 * gv + 0.114 * bv) < 130 else "#111111"
            self.ax_legend.text(idx + 0.5, 0.5, legend_labels[idx], fontsize=7.5, fontweight="bold", color=txt_col, ha="center", va="center")

            self.fig.suptitle(
                f"{status_msg}\n拖动黄点调整网格（松开鼠标自动更新3D） | 点击中心点换色 |验证通过后点下方绿色按钮求解",
                fontsize=8.5,
                fontweight="bold",
                color="#189E4A" if is_valid else "#D9381E",
            )
            self.fig.canvas.draw_idle()

def main():
    p_a = sys.argv[1] if len(sys.argv) > 1 else "view_ufr.jpg"
    p_b = sys.argv[2] if len(sys.argv) > 2 else "view_dbl.jpg"
    img_a = cv2.imread(p_a)
    img_b = cv2.imread(p_b)
    if img_a is None or img_b is None:
        print(f"未找到图片: {p_a} 或 {p_b}")
        return

    InteractiveCubeVerifier(img_a, img_b)
    plt.show()

if __name__ == "__main__":
    main()
