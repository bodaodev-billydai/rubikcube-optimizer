#===cube_render.py===
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

from cube_core import (
    SOLVED_VEC,
    UNTURN_TURN_IDS,
    apply_turns_vec,
    format_turns,
    parse_path_str,
    turn_vec,
)

class CubeRenderer3D:
    TOP, LEFT, REAR, RIGHT, FRONT, BOTTOM = range(6)
    COLORS = ("#D9381E", "#1E6BD9", "#F2C911", "#189E4A", "#F5F5F5", "#F27911")
    GAP_SIZE = 0.03

    CORNER_POSITIONS = (
        (((0, 2, 3, 1, 1, 0), (0, 3, 2, 1, 0, 1), (0, 2, 2, 0, 1, 1)), (TOP, REAR, LEFT)),
        (((2, 2, 3, 1, 1, 0), (3, 2, 2, 0, 1, 1), (2, 3, 2, 1, 0, 1)), (TOP, RIGHT, REAR)),
        (((2, 0, 3, 1, 1, 0), (2, 0, 2, 1, 0, 1), (3, 0, 2, 0, 1, 1)), (TOP, FRONT, RIGHT)),
        (((0, 0, 3, 1, 1, 0), (0, 0, 2, 0, 1, 1), (0, 0, 2, 1, 0, 1)), (TOP, LEFT, FRONT)),
        (((0, 0, 0, 1, 1, 0), (0, 0, 0, 1, 0, 1), (0, 0, 0, 0, 1, 1)), (BOTTOM, FRONT, LEFT)),
        (((2, 0, 0, 1, 1, 0), (3, 0, 0, 0, 1, 1), (2, 0, 0, 1, 0, 1)), (BOTTOM, RIGHT, FRONT)),
        (((2, 2, 0, 1, 1, 0), (2, 3, 0, 1, 0, 1), (3, 2, 0, 0, 1, 1)), (BOTTOM, REAR, RIGHT)),
        (((0, 2, 0, 1, 1, 0), (0, 2, 0, 0, 1, 1), (0, 3, 0, 1, 0, 1)), (BOTTOM, LEFT, REAR)),
    )

    EDGE_POSITIONS = (
        (((1, 2, 3, 1, 1, 0), (1, 3, 2, 1, 0, 1)), (TOP, REAR)),
        (((2, 1, 3, 1, 1, 0), (3, 1, 2, 0, 1, 1)), (TOP, RIGHT)),
        (((1, 0, 3, 1, 1, 0), (1, 0, 2, 1, 0, 1)), (TOP, FRONT)),
        (((0, 1, 3, 1, 1, 0), (0, 1, 2, 0, 1, 1)), (TOP, LEFT)),
        (((1, 0, 0, 1, 1, 0), (1, 0, 0, 1, 0, 1)), (BOTTOM, FRONT)),
        (((2, 1, 0, 1, 1, 0), (3, 1, 0, 0, 1, 1)), (BOTTOM, RIGHT)),
        (((1, 2, 0, 1, 1, 0), (1, 3, 0, 1, 0, 1)), (BOTTOM, REAR)),
        (((0, 1, 0, 1, 1, 0), (0, 1, 0, 0, 1, 1)), (BOTTOM, LEFT)),
        (((0, 2, 1, 0, 1, 1), (0, 3, 1, 1, 0, 1)), (LEFT, REAR)),
        (((3, 2, 1, 0, 1, 1), (2, 3, 1, 1, 0, 1)), (RIGHT, REAR)),
        (((3, 0, 1, 0, 1, 1), (2, 0, 1, 1, 0, 1)), (RIGHT, FRONT)),
        (((0, 0, 1, 0, 1, 1), (0, 0, 1, 1, 0, 1)), (LEFT, FRONT)),
    )

    CENTER_POSITIONS = (
        (((1, 1, 3, 1, 1, 0),), (TOP,)),
        (((0, 1, 1, 0, 1, 1),), (LEFT,)),
        (((1, 3, 1, 1, 0, 1),), (REAR,)),
        (((3, 1, 1, 0, 1, 1),), (RIGHT,)),
        (((1, 0, 1, 1, 0, 1),), (FRONT,)),
        (((1, 1, 0, 1, 1, 0),), (BOTTOM,)),
    )

    @classmethod
    def _shrink(cls, x: float, dx: float) -> tuple[float, float]:
        if dx:
            return x + cls.GAP_SIZE / 2, dx - cls.GAP_SIZE
        return x, cls.GAP_SIZE / 6

    @classmethod
    def _draw_stickers(cls, ax, geom_tuple, face_tuple, artists: list):
        for (x, y, z, dx, dy, dz), f in zip(geom_tuple, face_tuple):
            x, dx = cls._shrink(x, dx)
            y, dy = cls._shrink(y, dy)
            z, dz = cls._shrink(z, dz)
            bar = ax.bar3d(x, y, z, dx, dy, dz, color=cls.COLORS[f], shade=False, edgecolor="#222222", linewidth=0.4)
            artists.append(bar)

    @classmethod
    def draw_vec(cls, ax, vec: tuple[int, ...], artists: list):
        """在指定 3D 坐标轴上绘制 20 维扁平向量对应的魔方状态。"""
        corners, edges = vec[:8], vec[8:]
        for c, pv in enumerate(corners):
            ori, pos = divmod(pv, 8)
            faces = cls.CORNER_POSITIONS[pos][1]
            if ori:
                faces = faces[ori:] + faces[:ori]
            cls._draw_stickers(ax, cls.CORNER_POSITIONS[c][0], faces, artists)
        for c, pv in enumerate(edges):
            pos, ori = divmod(pv, 2)
            faces = cls.EDGE_POSITIONS[pos][1]
            if ori:
                faces = faces[::-1]
            cls._draw_stickers(ax, cls.EDGE_POSITIONS[c][0], faces, artists)
        for c in range(6):
            cls._draw_stickers(ax, cls.CENTER_POSITIONS[c][0], cls.CENTER_POSITIONS[c][1], artists)

    @staticmethod
    def setup_ax(ax, title: str = ""):
        ax.set_xlim(0, 3)
        ax.set_ylim(0, 3)
        ax.set_zlim(0, 3)
        ax.set_box_aspect((1, 1, 1))
        ax.set_axis_off()
        ax.view_init(elev=26, azim=-48)
        if title:
            ax.set_title(title, fontsize=11, pad=8)

def _wrap_turns_str(turns: tuple[int, ...], per_line: int = 12) -> str:
    if not turns:
        return "(初始打乱态)"
    lines = []
    for i in range(0, len(turns), per_line):
        chunk = turns[i : i + per_line]
        lines.append(" ".join(format_turns((t,)) for t in chunk))
    return "\n".join(lines)

def animate_optimization_comparison(
    case_name: str,
    raw_turns: tuple[int, ...],
    opt_turns: tuple[int, ...],
    interval_ms: int = 450,
):
    scrambled = apply_turns_vec(SOLVED_VEC, tuple(UNTURN_TURN_IDS[t] for t in reversed(raw_turns)))
    raw_frames = [scrambled]
    cur = scrambled
    for t in raw_turns:
        cur = turn_vec(cur, t)
        raw_frames.append(cur)
    opt_frames = [scrambled]
    cur = scrambled
    for t in opt_turns:
        cur = turn_vec(cur, t)
        opt_frames.append(cur)
    total_frames = max(len(raw_frames), len(opt_frames)) + 3
    fig = plt.figure(figsize=(12, 6.2))
    fig.suptitle(f"{case_name}  (原始 {len(raw_turns)} 步  vs  优化 {len(opt_turns)} 步)", fontsize=13, fontweight="bold", y=0.96)
    ax_left = fig.add_subplot(121, projection="3d")
    ax_right = fig.add_subplot(122, projection="3d")
    fig.subplots_adjust(left=0.04, right=0.96, bottom=0.04, top=0.78, wspace=0.15)
    artists_left: list = []
    artists_right: list = []
    def update(frame_idx: int):
        for a in artists_left:
            a.remove()
        artists_left.clear()
        for a in artists_right:
            a.remove()
        artists_right.clear()
        idx_l = min(frame_idx, len(raw_frames) - 1)
        idx_r = min(frame_idx, len(opt_frames) - 1)
        CubeRenderer3D.setup_ax(ax_left)
        CubeRenderer3D.draw_vec(ax_left, raw_frames[idx_l], artists_left)
        step_str_l = _wrap_turns_str(raw_turns[:idx_l], per_line=12)
        status_l = " [已复原]" if idx_l == len(raw_frames) - 1 else ""
        ax_left.set_title(f"原始路径: 第 {idx_l}/{len(raw_turns)} 步{status_l}\n{step_str_l}", fontsize=10, pad=12)
        CubeRenderer3D.setup_ax(ax_right)
        CubeRenderer3D.draw_vec(ax_right, opt_frames[idx_r], artists_right)
        step_str_r = _wrap_turns_str(opt_turns[:idx_r], per_line=12)
        status_r = " [已提前复原!]" if idx_r == len(opt_frames) - 1 else ""
        ax_right.set_title(f"优化路径: 第 {idx_r}/{len(opt_turns)} 步{status_r}\n{step_str_r}", fontsize=10, pad=12, color="#189E4A" if status_r else "black")
        return artists_left + artists_right
    anim = FuncAnimation(fig, update, frames=total_frames, interval=interval_ms, repeat=True, blit=False)
    plt.show()
    return anim

def solve_and_render_arbitrary(scramble_str: str, interval_ms: int = 220):
    """对任意给定的打乱序列自动求解、压榨冗余，并弹出左右 3D 双魔方同步还原对比动画。"""
    from macro_constructive_solver import MachineCornerFirstSolver, fast_optimize_9
    from window9_optimizer import LadderWindowOptimizer

    scramble_turns = parse_path_str(scramble_str)
    scrambled_state = apply_turns_vec(SOLVED_VEC, scramble_turns)

    print(f"\n正在求解任意打乱状态: {format_turns(scramble_turns)} ({len(scramble_turns)} 步)...")
    solver = MachineCornerFirstSolver()
    optimizer = LadderWindowOptimizer()

    raw_sol = solver.solve_raw(scrambled_state)
    opt_sol = fast_optimize_9(optimizer, raw_sol)
    assert apply_turns_vec(scrambled_state, opt_sol) == SOLVED_VEC, "3D演示还原路径校验失败！"

    print(f"  保底构造解: {len(raw_sol)} 步 -> 滑动窗口压缩后: {len(opt_sol)} 步 (省 {len(raw_sol) - len(opt_sol)} 步) {format_turns(opt_sol)}")
    print("  正在启动 3D 双屏同步还原动画 (左侧: 原始构造解 | 右侧: 压缩优化解)...")
    animate_optimization_comparison(
        f"任意打乱自动复原演示 (打乱: {format_turns(scramble_turns)})",
        raw_sol,
        opt_sol,
        interval_ms=interval_ms,
    )

if __name__ == "__main__":
    # 直接传入任意 20~25 步深度随机打乱进行全自动求解 + 3D 双屏还原动画演示
    demo_scramble = "dRFR2B2F2R2L2D2ufDB2lB2F2B2L2R2LFR2dlR"
    solve_and_render_arbitrary(demo_scramble, interval_ms=200)

if __name__ == "__main__" and False:
    from hybrid_optimizer import HybridPathOptimizer
    optimizer = HybridPathOptimizer()
    demo_cases = [
        ("案例1: 局部同面与对面冗余坍缩", "lfuUUUrUDu", 500),
        ("案例2: 经典 Y-Perm 速拧公式上帝视角压缩", "FRuruRUrfRUrurFRf", 450),
        ("案例3: 长度6交换子 + OLL + PLL 混合长序列", "U2L2R2U2D2RUrUruFRfRUrurFR2uruRUrf", 350),
    ]
    for title, f_str, speed in demo_cases:
        raw_t = parse_path_str(f_str)
        opt_t = optimizer.optimize_turns(raw_t, max_extra_steps=4)
        print(f"正在演示 [{title}]: {format_turns(raw_t)} ({len(raw_t)}步) -> {format_turns(opt_t)} ({len(opt_t)}步)")
        print("  (关闭当前 3D 窗口后自动进入下一个案例...)")
        animate_optimization_comparison(title, raw_t, opt_t, interval_ms=speed)
