#===eval_standard_datasets.py===
import os
import re
import time
from cube_core import SOLVED_VEC, apply_turns_vec, format_turns, parse_path_str
from six_way_god20_solver import SixWayGod20Solver
from tri_axis_god20_optimizer import TriAxisGod20Solver

def parse_standard_line(line: str) -> tuple[int, ...] | None:
    s = line.strip()
    if not s or s.startswith("#") or s.startswith("//"):
        return None
    s = re.sub(r"^\d+[\.:\)]\s*", "", s)
    s = re.sub(r"\(\d+f\*?\)", "", s).strip()
    if not s:
        return None

    tokens = re.findall(r"([ULBRFD])([123']?)", s)
    if not tokens:
        return None

    compact = []
    for face, mod in tokens:
        if mod in ("", "1"):
            compact.append(face)
        elif mod in ("'", "3"):
            compact.append(face.lower())
        elif mod == "2":
            compact.append(face + "2")
    return parse_path_str("".join(compact))

def evaluate_file(
    filename: str,
    six_solver: SixWayGod20Solver,
    tri_solver: TriAxisGod20Solver,
    max_samples: int = 100,
    time_budget_ms: float = 800.0,
):
    if not os.path.exists(filename):
        print(f"[跳过] 未找到文件: {filename}")
        return

    cases = []
    with open(filename, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            seq = parse_standard_line(line)
            if seq:
                cases.append(seq)
                if len(cases) >= max_samples:
                    break

    if not cases:
        print(f"[跳过] 文件 {filename} 中未解析到有效公式")
        return

    print(f"=== 开始 Hard-20 基准测试: {filename} (读取 {len(cases)} 条样本) ===", flush=True)
    g1_lens, tri_lens, six_lens = [], [], []
    g1_times, tri_times, six_times = [], [], []
    hist_tri, hist_six = {}, {}

    for idx, seq in enumerate(cases, 1):
        state = apply_turns_vec(SOLVED_VEC, seq)

        # 1. 单轴基础 G1
        t0 = time.perf_counter()
        sol_g1 = six_solver.solve_fast_g1(state)
        dt_g1 = (time.perf_counter() - t0) * 1000

        # 2. 三轴向并发 G1 (U/D + L/R + F/B)
        t1 = time.perf_counter()
        sol_tri = tri_solver.solve_tri_axis(
            state, target_cap=20, extra_depth=2, cands_per_axis=200, time_budget_ms=time_budget_ms
        )
        dt_tri = (time.perf_counter() - t1) * 1000

        # 3. 六路视角黄金入口 G1 (3轴 × 正反逆元)
        t2 = time.perf_counter()
        sol_six = six_solver.solve_six_way(
            state, target_cap=20, extra_depth=2, cands_per_view=200, time_budget_ms=time_budget_ms
        )
        dt_six = (time.perf_counter() - t2) * 1000

        assert apply_turns_vec(state, sol_g1) == SOLVED_VEC
        assert apply_turns_vec(state, sol_tri) == SOLVED_VEC
        assert apply_turns_vec(state, sol_six) == SOLVED_VEC

        g1_lens.append(len(sol_g1))
        tri_lens.append(len(sol_tri))
        six_lens.append(len(sol_six))

        g1_times.append(dt_g1)
        tri_times.append(dt_tri)
        six_times.append(dt_six)

        hist_tri[len(sol_tri)] = hist_tri.get(len(sol_tri), 0) + 1
        hist_six[len(sol_six)] = hist_six.get(len(sol_six), 0) + 1

        star = "★ 20步极限!" if len(sol_six) == 20 else ""
        print(
            f"  [{idx:4d}/{len(cases)}] 基础G1: {len(sol_g1):2d}步({dt_g1:5.0f}ms) | "
            f"三轴: {len(sol_tri):2d}步({dt_tri:5.0f}ms) | "
            f"六路: {len(sol_six):2d}步({dt_six:5.0f}ms) {star:<9} | {format_turns(sol_six)}",
            flush=True,
        )

    n = len(cases)
    tri_20 = sum(1 for x in tri_lens if x <= 20)
    six_20 = sum(1 for x in six_lens if x <= 20)

    print("-" * 86)
    print(f"【{filename} 三路对比汇总】样本数: {n}")
    print(f"  1. 单轴基础 G1 : 平均 {sum(g1_lens)/n:.2f} 步 | 平均耗时 {sum(g1_times)/n:.1f} ms")
    print(f"  2. 三轴向并发  : 平均 {sum(tri_lens)/n:.2f} 步 | 平均耗时 {sum(tri_times)/n:.1f} ms | 命中20步: {tri_20}/{n} ({tri_20*100/n:.1f}%) | 分布: {dict(sorted(hist_tri.items()))}")
    print(f"  3. 六路黄金入口: 平均 {sum(six_lens)/n:.2f} 步 | 平均耗时 {sum(six_times)/n:.1f} ms | 命中20步: {six_20}/{n} ({six_20*100/n:.1f}%) | 分布: {dict(sorted(hist_six.items()))}\n", flush=True)

if __name__ == "__main__":
    six_solver = SixWayGod20Solver()
    # 复用已加载的查表实例，避免重复初始化
    tri_solver = TriAxisGod20Solver.__new__(TriAxisGod20Solver)
    tri_solver.base = six_solver.base
    tri_solver.rewriter = six_solver.rewriter
    print(f"三路同框对比评估器就绪 (共享内存表初始化耗时: {six_solver.init_ms:.1f} ms)\n", flush=True)

    for fn, limit in [
        ("cube_random10.txt", 10),
        ("cube_random100.txt", 100),
        ("cube_random1000.txt", 1000),
    ]:
        evaluate_file(fn, six_solver, tri_solver, max_samples=limit, time_budget_ms=800.0)
