#===benchmark_three_solvers.py===
import random
import time
from cube_core import SOLVED_VEC, apply_turns_vec, format_turns
from macro_constructive_solver import MachineCornerFirstSolver
from six_way_god20_solver import SixWayGod20Solver

def generate_random_scramble(length: int = 25) -> tuple[int, ...]:
    seq = []
    last_face = -1
    for _ in range(length):
        tid = random.randrange(18)
        face = (tid // 2) if tid < 12 else (tid - 12)
        while face == last_face:
            tid = random.randrange(18)
            face = (tid // 2) if tid < 12 else (tid - 12)
        seq.append(tid)
        last_face = face
    return tuple(seq)

def run_benchmark(num_samples: int = 30, scramble_len: int = 25, seed: int = 2027):
    print("=== 正在初始化三大求解引擎（共享内存查表） ===", flush=True)
    t_init = time.perf_counter()

    macro_solver = MachineCornerFirstSolver(enable_suffix=False)
    six_solver = SixWayGod20Solver()

    init_ms = (time.perf_counter() - t_init) * 1000
    print(
        f"初始化完成 ({init_ms:.1f} ms) | 106.4MB G1全耦合表状态: "
        f"{'已激活' if six_solver.has_coupled_p2 else '未找到(使用基础表)'}\n",
        flush=True,
    )

    random.seed(seed)
    stats = {
        "macro": {"lens": [], "times": []},
        "g1_fast": {"lens": [], "times": []},
        "six_way": {"lens": [], "times": []},
    }

    print(f"=== 开始随机状态三法速度与步数对比 (样本数: {num_samples}, 打乱步长: {scramble_len}) ===", flush=True)
    for idx in range(1, num_samples + 1):
        scramble = generate_random_scramble(scramble_len)
        state = apply_turns_vec(SOLVED_VEC, scramble)

        # 方法 1: 公式宏构造 + 规则重写（安全捕获局部置换环路异常）
        t0 = time.perf_counter()
        try:
            raw_m = macro_solver.solve_raw(state, use_suffix=False)
            sol_macro = macro_solver.rewriter.optimize(raw_m)
            assert apply_turns_vec(state, sol_macro) == SOLVED_VEC
            m_len = len(sol_macro)
            m_str = f"{m_len:3d}步"
            stats["macro"]["lens"].append(m_len)
        except Exception:
            m_str = " 环路跳过"
        dt_macro = (time.perf_counter() - t0) * 1000
        stats["macro"]["times"].append(dt_macro)

        # 方法 2: 单轴基础 G1 二阶段
        t1 = time.perf_counter()
        sol_g1 = six_solver.solve_fast_g1(state)
        dt_g1 = (time.perf_counter() - t1) * 1000
        assert apply_turns_vec(state, sol_g1) == SOLVED_VEC, "基础G1解校验失败！"

        # 方法 3: 六路黄金入口 G1 (3轴 × 正反逆元)
        t2 = time.perf_counter()
        sol_six = six_solver.solve_six_way(
            state, target_cap=20, extra_depth=2, cands_per_view=200, time_budget_ms=600.0
        )
        dt_six = (time.perf_counter() - t2) * 1000
        assert apply_turns_vec(state, sol_six) == SOLVED_VEC, "六路G1解校验失败！"

        stats["g1_fast"]["lens"].append(len(sol_g1))
        stats["g1_fast"]["times"].append(dt_g1)
        stats["six_way"]["lens"].append(len(sol_six))
        stats["six_way"]["times"].append(dt_six)

        star = "★ <=20步!" if len(sol_six) <= 20 else ""
        print(
            f"[{idx:2d}/{num_samples}] "
            f"宏构造: {m_str}({dt_macro:5.1f}ms) | "
            f"基础G1: {len(sol_g1):2d}步({dt_g1:5.1f}ms) | "
            f"六路G1: {len(sol_six):2d}步({dt_six:6.1f}ms) {star:<9} | "
            f"最优解: {format_turns(sol_six)}",
            flush=True,
        )

    n = num_samples
    m_ok = len(stats["macro"]["lens"])
    le20_g1 = sum(1 for x in stats["g1_fast"]["lens"] if x <= 20)
    le20_six = sum(1 for x in stats["six_way"]["lens"] if x <= 20)

    print("\n" + "=" * 86)
    print(f"【三法速度与步数综合对比汇总】({n} 组随机 {scramble_len} 步打乱)")
    if m_ok > 0:
        print(
            f"  1. 宏构造 + 规则重写 : 平均 {sum(stats['macro']['lens'])/m_ok:5.2f} 步 (成功 {m_ok}/{n}) | "
            f"平均耗时 {sum(stats['macro']['times'])/n:6.1f} ms | "
            f"最短/最长: {min(stats['macro']['lens'])}/{max(stats['macro']['lens'])} 步"
        )
    print(
        f"  2. 单轴基础 G1       : 平均 {sum(stats['g1_fast']['lens'])/n:5.2f} 步 | "
        f"平均耗时 {sum(stats['g1_fast']['times'])/n:6.1f} ms | "
        f"<=20步: {le20_g1}/{n} ({le20_g1*100/n:.1f}%) | "
        f"最短/最长: {min(stats['g1_fast']['lens'])}/{max(stats['g1_fast']['lens'])} 步"
    )
    print(
        f"  3. 六路黄金入口 G1   : 平均 {sum(stats['six_way']['lens'])/n:5.2f} 步 | "
        f"平均耗时 {sum(stats['six_way']['times'])/n:6.1f} ms | "
        f"<=20步: {le20_six}/{n} ({le20_six*100/n:.1f}%) | "
        f"最短/最长: {min(stats['six_way']['lens'])}/{max(stats['six_way']['lens'])} 步"
    )
    print("=" * 86)

if __name__ == "__main__":
    run_benchmark(num_samples=30, scramble_len=25)
