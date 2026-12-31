#===overnight_god20_hunt.py===
#https://www.cube20.org/
import json
import random
import time
from cube_core import SOLVED_VEC, apply_turns_vec, format_turns, turn_vec
from kociemba_g1_solver import (
    G1_MOVES,
    KociembaG1Solver,
    MOVE_FACE,
    NEXT_P1,
    encode_flip,
    encode_twist,
    encode_udslice,
)
from rule_rewriter import FastRuleRewriter

def collect_multi_level_p1(solver: KociembaG1Solver, state: tuple[int, ...], extra_depth: int = 2, max_cands: int = 80) -> list[tuple[int, ...]]:
    """收集从最短长度 min_p1 到 min_p1 + extra_depth 的多层级 G1 入口"""
    tw0, fl0, sl0 = encode_twist(state), encode_flip(state), encode_udslice(state)
    if tw0 == 0 and fl0 == 0 and sl0 == solver.solved_slice:
        return [()]

    sl_mv, tw_mv, fl_mv = solver.slice_move, solver.twist_move, solver.flip_move
    st_d, sf_d = solver.st_dist, solver.sf_dist
    min_bound = max(st_d[sl0][tw0], sf_d[sl0][fl0])
    results = []

    for target_b in range(min_bound, min_bound + extra_depth + 1):
        def dfs(sl: int, tw: int, fl: int, g: int, last_f: int, path: list[int]):
            if len(results) >= max_cands:
                return
            h1, h2 = st_d[sl][tw], sf_d[sl][fl]
            h = h1 if h1 >= h2 else h2
            if g + h > target_b:
                return
            if g == target_b and h == 0:
                results.append(tuple(path))
                return
            for m in NEXT_P1[last_f + 1]:
                path.append(m)
                dfs(sl_mv[sl][m], tw_mv[tw][m], fl_mv[fl][m], g + 1, MOVE_FACE[m], path)
                path.pop()

        dfs(sl0, tw0, fl0, 0, -1, [])
        if len(results) >= max_cands:
            break
    return results

def run_god20_hunt(num_cases: int = 500, report_file: str = "god20_hunt_report.txt"):
    solver = KociembaG1Solver()
    rewriter = FastRuleRewriter("minimal_rules.json")

    fast_lens, deep_lens = [], []
    fast_times, deep_times = [], []
    hist_deep = {}
    hard_cases = []

    random.seed(2026)
    with open(report_file, "w", encoding="utf-8") as rf:
        def log(msg: str):
            print(msg, flush=True)
            rf.write(msg + "\n")
            rf.flush()

        log(f"=== 夜间上帝之数(<=20步)多入口冲击实证报告 (样本数: {num_cases}) ===\n")

        for idx in range(1, num_cases + 1):
            seq = []
            last_f = -1
            for _ in range(25):
                tid = random.randrange(18)
                f = (tid // 2) if tid < 12 else (tid - 12)
                while f == last_f:
                    tid = random.randrange(18)
                    f = (tid // 2) if tid < 12 else (tid - 12)
                seq.append(tid)
                last_f = f
            scramble = tuple(seq)
            state = apply_turns_vec(SOLVED_VEC, scramble)

            # 1. 快速模式 (仅最短P1层, Top-8入口)
            t0 = time.perf_counter()
            sol_fast = rewriter.optimize(solver.solve(state))
            dt_fast = (time.perf_counter() - t0) * 1000

            # 2. 深度冲击模式 (放宽P1至 min_p1+2 层, 最多80入口 + 动态上界剪枝)
            t1 = time.perf_counter()
            best_deep = sol_fast
            p1_multi = collect_multi_level_p1(solver, state, extra_depth=2, max_cands=80)
            for p1 in p1_multi:
                # 剪枝: 若当前已找到 <= 20 步解且只想追上帝极限，可继续压榨至 <= 19
                max_p2_allow = len(best_deep) - len(p1) - 1
                if max_p2_allow < 0:
                    continue
                g1_v = apply_turns_vec(state, p1)
                p2 = solver.solve_phase2(g1_v, max_p2=max_p2_allow)
                if p2 is not None:
                    cand = rewriter.optimize(p1 + p2)
                    if len(cand) < len(best_deep):
                        best_deep = cand
                        if len(best_deep) <= 18:
                            break
            dt_deep = (time.perf_counter() - t1) * 1000

            assert apply_turns_vec(state, best_deep) == SOLVED_VEC
            fast_lens.append(len(sol_fast))
            deep_lens.append(len(best_deep))
            fast_times.append(dt_fast)
            deep_times.append(dt_deep)
            hist_deep[len(best_deep)] = hist_deep.get(len(best_deep), 0) + 1

            if len(best_deep) >= 22:
                hard_cases.append({"scramble": format_turns(scramble), "steps": len(best_deep), "sol": format_turns(best_deep)})

            if idx % 10 == 0 or len(best_deep) <= 19:
                log(f"[{idx:3d}/{num_cases}] 快速: {len(sol_fast):2d}步 ({dt_fast:5.1f}ms) -> 深度: {len(best_deep):2d}步 ({dt_deep:6.1f}ms) | {format_turns(best_deep)}")

        le20_cnt = sum(1 for x in deep_lens if x <= 20)
        log("\n" + "=" * 72)
        log(f"测试完成! 共 {num_cases} 组随机25步打乱统计:")
        log(f"  1. 快速 G1 模式 : 平均 {sum(fast_lens)/num_cases:.2f} 步 | 平均耗时 {sum(fast_times)/num_cases:.1f} ms")
        log(f"  2. 深度多入口G1 : 平均 {sum(deep_lens)/num_cases:.2f} 步 | 平均耗时 {sum(deep_times)/num_cases:.1f} ms")
        log(f"  3. 达到上帝之数 (<=20步) 比例: {le20_cnt}/{num_cases} ({le20_cnt*100/num_cases:.1f}%)")
        log(f"  4. 步数分布直方图: {dict(sorted(hist_deep.items()))}")

    with open("hard_scrambles.json", "w", encoding="utf-8") as hf:
        json.dump(hard_cases, hf, indent=2, ensure_ascii=False)
    print(f"已保存 {len(hard_cases)} 条 >=22步硬骨头样本至 hard_scrambles.json")

if __name__ == "__main__":
    run_god20_hunt(num_cases=500)
