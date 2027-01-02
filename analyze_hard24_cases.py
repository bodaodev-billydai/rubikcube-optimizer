#===analyze_hard24_cases.py===
import time
from cube_core import REVERSE_ROLL_IDS, REVERSE_TURNS, ROLL_TURNS, SOLVED_VEC, apply_turns_vec, format_turns, reverse_vec, roll_vec
from eval_standard_datasets import parse_standard_line
from kociemba_g1_solver import encode_p2_coords
from six_way_god20_solver import ORTHO_ROLL_IDS, SixWayGod20Solver

def solve_six_way_fair_slice(
    solver: SixWayGod20Solver,
    state: tuple[int, ...],
    total_budget_ms: float = 900.0,
    per_entry_ms: float = 25.0,
) -> tuple[int, ...]:
    """改进版：6视角公平时间片轮转 + 单入口硬熔断，杜绝单轴假阳性饿死其他视角"""
    best_sol = solver.solve_fast_g1(state)
    if best_sol and len(best_sol) <= 20:
        return best_sol

    view_buckets = []
    for is_inv, base_vec in ((0, state), (1, reverse_vec(state))):
        for rid in ORTHO_ROLL_IDS:
            rot_vec = base_vec if rid == 0 else roll_vec(base_vec, rid)
            inv_tmap = ROLL_TURNS[REVERSE_ROLL_IDS[rid]]
            p1_list = solver._collect_p1_diverse(rot_vec, extra_depth=3, max_cands=300)
            bucket = []
            for p1 in p1_list:
                p1_len = len(p1)
                if best_sol and p1_len >= len(best_sol):
                    continue
                g1_v = apply_turns_vec(rot_vec, p1)
                cp, ep, sp = encode_p2_coords(g1_v)
                est_total = p1_len + solver._p2_heuristic(cp, ep, sp)
                if not best_sol or est_total < len(best_sol):
                    bucket.append((est_total, p1_len, is_inv, rid, inv_tmap, g1_v, p1))
            bucket.sort(key=lambda x: (x[0], x[1]))
            if bucket:
                view_buckets.append(bucket)

    t_start = time.perf_counter()
    # 轮转调度：每轮从 6 个视角各自取当前最优的 1 个入口执行，且限制单次 Phase 2 最多耗费 per_entry_ms
    idx_ptr = 0
    while view_buckets and (time.perf_counter() - t_start) * 1000 < total_budget_ms:
        next_buckets = []
        for bkt in view_buckets:
            if idx_ptr >= len(bkt):
                continue
            est_total, p1_len, is_inv, rid, inv_tmap, g1_v, p1 = bkt[idx_ptr]
            if best_sol and est_total >= len(best_sol):
                continue

            max_p2 = (len(best_sol) - p1_len - 1) if best_sol else 18
            if max_p2 >= 0:
                entry_dl = min(t_start + total_budget_ms / 1000.0, time.perf_counter() + per_entry_ms / 1000.0)
                p2 = solver.solve_phase2_fast(g1_v, max_p2=max_p2, deadline=entry_dl)
                if p2 is not None:
                    raw_seq = p1 + p2
                    if rid != 0:
                        raw_seq = tuple(inv_tmap[m] for m in raw_seq)
                    if is_inv:
                        raw_seq = tuple(REVERSE_TURNS[m] for m in reversed(raw_seq))
                    opt_sol = solver.rewriter.optimize(raw_seq)
                    if not best_sol or len(opt_sol) < len(best_sol):
                        best_sol = opt_sol
                        if len(best_sol) <= 20:
                            return best_sol
            if idx_ptr + 1 < len(bkt):
                next_buckets.append(bkt)
        view_buckets = next_buckets
        idx_ptr += 1

    return best_sol

if __name__ == "__main__":
    solver = SixWayGod20Solver()
    with open("cube_random1000.txt", "r", encoding="utf-8") as f:
        seqs = [parse_standard_line(line) for line in f if parse_standard_line(line)][:1000]

    print("=== 专项筛查前 1000 条中的 >=24 步硬骨头并测试【6视角公平时间片轮转】 ===\n", flush=True)
    hard_found = 0
    for idx, seq in enumerate(seqs, 1):
        st = apply_turns_vec(SOLVED_VEC, seq)
        old_sol = solver.solve_six_way(st, time_budget_ms=800.0)
        if len(old_sol) >= 24:
            hard_found += 1
            t0 = time.perf_counter()
            new_sol = solve_six_way_fair_slice(solver, st, total_budget_ms=900.0, per_entry_ms=25.0)
            dt = (time.perf_counter() - t0) * 1000
            assert apply_turns_vec(st, new_sol) == SOLVED_VEC
            print(f"[样本 #{idx:3d}] 原六路: {len(old_sol)}步 -> 公平时间片轮转: {len(new_sol):2d}步 (净省 {len(old_sol)-len(new_sol)} 步, {dt:5.1f}ms) | {format_turns(new_sol)}", flush=True)
