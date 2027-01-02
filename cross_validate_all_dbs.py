#===cross_validate_all_dbs.py===
import random
import time
import numpy as np
from cube_codec import unzip_vec
from cube_core import SOLVED_VEC, apply_turns_vec, roll_vec, turn_vec
from edge6_symmetric_pdb import SymmetricEdge6Solver
from kociemba_g1_solver import G1_MOVES, encode_p2_coords
from six_way_god20_solver import HtmG1Lookup11, SixWayGod20Solver

def _to_ud_g1(vec: tuple[int, ...]) -> tuple[int, ...] | None:
    for rid in (0, 4, 1):
        rv = vec if rid == 0 else roll_vec(vec, rid)
        if (
            all((rv[i] >> 3) == 0 for i in range(8))
            and all((rv[8 + i] & 1) == 0 for i in range(12))
            and all((rv[16 + i] >> 1) >= 8 for i in range(4))
        ):
            return rv
    return None

def run_full_cross_validation():
    t0 = time.perf_counter()
    print("=== 开始全仓库多源数据库与求解器交叉一致性审计 ===", flush=True)
    print("  [初始化] 正在加载 178.67MB HTM-G1 库与 106.4MB G1 全耦合表...", flush=True)

    lk11 = HtmG1Lookup11("subspace_db/htm_g1_0to11_canon.npz")
    six_solver = SixWayGod20Solver()
    print(f"  [初始化] 加载完成 ({time.perf_counter()-t0:.2f}s)\n", flush=True)

    # 审计 1: 0~8层表 vs 0~11层表
    t1 = time.perf_counter()
    d8 = np.load("subspace_db/htm_g1_0to8_canon.npz")
    lo8, hi8, dist8 = d8["low"], d8["high"], d8["dist"]
    mismatch_1 = 0
    for i in range(len(lo8)):
        hi_v = int(hi8[i])
        lo_v = lo8[i]
        l, r = int(lk11.lookup_offsets[hi_v]), int(lk11.lookup_offsets[hi_v + 1])
        pos = l + int(np.searchsorted(lk11.low[l:r], lo_v, side="left"))
        if pos >= r or lk11.low[pos] != lo_v or lk11.dist[pos] != dist8[i]:
            mismatch_1 += 1
    assert mismatch_1 == 0, f"审计1失败: 发现 {mismatch_1} 条不一致!"
    print(f"[通过 1/5] 0~8层表 ({len(lo8):,d}条) 与 0~11层表 ({lk11.n:,d}条) 100% 零冲突! ({time.perf_counter()-t1:.2f}s)", flush=True)

    # 审计 2: 0~9层 HTM-G1 vs KnownCubeDB (使用 28 步纯二进制二分，毫秒级完成)
    t2 = time.perf_counter()
    idx_0to9 = np.nonzero(lk11.dist <= 9)[0]
    random.seed(42)
    sample_0to9 = random.sample(idx_0to9.tolist(), min(300, len(idx_0to9)))
    mismatch_2 = 0
    for step_i, pos in enumerate(sample_0to9, 1):
        if step_i % 100 == 0:
            print(f"    -> 审计 2 进度: {step_i}/{len(sample_0to9)}...", flush=True)
        k = (int(lk11.high[pos]) << 64) | int(lk11.low[pos])
        expected_d = int(lk11.dist[pos])
        if not lk11._in_full_db_level(unzip_vec(k), expected_d):
            mismatch_2 += 1
    assert mismatch_2 == 0, f"审计2失败: {mismatch_2} 条与全库不符!"
    print(f"[通过 2/5] 0~9层 HTM-G1 与 1.83亿全状态库抽样 300 条 100% 精确吻合! ({time.perf_counter()-t2:.2f}s)", flush=True)
    # 审计 3: d_HTM <= d_G1 可采纳性与跨界捷径验证
    t3 = time.perf_counter()
    sample_all = random.sample(range(lk11.n), 200)
    violate_3, shortcut_count = 0, 0
    for step_i, pos in enumerate(sample_all, 1):
        if step_i % 100 == 0:
            print(f"    -> 审计 3 进度: {step_i}/{len(sample_all)}...", flush=True)
        k = (int(lk11.high[pos]) << 64) | int(lk11.low[pos])
        htm_d = int(lk11.dist[pos])
        g1_v = _to_ud_g1(unzip_vec(k))
        assert g1_v is not None
        p2 = six_solver.solve_phase2_fast(g1_v, max_p2=18)
        assert p2 is not None
        if len(p2) < htm_d:
            violate_3 += 1
        elif len(p2) > htm_d:
            shortcut_count += 1
    assert violate_3 == 0, f"审计3失败: 出现 {violate_3} 条悖论!"
    print(f"[通过 3/5] 200条跨层样本满足 d_HTM <= d_G1 (100%无悖论, {shortcut_count} 条存在跨界抄近道)! ({time.perf_counter()-t3:.2f}s)", flush=True)

    # 审计 4: 106.4MB G1 全耦合位置表可采纳性
    t4 = time.perf_counter()
    assert six_solver.has_coupled_p2, "未加载 g1_cp_ep_table.npz!"
    inadmissible_4 = 0
    for _ in range(300):
        v = SOLVED_VEC
        for _ in range(random.randint(1, 20)):
            v = turn_vec(v, random.choice(G1_MOVES))
        cp, ep, sp = encode_p2_coords(v)
        h_coupled = six_solver._p2_heuristic(cp, ep, sp)
        p2 = six_solver.solve_phase2_fast(v, max_p2=18)
        assert p2 is not None
        if h_coupled > len(p2):
            inadmissible_4 += 1
    assert inadmissible_4 == 0, f"审计4失败: 发现 {inadmissible_4} 条高估!"
    print(f"[通过 4/5] 106.4MB G1耦合剪枝表 300 次随机残局 100% 满足可采纳性! ({time.perf_counter()-t4:.2f}s)", flush=True)

    # 审计 5: 40.6MB 双6棱 PDB 下界与六路求解器一致性
    t5 = time.perf_counter()
    e6_solver = SymmetricEdge6Solver("subspace_db")
    violate_5 = 0
    for step_i in range(1, 31):
        if step_i % 10 == 0:
            print(f"    -> 审计 5 进度: {step_i}/30...", flush=True)
        v = SOLVED_VEC
        for _ in range(25):
            v = turn_vec(v, random.randrange(18))
        sol = six_solver.solve_six_way(v, time_budget_ms=300.0)
        assert apply_turns_vec(v, sol) == SOLVED_VEC
        h_sub = e6_solver.edges_12_lower_bound(v)
        if len(sol) < h_sub:
            violate_5 += 1
    assert violate_5 == 0, "审计5失败: 求解步数低于双6棱下界!"
    print(f"[通过 5/5] 六路求解器与 40.6MB 双6棱 PDB 下界 100% 兼容! ({time.perf_counter()-t5:.2f}s)", flush=True)

    print(f"\n=== 全部 5 项跨库交叉一致性审计绿色通过! (总耗时: {time.perf_counter()-t0:.2f}s) ===")

if __name__ == "__main__":
    run_full_cross_validation()
