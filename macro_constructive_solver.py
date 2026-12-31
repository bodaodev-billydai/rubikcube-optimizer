#===macro_constructive_solver.py===
import json
import os
import random
import time
import numpy as np
from cube_core import (
    ROLL_TURNS,
    SOLVED_VEC,
    UNTURN_TURN_IDS,
    apply_turns_vec,
    format_turns,
    parse_path_str,
    turn_vec,
)
from cube_symmetry import iter_next_vecs
from god_ida_solver import _encode_single_corner_o1
from rule_rewriter import FastRuleRewriter
def _conjugate_seq(setup: tuple[int, ...], core: tuple[int, ...]) -> tuple[int, ...]:
    inv_setup = tuple(UNTURN_TURN_IDS[t] for t in reversed(setup))
    return setup + core + inv_setup
def _build_perm_macros_with_distilled_seeds(rewriter: FastRuleRewriter, seeds_dict: dict[str, str]) -> list[tuple[int, ...]]:
    """使用 IDA* 炼丹炉生成的上帝最短置换种子（6步5循环、7步Z-Perm、9步U/H-Perm）构建紧凑边置换宏库。"""
    perm_seed_strs = [
        seeds_dict.get("1. 双面协同 5 边循环 (用户原创)", "LrBlRd"),
        seeds_dict.get("4. 邻对换 Z-Perm", "UR2L2DR2L2U2"),
        seeds_dict.get("2. 纯 3 边循环 U-Perm", "F2urLF2RluF2"),
        seeds_dict.get("3. 双对换 H-Perm", "R2L2uR2L2U2R2L2u"),
    ]
    setups_1 = [()] + [(t1,) for t1 in range(18)]
    perm_map: dict[tuple[int, ...], tuple[int, ...]] = {}
    for s_str in perm_seed_strs:
        seed = parse_path_str(s_str)
        for rid in range(24):
            rot_seed = tuple(ROLL_TURNS[rid][t] for t in seed)
            for st in setups_1:
                cand = rewriter.optimize(_conjugate_seq(st, rot_seed))
                vec = apply_turns_vec(SOLVED_VEC, cand)
                if vec[:8] == SOLVED_VEC[:8]:
                    e_part = vec[8:]
                    if e_part != SOLVED_VEC[8:]:
                        if e_part not in perm_map or len(cand) < len(perm_map[e_part]):
                            perm_map[e_part] = cand
    return sorted(perm_map.values(), key=len)
    
class MachineCornerFirstSolver:
    """【84MB O(1) 一步角全复原 + 炼丹炉13步上帝最短双边翻 + 6步5循环】完备构造求解器。"""
    def __init__(self, subspace_dir: str = "subspace_db", rules_file: str = "minimal_rules.json", macros_file: str = "optimized_edge_macros.json"):
        t0 = time.perf_counter()
        self.rewriter = FastRuleRewriter(rules_file)
        self.corner_tbl = np.load(os.path.join(subspace_dir, "corner_full_dist_table.npy"))
        if not os.path.exists(macros_file):
            raise FileNotFoundError(f"未找到 {macros_file}，请先运行 python optimize_edge_macros.py 生成。")
        with open(macros_file, "r", encoding="utf-8") as f:
            mdata = json.load(f)
        self.edge_flips = [tuple(seq) for seq in mdata["flips"]]
        cache_perm_fn = os.path.join(subspace_dir, "distilled_edge_perms.json")
        if os.path.exists(cache_perm_fn):
            with open(cache_perm_fn, "r", encoding="utf-8") as pf:
                self.edge_perms = [tuple(seq) for seq in json.load(pf)]
        else:
            self.edge_perms = _build_perm_macros_with_distilled_seeds(self.rewriter, mdata.get("seeds", {}))
            with open(cache_perm_fn, "w", encoding="utf-8") as pf:
                json.dump([list(seq) for seq in self.edge_perms], pf)
        self.init_ms = (time.perf_counter() - t0) * 1000
    def solve_all_corners_direct(self, vec: tuple[int, ...]) -> tuple[int, ...]:
        """利用 84MB O(1) 角块全集查询表，毫秒级一步解决全部 8 个角块。"""
        cur = vec
        path = []
        for _ in range(12):
            dist = int(self.corner_tbl[_encode_single_corner_o1(cur)])
            if dist == 0:
                return tuple(path)
            for nxt, tid in iter_next_vecs(cur):
                if int(self.corner_tbl[_encode_single_corner_o1(nxt)]) == dist - 1:
                    path.append(tid)
                    cur = nxt
                    break
        return tuple(path)

    def solve_edge_positions_only(self, vec: tuple[int, ...]) -> tuple[int, ...]:
        cur = vec
        path = []
        used_macros = set()
        for _ in range(20):
            bad_pos = sum(1 for i in range(12) if (cur[8 + i] >> 1) != i)
            if bad_pos == 0:
                return tuple(path)
            bad_ori = sum(1 for i in range(12) if (cur[8 + i] & 1) != 0)
            best_seq = None
            best_score = (-9999, 0)
            for macro in self.edge_perms:
                nxt = apply_turns_vec(cur, macro)
                nb_pos = sum(1 for i in range(12) if (nxt[8 + i] >> 1) != i)
                pos_gain = bad_pos - nb_pos
                if pos_gain > 0:
                    nb_ori = sum(1 for i in range(12) if (nxt[8 + i] & 1) != 0)
                    ori_gain = bad_ori - nb_ori
                    # 只奖励单步效率
                    score = (pos_gain * 20 - len(macro), ori_gain, pos_gain)
                    if score > best_score:
                        best_score = score
                        best_seq = macro
            if best_seq is None:
                for macro in self.edge_perms:
                    nxt = apply_turns_vec(cur, macro)
                    sig = (nxt[8:], macro)
                    if sig not in used_macros:
                        used_macros.add(sig)
                        best_seq = macro
                        break
            cur = apply_turns_vec(cur, best_seq)
            path.extend(best_seq)
        raise RuntimeError("Edge position solver exceeded max steps!")

    def solve_edge_orientations_only(self, vec: tuple[int, ...]) -> tuple[int, ...]:
        cur = vec
        path = []
        for _ in range(12):
            bad_cnt = sum(1 for i in range(12) if (cur[8 + i] & 1) != 0)
            if bad_cnt == 0:
                return tuple(path)
            best_seq = None
            best_score = (-999, 0)
            for macro in self.edge_flips:
                nxt = apply_turns_vec(cur, macro)
                nb = sum(1 for i in range(12) if (nxt[8 + i] & 1) != 0)
                gain = bad_cnt - nb
                if gain > 0:
                    score = (gain * 20 - len(macro), gain)
                    if score > best_score:
                        best_score = score
                        best_seq = macro
            if best_seq is None:
                best_seq = self.edge_flips[0]
            cur = apply_turns_vec(cur, best_seq)
            path.extend(best_seq)
        raise RuntimeError("Edge orientation solver exceeded max steps!")
    def solve_raw(self, state: tuple[int, ...]) -> tuple[int, ...]:
        p_corners = self.solve_all_corners_direct(state)
        s1 = apply_turns_vec(state, p_corners)
        assert s1[:8] == SOLVED_VEC[:8], "角块一步复原校验失败！"
        p_epos = self.solve_edge_positions_only(s1)
        s2 = apply_turns_vec(s1, p_epos)
        p_eori = self.solve_edge_orientations_only(s2)
        full = self.rewriter.optimize(p_corners + p_epos + p_eori)
        assert apply_turns_vec(state, full) == SOLVED_VEC, "最终复原状态校验失败！"
        return full
def fast_optimize_9(optimizer, turns: tuple[int, ...]) -> tuple[int, ...]:
    cur = list(optimizer.rewriter.optimize(turns))
    while True:
        cur, hit = optimizer._run_single_window_pass(cur, window_size=9, max_search_level=8)
        if not hit:
            break
    return tuple(cur)
def main():
    from window9_optimizer import LadderWindowOptimizer
    solver = MachineCornerFirstSolver()
    avg_flip = sum(len(x) for x in solver.edge_flips) / len(solver.edge_flips)
    print(f"炼丹炉升级版构造求解器就绪 (边置换宏: {len(solver.edge_perms)} 种 | 66种双棱翻均长: {avg_flip:.2f} 步 | 初始化: {solver.init_ms:.1f} ms)")
    optimizer = LadderWindowOptimizer()
    print(f"热内存9步滑动窗口优化器就绪 (耗时: {optimizer.init_ms:.1f} ms)\n")
    random.seed(2026)
    for idx in range(1, 5):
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
        state = apply_turns_vec(SOLVED_VEC, tuple(seq))
        t1 = time.perf_counter()
        raw_sol = solver.solve_raw(state)
        ms_solve = (time.perf_counter() - t1) * 1000
        t2 = time.perf_counter()
        opt_sol = fast_optimize_9(optimizer, raw_sol)
        ms_opt = (time.perf_counter() - t2) * 1000
        assert apply_turns_vec(state, opt_sol) == SOLVED_VEC
        print(f"=== 随机25步打乱 #{idx}: {format_turns(tuple(seq))} ===")
        print(f"  1. 炼丹宏构造解 ({len(raw_sol):3d} 步, 耗时 {ms_solve:5.1f} ms): {format_turns(raw_sol)}")
        print(f"  2. 9步滑窗压榨 ({len(opt_sol):3d} 步, 耗时 {ms_opt:6.1f} ms): {format_turns(opt_sol)}")
        print(f"  >>> 净削减冗余: {len(raw_sol) - len(opt_sol)} 步!\n")
if __name__ == "__main__":
    main()

