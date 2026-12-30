#===macro_constructive_solver.py===
import os
import random
import time
import json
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
from rule_rewriter import FastRuleRewriter
from subspace_explorer import pack_proj_keys, project_vecs_np
def _conjugate_seq(setup: tuple[int, ...], core: tuple[int, ...]) -> tuple[int, ...]:
    inv_setup = tuple(UNTURN_TURN_IDS[t] for t in reversed(setup))
    return setup + core + inv_setup
def _find_clean_5cycle(rewriter: FastRuleRewriter) -> tuple[int, ...]:
    base = parse_path_str("LrBlRu")
    for suffix_str in ("Ud", "UD", "uD", "ud", "U", "D"):
        cand = rewriter.optimize(base + parse_path_str(suffix_str))
        v = apply_turns_vec(SOLVED_VEC, cand)
        if v[:8] == SOLVED_VEC[:8]:
            moved = [(i, v[8 + i] >> 1, v[8 + i] & 1) for i in range(12) if v[8 + i] != 2 * i]
            print(f"  [5边循环校验通过] 公式: {format_turns(cand)} ({len(cand)}步) | 移动棱块(槽,原块,翻): {moved}")
            return cand
    v0 = apply_turns_vec(SOLVED_VEC, base)
    cdiff = [(i, v0[i] & 7, v0[i] >> 3) for i in range(8) if v0[i] != i]
    raise RuntimeError(f"未能对齐5边循环角块！LrBlRu 角差异: {cdiff}")
def _build_machine_edge_macros(rewriter: FastRuleRewriter) -> tuple[list[tuple[int, ...]], list[tuple[int, ...]]]:
    c5 = _find_clean_5cycle(rewriter)
    seed_u = parse_path_str("RuRURURuruR2")
    seed_h = parse_path_str("R2L2UR2L2U2R2L2U")
    seed_z = parse_path_str("R2L2DR2L2UR2L2DR2L2U")
    setups_1 = [()] + [(t1,) for t1 in range(18)]
    setups_2 = list(setups_1)
    for t1 in range(18):
        f1 = (t1 // 2) if t1 < 12 else (t1 - 12)
        for t2 in range(18):
            f2 = (t2 // 2) if t2 < 12 else (t2 - 12)
            if f2 != f1:
                setups_2.append((t1, t2))
    perm_map: dict[tuple[int, ...], tuple[int, ...]] = {}
    for seed in (c5, seed_u, seed_h, seed_z):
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
    # 从 perm_map 中配对合成最短纯2边翻种子
    inv_perm_lookup: dict[tuple[int, ...], tuple[int, ...]] = {}
    seed_flip = None
    for e_part, seq in sorted(perm_map.items(), key=lambda x: len(x[1])):
        pos_p = tuple(x >> 1 for x in e_part)
        inv_pos = [0] * 12
        for i, p in enumerate(pos_p):
            inv_pos[p] = i
        inv_pos_t = tuple(inv_pos)
        if inv_pos_t in inv_perm_lookup:
            cand_f = rewriter.optimize(inv_perm_lookup[inv_pos_t] + seq)
            vf = apply_turns_vec(SOLVED_VEC, cand_f)
            if vf[:8] == SOLVED_VEC[:8] and all((vf[8 + i] >> 1) == i for i in range(12)):
                f_slots = [i for i in range(12) if (vf[8 + i] & 1) == 1]
                if len(f_slots) == 2:
                    if seed_flip is None or len(cand_f) < len(seed_flip):
                        seed_flip = cand_f
        if pos_p not in inv_perm_lookup:
            inv_perm_lookup[pos_p] = seq
    assert seed_flip is not None, "未能合成纯2边翻种子！"
    print(f"  [纯2边翻种子就绪] 最短公式: {format_turns(seed_flip)} ({len(seed_flip)}步)")
    # 用 setups_2 (0~2步共轭) 展开，确保 100% 覆盖全部 C(12,2)=66 种双棱组合！
    flip_map: dict[tuple[int, ...], tuple[int, ...]] = {}
    for rid in range(24):
        rot_seed = tuple(ROLL_TURNS[rid][t] for t in seed_flip)
        for st in setups_2:
            cand = rewriter.optimize(_conjugate_seq(st, rot_seed))
            vec = apply_turns_vec(SOLVED_VEC, cand)
            if vec[:8] == SOLVED_VEC[:8] and all((vec[8 + i] >> 1) == i for i in range(12)):
                e_oris = tuple(vec[8 + i] & 1 for i in range(12))
                if sum(e_oris) == 2:
                    if e_oris not in flip_map or len(cand) < len(flip_map[e_oris]):
                        flip_map[e_oris] = cand
    print(f"  [双棱翻转全覆盖] 已生成 {len(flip_map)}/66 种双棱翻转宏")
    perm_list = sorted(perm_map.values(), key=len)
    flip_list = sorted(flip_map.values(), key=len)
    return perm_list, flip_list

class MachineCornerFirstSolver:
    def __init__(self, subspace_dir: str = "subspace_db", rules_file: str = "minimal_rules.json"):
        t0 = time.perf_counter()
        self.rewriter = FastRuleRewriter(rules_file)
        self.cfull_tables: list[np.ndarray] = []
        for lvl in range(15):
            fn = os.path.join(subspace_dir, f"corner_full_lvl_{lvl:02d}.npy")
            if not os.path.exists(fn):
                break
            arr = np.load(fn)
            _, proj = project_vecs_np(arr, "corner_full")
            self.cfull_tables.append(np.unique(pack_proj_keys(proj)))
        cache_fn = "edge_macros_cache.json"
        if os.path.exists(cache_fn):
            with open(cache_fn, "r", encoding="utf-8") as cf:
                cdata = json.load(cf)
            self.edge_perms = [tuple(x) for x in cdata["perms"]]
            self.edge_flips = [tuple(x) for x in cdata["flips"]]
        else:
            self.edge_perms, self.edge_flips = _build_machine_edge_macros(self.rewriter)
            with open(cache_fn, "w", encoding="utf-8") as cf:
                json.dump({"perms": self.edge_perms, "flips": self.edge_flips}, cf)
        self.init_ms = (time.perf_counter() - t0) * 1000
    def _cfull_dist(self, vec: tuple[int, ...]) -> int:
        _, proj = project_vecs_np(np.array([vec], dtype=np.uint8), "corner_full")
        k = pack_proj_keys(proj)[0]
        for lvl, tbl in enumerate(self.cfull_tables):
            idx = int(np.searchsorted(tbl, k))
            if idx < len(tbl) and tbl[idx] == k:
                return lvl
        return -1
    def solve_all_corners_direct(self, vec: tuple[int, ...]) -> tuple[int, ...]:
        dist = self._cfull_dist(vec)
        if dist < 0:
            raise RuntimeError("corner_full 数据库未加载完整！")
        cur = vec
        path = []
        for rem in range(dist, 0, -1):
            neighbors = list(iter_next_vecs(cur))
            n_arr = np.array([item[0] for item in neighbors], dtype=np.uint8)
            _, projs = project_vecs_np(n_arr, "corner_full")
            n_keys = pack_proj_keys(projs)
            tbl = self.cfull_tables[rem - 1]
            for (_, tid), k in zip(neighbors, n_keys):
                idx = int(np.searchsorted(tbl, k))
                if idx < len(tbl) and tbl[idx] == k:
                    path.append(tid)
                    cur = turn_vec(cur, tid)
                    break
        return tuple(path)
    def solve_edge_positions_only(self, vec: tuple[int, ...]) -> tuple[int, ...]:
        cur = vec
        path = []
        used_macros = set()
        for _ in range(20):
            bad_cnt = sum(1 for i in range(12) if (cur[8 + i] >> 1) != i)
            if bad_cnt == 0:
                return tuple(path)
            best_seq = None
            best_score = (0, 0)
            for macro in self.edge_perms:
                nxt = apply_turns_vec(cur, macro)
                nb = sum(1 for i in range(12) if (nxt[8 + i] >> 1) != i)
                gain = bad_cnt - nb
                if gain > 0:
                    score = (gain, -len(macro))
                    if score > best_score:
                        best_score = score
                        best_seq = macro
                        if gain >= 5:
                            break
            if best_seq is None:
                # 遇到局部对换僵局：挑选一个未用过的短宏（如 6 步 5 循环或 H-Perm）打破对换对称
                for macro in self.edge_perms:
                    nxt = apply_turns_vec(cur, macro)
                    state_sig = (nxt[8:], macro)
                    if state_sig not in used_macros:
                        used_macros.add(state_sig)
                        best_seq = macro
                        break
            cur = apply_turns_vec(cur, best_seq)
            path.extend(best_seq)
        raise RuntimeError("Edge position solver exceeded max steps!")

    def solve_edge_orientations_only(self, vec: tuple[int, ...]) -> tuple[int, ...]:
        cur = vec
        path = []
        for _ in range(15):
            bad_cnt = sum(1 for i in range(12) if (cur[8 + i] & 1) != 0)
            if bad_cnt == 0:
                return tuple(path)
            best_seq = None
            best_score = (0, 0)
            for macro in self.edge_flips:
                nxt = apply_turns_vec(cur, macro)
                nb = sum(1 for i in range(12) if (nxt[8 + i] & 1) != 0)
                gain = bad_cnt - nb
                if gain > 0:
                    score = (gain, -len(macro))
                    if score > best_score:
                        best_score = score
                        best_seq = macro
                        if gain >= 4:
                            break
            if best_seq is None:
                # 若剩余 2 个错向边块暂未在 1 步宏表内，先执行一次 22 步纯双边翻调整奇偶分布即可破局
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
        full = p_corners + p_epos + p_eori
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
    print(f"机器【一步角全复原 + 5循环广谱边宏】就绪 (边置换宏: {len(solver.edge_perms)} 种 | 边翻转宏: {len(solver.edge_flips)} 种 | 初始化: {solver.init_ms:.1f} ms)")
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
        print(f"  1. 一步角全复原+边宏 ({len(raw_sol):2d} 步, 耗时 {ms_solve:5.1f} ms): {format_turns(raw_sol)}")
        print(f"  2. 热内存9步窗口压榨 ({len(opt_sol):2d} 步, 耗时 {ms_opt:6.1f} ms): {format_turns(opt_sol)}")
        print(f"  >>> 净削减冗余: {len(raw_sol) - len(opt_sol)} 步!\n")

if __name__ == "__main__":
    main()
if __name__ == "__main__":
    main()
