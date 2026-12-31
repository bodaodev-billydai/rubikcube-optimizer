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
    roll_vec,
    turn_vec,
)
from cube_symmetry import iter_next_vecs
from edge_suffix_lookup import EdgeSuffix4to12DB
from god_ida_solver import (
    _OPPOSITE_FACE,
    _TURN_FACE,
    _encode_single_corner_o1,
    _encode_single_e6_o1,
)
from rule_rewriter import FastRuleRewriter


def _conjugate_seq(setup: tuple[int, ...], core: tuple[int, ...]) -> tuple[int, ...]:
    inv_setup = tuple(UNTURN_TURN_IDS[t] for t in reversed(setup))
    return setup + core + inv_setup


def _build_perm_macros_with_distilled_seeds(rewriter: FastRuleRewriter, seeds_dict: dict[str, str]) -> list[tuple[int, ...]]:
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
    def __init__(
        self,
        subspace_dir: str = "subspace_db",
        rules_file: str = "minimal_rules.json",
        macros_file: str = "optimized_edge_macros.json",
        suffix_bin: str = "edge_suffix_4to12.bin",
        enable_suffix: bool = True,
    ):
        t0 = time.perf_counter()
        self.rewriter = FastRuleRewriter(rules_file)
        self.corner_tbl = np.load(os.path.join(subspace_dir, "corner_full_dist_table.npy"))
        e6_fn = os.path.join(subspace_dir, "edge6_dist_table.npy")
        self.edge6_tbl = np.load(e6_fn) if os.path.exists(e6_fn) else None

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

        self.suffix_db = EdgeSuffix4to12DB(suffix_bin) if (enable_suffix and os.path.exists(suffix_bin)) else None
        self.optimizer = None
        self.init_ms = (time.perf_counter() - t0) * 1000

    def attach_known_db(self, db_or_opt):
        if hasattr(db_or_opt, "db"):
            self.full_db = db_or_opt.db
        else:
            self.full_db = db_or_opt

    def _query_known_9_fast(self, state: tuple[int, ...]) -> tuple[int, ...] | None:
        if self.full_db is None:
            return None
        dist = self.full_db.lookup_distance_vec(state)
        if 0 <= dist <= 9:
            return self.full_db.solve_known_vec(state)
        return None

    def heuristic(self, vec: tuple[int, ...]) -> int:
        dc = int(self.corner_tbl[_encode_single_corner_o1(vec)])
        if self.edge6_tbl is None:
            return dc
        de_even = int(self.edge6_tbl[_encode_single_e6_o1(vec)])
        de_odd = int(self.edge6_tbl[_encode_single_e6_o1(roll_vec(vec, 16))])
        h = dc if dc >= de_even else de_even
        return h if h >= de_odd else de_odd

    def _bounded_ida_tail(self, state: tuple[int, ...], max_bound: int = 12, node_limit: int = 500) -> tuple[int, ...] | None:
        if self.full_db is None or self.edge6_tbl is None:
            return None
        h0 = self.heuristic(state)
        if h0 > max_bound:
            return None
        if h0 <= 9:
            return self._query_known_9_fast(state)

        nodes = 0
        aborted = False

        def dfs(vec: tuple[int, ...], g: int, bound: int, last_face: int, path: list[int]):
            nonlocal nodes, aborted
            rem = bound - g
            if rem <= 9:
                dist = self.full_db.lookup_distance_vec(vec)
                if 0 <= dist <= rem:
                    suf = self.full_db.solve_known_vec(vec)
                    if suf is not None:
                        return -1, tuple(path) + suf
                min_f = g + 10
                return (min_f if min_f > bound else bound + 1), None

            h = self.heuristic(vec)
            if g + h > bound:
                return g + h, None

            nodes += 1
            if nodes > node_limit:
                aborted = True
                return 999, None

            min_nxt = 999
            for tid in range(18):
                face = _TURN_FACE[tid]
                if face == last_face:
                    continue
                if last_face >= 0 and _OPPOSITE_FACE[face] == last_face and face > last_face:
                    continue
                path.append(tid)
                t_res, sol = dfs(turn_vec(vec, tid), g + 1, bound, face, path)
                if sol is not None:
                    return -1, sol
                path.pop()
                if aborted:
                    return 999, None
                if t_res < min_nxt:
                    min_nxt = t_res
            return min_nxt, None

        bound = max(10, h0)
        while bound <= max_bound and not aborted:
            nxt_b, sol = dfs(state, 0, bound, -1, [])
            if sol is not None:
                return sol
            bound = nxt_b
        return None

    def _try_suffix_finish(self, cur: tuple[int, ...]) -> tuple[int, ...] | None:
        if self.suffix_db is not None:
            soft_sol = self.suffix_db.solve_with_soft_bridge(
                cur,
                known_db_query_fn=self._query_known_9_fast,
                pdb_heuristic_fn=self.heuristic,
                max_trim=3,
            )
            if soft_sol is not None:
                return soft_sol
        return self._bounded_ida_tail(cur, max_bound=12, node_limit=500)

    def solve_all_corners_direct(self, vec: tuple[int, ...]) -> tuple[int, ...]:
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

    def solve_edge_positions_only(self, vec: tuple[int, ...], use_suffix: bool = True) -> tuple[tuple[int, ...], bool]:
        cur = vec
        path = []
        used_macros = set()
        for _ in range(20):
            if use_suffix:
                tail = self._try_suffix_finish(cur)
                if tail is not None:
                    return tuple(path) + tail, True

            bad_pos = sum(1 for i in range(12) if (cur[8 + i] >> 1) != i)
            if bad_pos == 0:
                return tuple(path), False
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

    def solve_edge_orientations_only(self, vec: tuple[int, ...], use_suffix: bool = True) -> tuple[int, ...]:
        cur = vec
        path = []
        for _ in range(12):
            if use_suffix:
                tail = self._try_suffix_finish(cur)
                if tail is not None:
                    return tuple(path) + tail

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

    def solve_raw(self, state: tuple[int, ...], use_suffix: bool = True) -> tuple[int, ...]:
        p_corners = self.solve_all_corners_direct(state)
        s1 = apply_turns_vec(state, p_corners)
        assert s1[:8] == SOLVED_VEC[:8], "角块一步复原校验失败！"

        p_epos, finished = self.solve_edge_positions_only(s1, use_suffix=use_suffix)
        if finished:
            full = self.rewriter.optimize(p_corners + p_epos)
            assert apply_turns_vec(state, full) == SOLVED_VEC
            return full

        s2 = apply_turns_vec(s1, p_epos)
        p_eori = self.solve_edge_orientations_only(s2, use_suffix=use_suffix)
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
    from cube_symmetry import KnownCubeDB
    solver = MachineCornerFirstSolver()
    solver.attach_known_db(KnownCubeDB(prefix="fin_", max_depth=10))
    print(f"极速测试就绪 (9层库深度: {solver.full_db.depth})\n", flush=True)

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

        t0 = time.perf_counter()
        raw_sol = solver.solve_raw(state, use_suffix=False)
        ms_raw = (time.perf_counter() - t0) * 1000

        t1 = time.perf_counter()
        suf_sol = solver.solve_raw(state, use_suffix=True)
        ms_suf = (time.perf_counter() - t1) * 1000

        assert apply_turns_vec(state, suf_sol) == SOLVED_VEC
        print(f"=== 随机25步打乱 #{idx}: {format_turns(tuple(seq))} ===", flush=True)
        print(f"  1. 原版炼丹构造解 ({len(raw_sol):3d} 步, {ms_raw:5.1f} ms)")
        print(f"  2. 软交汇+IDA尾盘 ({len(suf_sol):3d} 步, {ms_suf:5.1f} ms): {format_turns(suf_sol)}")
        print(f"  >>> 净削减冗余: {len(raw_sol) - len(suf_sol)} 步!\n", flush=True)

if __name__ == "__main__":
    main()
