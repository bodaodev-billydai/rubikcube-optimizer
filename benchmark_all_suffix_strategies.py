#===benchmark_all_suffix_strategies.py===
import os
import random
import time
import numpy as np
from cube_core import (
    REVERSE_ROLL_IDS,
    ROLL_LUT,
    ROLL_TURNS,
    SOLVED_VEC,
    TURN_SPARSE_LUT,
    UNTURN_TURN_IDS,
    apply_turns_vec,
    format_turns,
    parse_path_str,
    roll_vec,
)
from edge6_symmetric_pdb import SymmetricEdge6Solver, encode_even_edge6_indices
from edge_suffix_lookup import EdgeSuffix4to12DB
from god_ida_solver import _encode_corners_batch, _encode_single_corner_o1
from macro_constructive_solver import MachineCornerFirstSolver
from rule_rewriter import FastRuleRewriter

MOVE_FACE = tuple([i // 2 for i in range(12)] + [i for i in range(6)])
OPPOSITE_FACE = (5, 3, 4, 1, 2, 0)
NEXT_VALID = tuple(
    tuple(
        m for m in range(18)
        if last_m == 18 or (
            MOVE_FACE[m] != MOVE_FACE[last_m]
            and not (OPPOSITE_FACE[MOVE_FACE[m]] == MOVE_FACE[last_m] and MOVE_FACE[m] < MOVE_FACE[last_m])
        )
    )
    for last_m in range(19)
)

MOVE_SRC = np.tile(np.arange(20, dtype=np.intp), (18, 1))
MOVE_VMAP = np.tile(np.arange(24, dtype=np.uint8), (18, 20, 1))
for m in range(18):
    for dst, src, vmap in TURN_SPARSE_LUT[m]:
        MOVE_SRC[m, dst] = src
        MOVE_VMAP[m, dst, :] = vmap

DIM20 = np.arange(20, dtype=np.intp)[None, :]
ROLL16_SRC = np.array(ROLL_LUT[16][0], dtype=np.intp)
ROLL16_VMAP = np.array(ROLL_LUT[16][1], dtype=np.uint8)

def _build_pure_corner_macros(rewriter: FastRuleRewriter) -> list[tuple[int, ...]]:
    seeds = ["rFrB2RfrB2R2", "RUrurFR2uruRUrfU2RUrurFR2uruRUrf", "rDRdRDrdUrDRdRDrdu"]
    setups = [()] + [(t,) for t in range(18)]
    cmap: dict[tuple[int, ...], tuple[int, ...]] = {}
    for s_str in seeds:
        base = parse_path_str(s_str)
        for rid in range(24):
            rot = tuple(ROLL_TURNS[rid][t] for t in base)
            for st in setups:
                inv_st = tuple(UNTURN_TURN_IDS[t] for t in reversed(st))
                cand = rewriter.optimize(st + rot + inv_st)
                v = apply_turns_vec(SOLVED_VEC, cand)
                if v[8:] == SOLVED_VEC[8:] and v[:8] != SOLVED_VEC[:8]:
                    c_part = v[:8]
                    if c_part not in cmap or len(cand) < len(cmap[c_part]):
                        cmap[c_part] = cand
    return sorted(cmap.values(), key=len)

class UnifiedSuffixLab:
    def __init__(self, subspace_dir: str = "subspace_db", rules_file: str = "minimal_rules.json"):
        t0 = time.perf_counter()
        self.base_solver = MachineCornerFirstSolver(subspace_dir=subspace_dir, rules_file=rules_file, enable_suffix=False)
        self.e6 = SymmetricEdge6Solver(subspace_dir)
        self.corner_tbl = self.base_solver.corner_tbl
        self.rewriter = self.base_solver.rewriter
        self.corner_macros = _build_pure_corner_macros(self.rewriter)
        self.suffix_db = EdgeSuffix4to12DB("edge_suffix_4to12.bin") if os.path.exists("edge_suffix_4to12.bin") else None
        self.init_ms = (time.perf_counter() - t0) * 1000

    def _finish_pure_corners(self, vec: tuple[int, ...]) -> tuple[int, ...] | None:
        cur = vec
        path = []
        for _ in range(8):
            c_dist = int(self.corner_tbl[_encode_single_corner_o1(cur)])
            if c_dist == 0:
                return tuple(path)
            best_m = None
            best_score = (-9999, 0)
            for m in self.corner_macros:
                nxt = apply_turns_vec(cur, m)
                nd = int(self.corner_tbl[_encode_single_corner_o1(nxt)])
                gain = c_dist - nd
                if gain > 0:
                    sc = (gain * 25 - len(m), gain)
                    if sc > best_score:
                        best_score = sc
                        best_m = m
            if best_m is None:
                return None
            cur = apply_turns_vec(cur, best_m)
            path.extend(best_m)
        return tuple(path) if cur == SOLVED_VEC else None

    def _e6_beam_from_prefix(self, state: tuple[int, ...], prefix: tuple[int, ...], beam_width: int = 1200, max_cands: int = 48):
        s1 = apply_turns_vec(state, prefix)
        if s1[8:] == SOLVED_VEC[8:]:
            return [prefix]

        tbl = self.e6.dist_table
        beam_vecs = np.array([s1], dtype=np.uint8)
        beam_lm = [18]
        beam_paths = [()]
        visited = set()

        for _ in range(15):
            cand_list, cand_lm, cand_paths = [], [], []
            groups = {}
            for i, lm in enumerate(beam_lm):
                groups.setdefault(lm, []).append(i)

            for lm, idxs in groups.items():
                sub = beam_vecs[idxs]
                for m in NEXT_VALID[lm]:
                    cand_list.append(MOVE_VMAP[m][DIM20, sub[:, MOVE_SRC[m]]])
                    cand_lm.extend([m] * len(idxs))
                    cand_paths.extend([beam_paths[i] + (m,) for i in idxs])

            all_vecs = np.concatenate(cand_list, axis=0)
            e_even_idx = encode_even_edge6_indices(all_vecs)
            conj_vecs = ROLL16_VMAP[DIM20, all_vecs[:, ROLL16_SRC]]
            e_odd_idx = encode_even_edge6_indices(conj_vecs)

            d_even = tbl[e_even_idx].astype(np.int16)
            d_odd = tbl[e_odd_idx].astype(np.int16)
            max_e = np.maximum(d_even, d_odd)

            hits = np.nonzero(max_e == 0)[0]
            if len(hits) > 0:
                hit_vecs = all_vecs[hits]
                c_dists = self.corner_tbl[_encode_corners_batch(hit_vecs)]
                order_h = np.argsort(c_dists)
                return [prefix + cand_paths[int(hits[h_i])] for h_i in order_h[:max_cands].tolist()]

            score = d_even + d_odd
            order = np.lexsort((max_e, score))
            all_vecs = all_vecs[order]
            e_even_idx = e_even_idx[order]
            e_odd_idx = e_odd_idx[order]
            cand_lm = [cand_lm[i] for i in order.tolist()]
            cand_paths = [cand_paths[i] for i in order.tolist()]

            fp = (e_even_idx.astype(np.uint64) << np.uint64(26)) | e_odd_idx.astype(np.uint64)
            _, uniq = np.unique(fp, return_index=True)
            uniq.sort()

            kept = []
            for idx in uniq.tolist():
                fv = int(fp[idx])
                if fv not in visited:
                    visited.add(fv)
                    kept.append(idx)
                    if len(kept) >= beam_width:
                        break
            if not kept:
                break
            beam_vecs = all_vecs[kept]
            beam_lm = [cand_lm[i] for i in kept]
            beam_paths = [cand_paths[i] for i in kept]
        return []
    def strategy_1_baseline(self, state: tuple[int, ...]) -> tuple[int, ...]:
        return self.base_solver.solve_raw(state, use_suffix=False)

    def strategy_2_e6_multi_suffix(self, state: tuple[int, ...]) -> tuple[int, ...] | None:
        """策略2: 双6棱(偶->奇)多候选后缀 + 纯角宏收尾"""
        p1 = self.e6.solve_even_group(state)
        edge_cands = self._e6_beam_from_prefix(state, p1, beam_width=1200, max_cands=48)
        best = None
        for ep in edge_cands:
            cp = self._finish_pure_corners(apply_turns_vec(state, ep))
            if cp is not None:
                full = self.rewriter.optimize(ep + cp)
                if best is None or len(full) < len(best):
                    best = full
        return best

    def strategy_3_dual_symmetry_e6(self, state: tuple[int, ...]) -> tuple[int, ...] | None:
        """策略3: 并发尝试【先偶6棱】与【先奇6棱(roll16共轭)】双路后缀选优"""
        best = None
        # 路径 A: 先偶6棱
        p_even = self.e6.solve_even_group(state)
        # 路径 B: 先奇6棱
        p_odd = self.e6.solve_odd_group(state)
        for p_init in (p_even, p_odd):
            edge_cands = self._e6_beam_from_prefix(state, p_init, beam_width=1000, max_cands=32)
            for ep in edge_cands:
                cp = self._finish_pure_corners(apply_turns_vec(state, ep))
                if cp is not None:
                    full = self.rewriter.optimize(ep + cp)
                    if best is None or len(full) < len(best):
                        best = full
        return best

    def strategy_4_corner_e6_suffix4to12(self, state: tuple[int, ...]) -> tuple[int, ...] | None:
        """策略4: 先一步复原8角 -> 束搜索归位偶6棱(兼顾角块) -> 4~12步边后缀库一步秒杀剩余6棱"""
        if self.suffix_db is None:
            return None
        p_c = self.base_solver.solve_all_corners_direct(state)
        s1 = apply_turns_vec(state, p_c)

        tbl = self.e6.dist_table
        beam_vecs = np.array([s1], dtype=np.uint8)
        beam_lm = [18]
        beam_paths = [()]
        visited = set()

        for depth in range(1, 14):
            cand_list, cand_lm, cand_paths = [], [], []
            groups = {}
            for i, lm in enumerate(beam_lm):
                groups.setdefault(lm, []).append(i)
            for lm, idxs in groups.items():
                sub = beam_vecs[idxs]
                for m in NEXT_VALID[lm]:
                    cand_list.append(MOVE_VMAP[m][DIM20, sub[:, MOVE_SRC[m]]])
                    cand_lm.extend([m] * len(idxs))
                    cand_paths.extend([beam_paths[i] + (m,) for i in idxs])

            all_vecs = np.concatenate(cand_list, axis=0)
            c_dists = self.corner_tbl[_encode_corners_batch(all_vecs)].astype(np.int16)
            e_even_idx = encode_even_edge6_indices(all_vecs)
            d_even = tbl[e_even_idx].astype(np.int16)

            # 筛选已进入【角复原 + 偶6棱复原】的候选态，直接查 4~12步边后缀表秒杀剩余6棱！
            ready = np.nonzero((c_dists == 0) & (d_even == 0))[0]
            if len(ready) > 0:
                best_sol = None
                for r_i in ready.tolist():
                    v_tup = tuple(all_vecs[r_i].tolist())
                    hit = self.suffix_db.query(v_tup)
                    if hit is not None:
                        moves, _, bc = hit
                        if bc == 0:
                            cand_full = self.rewriter.optimize(p_c + cand_paths[r_i] + moves)
                            if best_sol is None or len(cand_full) < len(best_sol):
                                best_sol = cand_full
                if best_sol is not None:
                    return best_sol

            # 束搜索评分：同时压低角距离与偶6棱距离
            score = c_dists * 2 + d_even
            order = np.argsort(score)
            all_vecs = all_vecs[order]
            cand_lm = [cand_lm[i] for i in order.tolist()]
            cand_paths = [cand_paths[i] for i in order.tolist()]

            kept = []
            for idx in range(len(all_vecs)):
                bv = all_vecs[idx].tobytes()
                if bv not in visited:
                    visited.add(bv)
                    kept.append(idx)
                    if len(kept) >= 1500:
                        break
            if not kept:
                break
            beam_vecs = all_vecs[kept]
            beam_lm = [cand_lm[i] for i in kept]
            beam_paths = [cand_paths[i] for i in kept]
        return None

def main():
    lab = UnifiedSuffixLab()
    print(f"全策略后缀实验室就绪 (纯角宏: {len(lab.corner_macros)} 种 | 初始化: {lab.init_ms:.1f} ms)\n", flush=True)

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

        print(f"=== 随机25步打乱 #{idx}: {format_turns(tuple(seq))} ===", flush=True)
        strategies = [
            ("策略1 [原版炼丹构造基准]", lab.strategy_1_baseline),
            ("策略2 [偶6棱多候选+纯角宏]", lab.strategy_2_e6_multi_suffix),
            ("策略3 [双6棱对称并发+纯角宏]", lab.strategy_3_dual_symmetry_e6),
            ("策略4 [先角+保角6棱+4~12后缀]", lab.strategy_4_corner_e6_suffix4to12),
        ]

        best_overall = None
        for name, fn in strategies:
            t0 = time.perf_counter()
            sol = fn(state)
            dt = (time.perf_counter() - t0) * 1000
            if sol is not None:
                assert apply_turns_vec(state, sol) == SOLVED_VEC, f"{name} 状态校验失败！"
                print(f"  {name:<26}: {len(sol):3d} 步 ({dt:6.1f} ms) | {format_turns(sol)}", flush=True)
                if best_overall is None or len(sol) < len(best_overall):
                    best_overall = sol
            else:
                print(f"  {name:<26}: 未命中 ({dt:6.1f} ms)", flush=True)
        print(f"  >>> 本轮全局最优解: {len(best_overall)} 步\n", flush=True)

if __name__ == "__main__":
    main()
