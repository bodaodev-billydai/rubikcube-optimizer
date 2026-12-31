#===test_edge6_multi_suffix.py===
import os
import random
import time
import numpy as np
from cube_core import (
    ROLL_LUT,
    ROLL_TURNS,
    SOLVED_VEC,
    TURN_SPARSE_LUT,
    UNTURN_TURN_IDS,
    apply_turns_vec,
    format_turns,
    parse_path_str,
)
from edge6_symmetric_pdb import SymmetricEdge6Solver, encode_even_edge6_indices
from god_ida_solver import _encode_corners_batch, _encode_single_corner_o1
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
    """从经典保边纯角块公式(A-Perm 9步, 2角扭转 14步) 24旋转展开生成完备纯角宏库"""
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

class Edge6MultiCandidateSolver:
    def __init__(self, subspace_dir: str = "subspace_db", rules_file: str = "minimal_rules.json"):
        t0 = time.perf_counter()
        self.e6 = SymmetricEdge6Solver(subspace_dir)
        self.corner_tbl = np.load(os.path.join(subspace_dir, "corner_full_dist_table.npy"))
        self.rewriter = FastRuleRewriter(rules_file)
        self.corner_macros = _build_pure_corner_macros(self.rewriter)
        self.init_ms = (time.perf_counter() - t0) * 1000

    def find_multi_edge_solutions(self, state: tuple[int, ...], beam_width: int = 1500, max_cands: int = 64):
        """生成多条不同的 12 棱全归位路径，并按剩余角块 PDB 距离排序"""
        p1 = self.e6.solve_even_group(state)
        s1 = apply_turns_vec(state, p1)
        if s1[8:] == SOLVED_VEC[8:]:
            return [p1]

        tbl = self.e6.dist_table
        beam_vecs = np.array([s1], dtype=np.uint8)
        beam_lm = [18]
        beam_paths = [()]
        visited = set()
        found_paths = []

        for _ in range(16):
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

            # 收集本层所有实现 12 棱全归位的候选路径
            hits = np.nonzero(max_e == 0)[0]
            if len(hits) > 0:
                hit_vecs = all_vecs[hits]
                c_dists = self.corner_tbl[_encode_corners_batch(hit_vecs)]
                order_h = np.argsort(c_dists)
                for h_i in order_h[:max_cands].tolist():
                    orig_idx = int(hits[h_i])
                    found_paths.append(p1 + cand_paths[orig_idx])
                return found_paths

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
        return found_paths

    def finish_pure_corners(self, vec: tuple[int, ...]) -> tuple[int, ...] | None:
        """在保持 12 棱不动的前提下还原剩余角块"""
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

    def solve(self, state: tuple[int, ...], beam_width: int = 1500) -> tuple[int, ...] | None:
        edge_cands = self.find_multi_edge_solutions(state, beam_width=beam_width, max_cands=48)
        best_full = None
        for ep in edge_cands:
            s_mid = apply_turns_vec(state, ep)
            cp = self.finish_pure_corners(s_mid)
            if cp is not None:
                full = self.rewriter.optimize(ep + cp)
                if best_full is None or len(full) < len(best_full):
                    best_full = full
        return best_full

if __name__ == "__main__":
    solver = Edge6MultiCandidateSolver()
    print(f"双6棱多候选后缀分治求解器就绪 (纯角宏: {len(solver.corner_macros)} 种 | 初始化: {solver.init_ms:.1f} ms)\n", flush=True)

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
        sol = solver.solve(state, beam_width=1500)
        dt = (time.perf_counter() - t0) * 1000

        print(f"=== 随机25步打乱 #{idx}: {format_turns(tuple(seq))} ===", flush=True)
        if sol is not None:
            assert apply_turns_vec(state, sol) == SOLVED_VEC, "最终状态校验失败！"
            print(f"  >>> 双6棱多候选分治解 ({len(sol):2d} 步, 耗时 {dt:6.1f} ms): {format_turns(sol)}\n", flush=True)
        else:
            print(f"  >>> 未能完全收敛 (耗时 {dt:6.1f} ms)\n", flush=True)

