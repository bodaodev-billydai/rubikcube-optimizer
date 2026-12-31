#===joint_pdb_beam_solver.py===
import os
import random
import time
import numpy as np
from cube_core import (
    ROLL_LUT,
    SOLVED_VEC,
    TURN_SPARSE_LUT,
    apply_turns_vec,
    format_turns,
)
from god_ida_solver import _encode_corners_batch
from edge6_symmetric_pdb import encode_even_edge6_indices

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

class PureMemoryPDBBeamSolver:
    def __init__(self, subspace_dir: str = "subspace_db"):
        t0 = time.perf_counter()
        self.corner_tbl = np.load(os.path.join(subspace_dir, "corner_full_dist_table.npy"))
        self.edge6_tbl = np.load(os.path.join(subspace_dir, "edge6_dist_table.npy"))
        self.init_ms = (time.perf_counter() - t0) * 1000

    def evaluate(self, vecs_arr: np.ndarray):
        c_idx = _encode_corners_batch(vecs_arr)
        e_even_idx = encode_even_edge6_indices(vecs_arr)
        conj_vecs = ROLL16_VMAP[DIM20, vecs_arr[:, ROLL16_SRC]]
        e_odd_idx = encode_even_edge6_indices(conj_vecs)

        dc = self.corner_tbl[c_idx].astype(np.int16)
        de_even = self.edge6_tbl[e_even_idx].astype(np.int16)
        de_odd = self.edge6_tbl[e_odd_idx].astype(np.int16)

        max_h = np.maximum(dc, np.maximum(de_even, de_odd))
        sum_h = dc + de_even + de_odd
        fp = (c_idx.astype(np.uint64) << np.uint64(37)) | (e_even_idx.astype(np.uint64) << np.uint64(11)) | (e_odd_idx.astype(np.uint64) & np.uint64(2047))
        return max_h, sum_h, fp

    def solve(self, state: tuple[int, ...], beam_width: int = 2000, max_depth: int = 24) -> tuple[int, ...] | None:
        if state == SOLVED_VEC:
            return ()

        beam_vecs = np.array([state], dtype=np.uint8)
        beam_lm = [18]
        beam_paths = [()]
        visited_fp = set()

        for depth in range(1, max_depth + 1):
            cand_vecs_list = []
            cand_lm = []
            cand_paths = []

            groups = {}
            for idx, lm in enumerate(beam_lm):
                groups.setdefault(lm, []).append(idx)

            for lm, idx_list in groups.items():
                sub_vecs = beam_vecs[idx_list]
                for m in NEXT_VALID[lm]:
                    nxt = MOVE_VMAP[m][DIM20, sub_vecs[:, MOVE_SRC[m]]]
                    cand_vecs_list.append(nxt)
                    cand_lm.extend([m] * len(idx_list))
                    cand_paths.extend([beam_paths[i] + (m,) for i in idx_list])

            all_vecs = np.concatenate(cand_vecs_list, axis=0)
            max_h, sum_h, fp = self.evaluate(all_vecs)

            # 零磁盘IO判停：只要 max_h == 0，代表8角+6偶棱+6奇棱全部严格归位！
            solved_idxs = np.nonzero(max_h == 0)[0]
            if len(solved_idxs) > 0:
                return cand_paths[int(solved_idxs[0])]

            order = np.lexsort((sum_h, max_h))
            all_vecs = all_vecs[order]
            fp = fp[order]
            cand_lm = [cand_lm[i] for i in order.tolist()]
            cand_paths = [cand_paths[i] for i in order.tolist()]

            _, uniq_idx = np.unique(fp, return_index=True)
            uniq_idx.sort()

            kept = []
            for idx in uniq_idx.tolist():
                f_val = int(fp[idx])
                if f_val not in visited_fp:
                    visited_fp.add(f_val)
                    kept.append(idx)
                    if len(kept) >= beam_width:
                        break

            if not kept:
                break

            beam_vecs = all_vecs[kept]
            beam_lm = [cand_lm[i] for i in kept]
            beam_paths = [cand_paths[i] for i in kept]

        return None

def main():
    solver = PureMemoryPDBBeamSolver()
    print(f"纯内存三大 O(1) PDB 联合束搜索就绪 (初始化: {solver.init_ms:.1f} ms, 零磁盘IO)\n", flush=True)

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
        sol = solver.solve(state, beam_width=2500, max_depth=24)
        dt_ms = (time.perf_counter() - t0) * 1000

        print(f"=== 随机25步打乱 #{idx}: {format_turns(tuple(seq))} ===", flush=True)
        if sol is not None:
            assert apply_turns_vec(state, sol) == SOLVED_VEC, "求解状态校验失败！"
            print(f"  >>> 纯内存联合PDB束搜索直出解 ({len(sol):2d} 步, 耗时 {dt_ms:6.1f} ms): {format_turns(sol)}\n", flush=True)
        else:
            print(f"  >>> 未在指定束宽内命中 (耗时 {dt_ms:6.1f} ms)\n", flush=True)

if __name__ == "__main__":
    main()
