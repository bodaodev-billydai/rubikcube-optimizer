#===mine_edge_suffix_4to12.py===
import os
import gc
import time
import pickle
import struct
import numpy as np
from cube_core import (
    SOLVED_VEC, TURN_SPARSE_LUT, UNTURN_TURN_IDS,
    ROLL_LUT, MIRROR_X_LUT
)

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

MOVE_SRC = np.tile(np.arange(20, dtype=np.int8), (18, 1))
MOVE_VMAP = np.tile(np.arange(24, dtype=np.int8), (18, 20, 1))
for m in range(18):
    for dst, src, vmap in TURN_SPARSE_LUT[m]:
        MOVE_SRC[m, dst] = src
        MOVE_VMAP[m, dst, :] = vmap

DIM20 = np.arange(20, dtype=np.int64)[None, :]
SOLVED_NP = np.array(SOLVED_VEC, dtype=np.int8)[None, :]

def _build_sym48():
    sym_src = np.zeros((48, 12), dtype=np.int64)
    sym_vmap = np.zeros((48, 12, 24), dtype=np.int64)
    ms, mv = MIRROR_X_LUT
    m_src = [ms[8 + i] - 8 for i in range(12)]
    m_vmap = [mv[8 + i] for i in range(12)]
    idx = 0
    for src_idx, val_maps in ROLL_LUT:
        e_src = [src_idx[8 + i] - 8 for i in range(12)]
        e_vmap = [val_maps[8 + i] for i in range(12)]
        for d in range(12):
            sym_src[idx, d] = e_src[d]
            sym_vmap[idx, d, :] = e_vmap[d]
        idx += 1
        for d in range(12):
            sym_src[idx, d] = e_src[m_src[d]]
            for v in range(24):
                sym_vmap[idx, d, v] = m_vmap[d][e_vmap[m_src[d]][v]]
        idx += 1
    return sym_src, sym_vmap, np.arange(55, -1, -5, dtype=np.uint64)

SYM_SRC, SYM_VMAP, SHIFTS = _build_sym48()
DIM12 = np.arange(12, dtype=np.int64)[None, None, :]
SYM48_IDX = np.arange(48, dtype=np.int64)[None, :, None]

def batch_edge_keys(edges_arr: np.ndarray) -> np.ndarray:
    gathered = edges_arr[:, SYM_SRC]
    mapped = SYM_VMAP[SYM48_IDX, DIM12, gathered].astype(np.uint64)
    return np.bitwise_or.reduce(mapped << SHIFTS, axis=2).min(axis=1)

def pack_moves(moves: tuple[int, ...]) -> int:
    val = len(moves)
    for i, m in enumerate(moves):
        val |= (m << (4 + i * 5))
    return val

def invert_packed_path(packed_fwd: int, length: int) -> int:
    """直接从正向打包整数计算逆操作序列的打包整数，零 tuple 分配"""
    inv_val = length
    for i in range(length):
        m = (packed_fwd >> (4 + i * 5)) & 31
        inv_m = UNTURN_TURN_IDS[m]
        inv_val |= (inv_m << (4 + (length - 1 - i) * 5))
    return inv_val

def run_miner(
    max_depth=12, full_depth=7, max_bad_e=6, max_bad_c=4,
    seeds_per_rep=1, layer_cap=1_500_000, chunk_size=8192,
    ckpt_file="edge_suffix_ckpt.pkl", out_file="edge_suffix_4to12.bin"
):
    if os.path.exists(ckpt_file):
        print(f"[断点恢复] 正在加载 {ckpt_file} ...")
        with open(ckpt_file, "rb") as f:
            state = pickle.load(f)
        start_d = state["depth"] + 1
        edge_db = state["edge_db"]
        f_vecs = state["f_vecs"].astype(np.int8)
        f_lm = state["f_lm"]
        # 兼容旧版 tuple 路径与新版 int 打包路径
        raw_paths = state["f_paths"]
        if raw_paths and isinstance(raw_paths[0], tuple):
            f_paths = [pack_moves(p) for p in raw_paths]
        else:
            f_paths = raw_paths
        total_4to12 = state["total_4to12"]
        del state, raw_paths
        gc.collect()
        print(f"[断点恢复] 已完成第 {start_d - 1} 层 | 累计可用: {total_4to12:,} | 从第 {start_d} 层继续")
    else:
        start_d = 1
        init_k = int(batch_edge_keys(SOLVED_NP[:, 8:])[0])
        edge_db = {init_k: (0, 0, 0)}
        f_vecs = SOLVED_NP.copy()
        f_lm = [18]
        f_paths = [0]
        total_4to12 = 0

    print("-" * 88)
    print(f"{'层数':>4} | {'扩展节点数':>12} | {'本层新增':>12} | {'4~12层累计':>12} | {'下层种子':>10} | {'耗时(s)':>8}")
    print("-" * 88)

    for depth in range(start_d, max_depth + 1):
        t0 = time.time()
        expanded = new_cnt = 0
        cur_e = min(max_bad_e, 5) if (depth >= 10 and len(edge_db) > layer_cap) else max_bad_e
        cur_c = min(max_bad_c, 3) if (depth >= 10 and len(edge_db) > layer_cap) else max_bad_c
        rem = max_depth - depth
        buckets = {}
        bit_shift = 4 + (depth - 1) * 5

        groups = {}
        for idx, lm in enumerate(f_lm):
            groups.setdefault(lm, []).append(idx)

        for lm, idx_list in groups.items():
            vmoves = NEXT_VALID[lm]
            for s in range(0, len(idx_list), chunk_size):
                sub_idx = idx_list[s : s + chunk_size]
                sub_vecs = f_vecs[sub_idx]
                expanded += len(sub_idx) * len(vmoves)

                for m in vmoves:
                    nxt_vecs = MOVE_VMAP[m][DIM20, sub_vecs[:, MOVE_SRC[m]]]
                    diff = (nxt_vecs != SOLVED_NP)
                    bc_arr = diff[:, :8].sum(axis=1)
                    be_arr = diff[:, 8:].sum(axis=1)

                    if depth > full_depth:
                        mask = (be_arr <= cur_e + rem * 4) & (bc_arr <= cur_c + rem * 4)
                        if not np.any(mask):
                            continue
                        rows = np.nonzero(mask)[0]
                        nxt_vecs, bc_arr, be_arr = nxt_vecs[rows], bc_arr[rows], be_arr[rows]
                        orig_ids = [sub_idx[r] for r in rows.tolist()]
                    else:
                        orig_ids = sub_idx

                    ekeys = batch_edge_keys(nxt_vecs[:, 8:]).tolist()
                    for r_i, (ek, bc, be, oid) in enumerate(zip(ekeys, bc_arr.tolist(), be_arr.tolist(), orig_ids)):
                        npath = (f_paths[oid] & ~15) | depth | (m << bit_shift)
                        if depth <= full_depth or (be <= cur_e and bc <= cur_c):
                            old = edge_db.get(ek)
                            if old is None:
                                edge_db[ek] = (depth, invert_packed_path(npath, depth), bc)
                                new_cnt += 1
                                if depth >= 4:
                                    total_4to12 += 1
                            elif old[0] == depth and bc < old[2]:
                                edge_db[ek] = (depth, invert_packed_path(npath, depth), bc)

                        if depth < max_depth and (depth < 8 or (be <= 8 and bc <= 6)):
                            bkt = buckets.get(ek)
                            if bkt is None:
                                buckets[ek] = [(bc, nxt_vecs[r_i], m, npath)]
                            elif bc < bkt[0][0]:
                                bkt[0] = (bc, nxt_vecs[r_i], m, npath)

        del f_vecs, f_lm, f_paths
        gc.collect()

        if depth < max_depth and buckets:
            seeds = [bkt[0] for bkt in buckets.values()]
            del buckets
            gc.collect()
            if len(seeds) > layer_cap:
                seeds.sort(key=lambda x: x[0])
                seeds = seeds[:layer_cap]
            f_vecs = np.stack([x[1] for x in seeds], axis=0)
            f_lm = [x[2] for x in seeds]
            f_paths = [x[3] for x in seeds]
            del seeds
            gc.collect()
        else:
            f_vecs = np.empty((0, 20), dtype=np.int8)
            f_lm, f_paths = [], []

        print(f"{depth:>4} | {expanded:>12,} | {new_cnt:>12,} | {total_4to12:>12,} | {len(f_lm):>10,} | {time.time()-t0:>7.2f}s")

        with open(ckpt_file, "wb") as f:
            pickle.dump({
                "depth": depth, "edge_db": edge_db, "f_vecs": f_vecs,
                "f_lm": f_lm, "f_paths": f_paths, "total_4to12": total_4to12
            }, f, protocol=pickle.HIGHEST_PROTOCOL)

        if not f_lm:
            break

    exported = 0
    with open(out_file, "wb") as f:
        f.write(struct.pack("<4sI", b"EDG4", total_4to12))
        for ek, (d, pm, bc) in edge_db.items():
            if 4 <= d <= max_depth:
                f.write(struct.pack("<QQBB", ek, pm, d, bc))
                exported += 1
    print(f"完成! 导出 {out_file} ({exported:,} 条, {(8 + exported * 18) / 1048576:.2f} MB)")

if __name__ == "__main__":
    run_miner()
