#===cube_numpy_fast.py===
import numpy as np
from cube_core import (
    MIRROR_X_LUT,
    MIRROR_X_TURNS,
    REVERSE_TURNS,
    ROLL_LUT,
    ROLL_TURNS,
    reverse_vec,
)
from cube_codec import bind_turns, unbind_turns, zip_vec

def _init_numpy_tables():
    sym_src = np.zeros((48, 20), dtype=np.intp)
    sym_vmap = np.zeros((48, 20, 24), dtype=np.uint8)
    m_src, m_vmaps = MIRROR_X_LUT
    for rid in range(24):
        r_src, r_vmaps = ROLL_LUT[rid]
        for d in range(20):
            sym_src[rid, d] = r_src[d]
            sym_vmap[rid, d, :] = r_vmaps[d]
            orig_slot = r_src[d]
            sym_src[24 + rid, d] = m_src[orig_slot]
            for v in range(24):
                sym_vmap[24 + rid, d, v] = r_vmaps[d][m_vmaps[orig_slot][v]]
    sym_grid = np.arange(48, dtype=np.intp)[:, None]
    slot_grid = np.arange(20, dtype=np.intp)[None, :]
    # 预计算 96 种对称组合对应的首尾操作重映射表: (96, 18, 18)
    first_map = np.zeros((96, 18, 18), dtype=np.uint8)
    last_map = np.zeros((96, 18, 18), dtype=np.uint8)
    for idx in range(96):
        is_rev = idx >= 48
        rem = idx % 48
        is_mir = rem >= 24
        rid = rem % 24
        for f0 in range(18):
            for l0 in range(18):
                ft, lt = f0, l0
                if is_rev:
                    ft, lt = REVERSE_TURNS[lt], REVERSE_TURNS[ft]
                if is_mir:
                    ft, lt = MIRROR_X_TURNS[ft], MIRROR_X_TURNS[lt]
                first_map[idx, f0, l0] = ROLL_TURNS[rid][ft]
                last_map[idx, f0, l0] = ROLL_TURNS[rid][lt]
    return sym_src, sym_vmap, sym_grid, slot_grid, first_map, last_map

_SYM_SRC, _SYM_VMAP, _SYM_GRID, _SLOT_GRID, _FIRST_MAP, _LAST_MAP = _init_numpy_tables()

def batch_canonical_with_turns_np(vecs: list[tuple[int, ...]], first_turns: list[int], last_turns: list[int]) -> list[tuple[int, int]]:
    """批量对 B 个状态同时做 96 倍对称归一化与首尾操作重映射。"""
    b = len(vecs)
    if b == 0:
        return []
    rev_vecs = [reverse_vec(v) for v in vecs]
    # 形状: (B, 2, 20)
    pair_arr = np.empty((b, 2, 20), dtype=np.uint8)
    pair_arr[:, 0, :] = vecs
    pair_arr[:, 1, :] = rev_vecs
    # gathered 形状: (B, 2, 48, 20)
    gathered = pair_arr[:, :, _SYM_SRC]
    # all96 形状: (B, 96, 20)
    all96 = _SYM_VMAP[_SYM_GRID[None, None, :, :], _SLOT_GRID[None, None, :, :], gathered].reshape(b, 96, 20)
    # 向量化字典序最小索引查找（无 Python 逐条循环）
    best_mask = np.ones((b, 96), dtype=bool)
    for col in range(20):
        col_vals = np.where(best_mask, all96[:, :, col], 255)
        min_vals = col_vals.min(axis=1, keepdims=True)
        best_mask &= (col_vals == min_vals)
    best_idx = best_mask.argmax(axis=1)
    row_arange = np.arange(b, dtype=np.intp)
    best_vecs = all96[row_arange, best_idx]
    f_arr = np.asarray(first_turns, dtype=np.intp)
    l_arr = np.asarray(last_turns, dtype=np.intp)
    mapped_f = _FIRST_MAP[best_idx, f_arr, l_arr]
    mapped_l = _LAST_MAP[best_idx, f_arr, l_arr]
    results = []
    for i in range(b):
        z = zip_vec(tuple(int(x) for x in best_vecs[i]))
        t = bind_turns(int(mapped_f[i]), int(mapped_l[i]))
        results.append((z, t))
    return results

def batch_canonical_keys_np(vecs: list[tuple[int, ...]]) -> list[int]:
    b = len(vecs)
    if b == 0:
        return []
    rev_vecs = [reverse_vec(v) for v in vecs]
    pair_arr = np.empty((b, 2, 20), dtype=np.uint8)
    pair_arr[:, 0, :] = vecs
    pair_arr[:, 1, :] = rev_vecs
    gathered = pair_arr[:, :, _SYM_SRC]
    all96 = _SYM_VMAP[_SYM_GRID[None, None, :, :], _SLOT_GRID[None, None, :, :], gathered].reshape(b, 96, 20)
    best_mask = np.ones((b, 96), dtype=bool)
    for col in range(20):
        col_vals = np.where(best_mask, all96[:, :, col], 255)
        min_vals = col_vals.min(axis=1, keepdims=True)
        best_mask &= (col_vals == min_vals)
    best_idx = best_mask.argmax(axis=1)
    best_vecs = all96[np.arange(b, dtype=np.intp), best_idx]
    return [zip_vec(tuple(int(x) for x in best_vecs[i])) for i in range(b)]
