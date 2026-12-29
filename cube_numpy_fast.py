#===cube_numpy_fast.py===
import numpy as np
from cube_core import (
    MIRROR_X_LUT,
    MIRROR_X_TURNS,
    REVERSE_TURNS,
    ROLL_LUT,
    ROLL_TURNS,
    TURN_SPARSE_LUT,
    reverse_vec,
)
from cube_codec import bind_turns, unbind_turns, unzip_vec, zip_vec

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
    return sym_src, sym_vmap, sym_grid, slot_grid

_SYM_SRC, _SYM_VMAP, _SYM_GRID, _SLOT_GRID = _init_numpy_tables()

def get_canonical_with_turns_np(base_vec: tuple[int, ...], bound_turns: int) -> tuple[int, int]:
    t_first, t_last = unbind_turns(bound_turns)
    rev_base = reverse_vec(base_vec)
    pair_arr = np.array([base_vec, rev_base], dtype=np.uint8)
    gathered = pair_arr[:, _SYM_SRC]
    all96 = _SYM_VMAP[_SYM_GRID[None, :, :], _SLOT_GRID[None, :, :], gathered].reshape(96, 20)
    candidates = np.arange(96, dtype=np.intp)
    for col in range(20):
        col_vals = all96[candidates, col]
        min_v = col_vals.min()
        candidates = candidates[col_vals == min_v]
        if len(candidates) == 1:
            break
    best_idx = int(candidates[0])
    eigen_vec = tuple(int(x) for x in all96[best_idx])
    is_rev = best_idx >= 48
    rem = best_idx % 48
    is_mir = rem >= 24
    rid = rem % 24
    f_t, l_t = t_first, t_last
    if is_rev:
        f_t, l_t = REVERSE_TURNS[l_t], REVERSE_TURNS[f_t]
    if is_mir:
        f_t, l_t = MIRROR_X_TURNS[f_t], MIRROR_X_TURNS[l_t]
    f_t, l_t = ROLL_TURNS[rid][f_t], ROLL_TURNS[rid][l_t]
    return zip_vec(eigen_vec), bind_turns(f_t, l_t)
