#===edge6_symmetric_pdb.py===
#双 6 棱对称分划
from datetime import datetime
import os
import time
import numpy as np
from cube_core import (
    REVERSE_ROLL_IDS,
    ROLL_MAPPINGS,
    ROLL_TURNS,
    SOLVED_VEC,
    TURN_SPARSE_LUT,
    UNTURN_TURN_IDS,
    apply_turns_vec,
    format_turns,
    parse_path_str,
    roll_vec,
    turn_vec,
)
from cube_numpy_fast import _SLOT_GRID, _SYM_GRID, _SYM_SRC, _SYM_VMAP
from cube_symmetry import iter_next_vecs

# 筛选出保持偶数棱组 {0, 2, 4, 6, 8, 10} 不变的 24 种空间对称下标
_EVEN_PRESERVING_SYM_IDS = []
for _sym_idx in range(48):
    _rid = _sym_idx % 24
    _e_to = ROLL_MAPPINGS[_rid][1][0]
    if _e_to[0] % 2 == 0:
        _EVEN_PRESERVING_SYM_IDS.append(_sym_idx)
_SYM24_IDX = np.array(_EVEN_PRESERVING_SYM_IDS, dtype=np.intp)
_SYM24_GRID = _SYM24_IDX[:, None]

_TURN_SRC = np.broadcast_to(np.arange(20, dtype=np.intp), (18, 20)).copy()
_TURN_MAPS = np.broadcast_to(np.arange(24, dtype=np.uint8), (18, 20, 24)).copy()
for _tid in range(18):
    for _dst, _src, _vmap in TURN_SPARSE_LUT[_tid]:
        _TURN_SRC[_tid, _dst] = _src
        _TURN_MAPS[_tid, _dst, :] = _vmap

def project_even_edges_np(vecs_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """提取偶数棱组 {0, 2, 4, 6, 8, 10} 的位置+朝向，并在24倍保组对称下求最小代表元。"""
    gathered = vecs_arr[:, _SYM_SRC]
    # 仅计算保持偶数棱组封闭的 24 种对称 -> 形状: (B, 24, 20)
    all24 = _SYM_VMAP[_SYM24_GRID[None, :, :], _SLOT_GRID[None, :, :], gathered]
    edges = all24[:, :, 8:20]
    # 屏蔽奇数棱块 (piece_id 为奇数，即 (val >> 1) & 1 == 1) 为 255
    is_odd = ((edges >> np.uint8(1)) & np.uint8(1)) == 1
    masked_edges = np.where(is_odd, np.uint8(255), edges)
    b = len(vecs_arr)
    best_mask = np.ones((b, 24), dtype=bool)
    for col in range(12):
        col_vals = np.where(best_mask, masked_edges[:, :, col], 255)
        min_vals = col_vals.min(axis=1, keepdims=True)
        best_mask &= (col_vals == min_vals)
    best_idx = best_mask.argmax(axis=1)
    row_idx = np.arange(b, dtype=np.intp)
    return all24[row_idx, best_idx], masked_edges[row_idx, best_idx]

def pack_edge6_keys(masked_edges: np.ndarray) -> np.ndarray:
    """将 12 槽位（6 个有效偶数棱块 0..23 + 6 个 255 掩码）打包为 uint64 唯一键。"""
    b = len(masked_edges)
    keys = np.zeros(b, dtype=np.uint64)
    # 仅需记录每个偶数棱块 (0,2,4,6,8,10) 所在的槽位与朝向，压缩进 36 bit
    for slot in range(12):
        val = masked_edges[:, slot].astype(np.uint64)
        code = np.where(val == 255, np.uint64(31), val)
        keys = (keys << np.uint64(5)) | code
    return keys

def build_even_edge6_pdb(save_dir: str = "subspace_db"):
    os.makedirs(save_dir, exist_ok=True)
    t_total = time.perf_counter()
    print("=== 开始构建【双6棱对称全集 PDB】(偶数棱组 {0,2,4,6,8,10}，24倍保组对称) ===")
    init_arr = np.array([SOLVED_VEC], dtype=np.uint8)
    curr_vecs, init_proj = project_even_edges_np(init_arr)
    visited_keys = pack_edge6_keys(init_proj)
    level_counts = [1]
    np.save(os.path.join(save_dir, "edge6_even_lvl_00.npy"), curr_vecs)
    for lvl in range(1, 20):
        t0 = time.perf_counter()
        num_parents = len(curr_vecs)
        if num_parents == 0:
            break
        new_keys_list, new_vecs_list = [], []
        batch_size = 32768
        for start in range(0, num_parents, batch_size):
            p_chunk = curr_vecs[start : start + batch_size]
            gathered = p_chunk[:, _TURN_SRC]
            slot_idx = np.arange(20, dtype=np.intp)[None, None, :]
            turn_idx = np.arange(18, dtype=np.intp)[None, :, None]
            exp_arr = _TURN_MAPS[turn_idx, slot_idx, gathered].reshape(-1, 20)
            c_vecs, c_proj = project_even_edges_np(exp_arr)
            c_keys = pack_edge6_keys(c_proj)
            u_keys, u_idx = np.unique(c_keys, return_index=True)
            keep = ~np.isin(u_keys, visited_keys, assume_unique=True)
            if np.any(keep):
                new_keys_list.append(u_keys[keep])
                new_vecs_list.append(c_vecs[u_idx[keep]])
        if not new_keys_list:
            print(f"Level {lvl:2d}: 新增 0 个状态 —— 6棱完整全集已彻底穷举完毕！")
            break
        u_keys, u_idx = np.unique(np.concatenate(new_keys_list), return_index=True)
        curr_vecs = np.concatenate(new_vecs_list, axis=0)[u_idx]
        visited_keys = np.unique(np.concatenate([visited_keys, u_keys]))
        level_counts.append(len(u_keys))
        np.save(os.path.join(save_dir, f"edge6_even_lvl_{lvl:02d}.npy"), curr_vecs)
        print(f"Level {lvl:2d}: 新增代表元 {len(u_keys):8d} 个 | 累计 {len(visited_keys):9d} | 耗时 {time.perf_counter()-t0:5.2f}s")
    print(f"\n>>> 6棱完整全集总结 <<<")
    print(f"  单组6棱上帝之数: {len(level_counts) - 1} 步 | 代表元总数: {sum(level_counts)} 个 | 总耗时: {time.perf_counter()-t_total:.2f}s\n")

class SymmetricEdge6Solver:
    """利用单组偶数棱6块PDB，通过 roll_vec(16) 共轭同时查询并求解偶数棱组A与奇数棱组B。"""

    def __init__(self, save_dir: str = "subspace_db"):
        self.tables: list[np.ndarray] = []
        for lvl in range(20):
            fn = os.path.join(save_dir, f"edge6_even_lvl_{lvl:02d}.npy")
            if not os.path.exists(fn):
                break
            arr = np.load(fn)
            _, proj = project_even_edges_np(arr)
            self.tables.append(np.unique(pack_edge6_keys(proj)))

    def even_group_distance(self, vec: tuple[int, ...]) -> int:
        _, proj = project_even_edges_np(np.array([vec], dtype=np.uint8))
        k = pack_edge6_keys(proj)[0]
        for lvl, tbl in enumerate(self.tables):
            idx = int(np.searchsorted(tbl, k))
            if idx < len(tbl) and tbl[idx] == k:
                return lvl
        return -1

    def odd_group_distance(self, vec: tuple[int, ...]) -> int:
        # 绕垂直轴旋转90度 (roll 16)，奇数棱组 B 精确映射为偶数棱组 A！
        conjugated = roll_vec(vec, 16)
        return self.even_group_distance(conjugated)

    def edges_12_lower_bound(self, vec: tuple[int, ...]) -> int:
        return max(self.even_group_distance(vec), self.odd_group_distance(vec))

    def solve_even_group(self, vec: tuple[int, ...]) -> tuple[int, ...]:
        dist = self.even_group_distance(vec)
        cur = vec
        path = []
        for rem in range(dist, 0, -1):
            neighbors = list(iter_next_vecs(cur))
            n_arr = np.array([item[0] for item in neighbors], dtype=np.uint8)
            _, projs = project_even_edges_np(n_arr)
            n_keys = pack_edge6_keys(projs)
            tbl = self.tables[rem - 1]
            for (_, tid), k in zip(neighbors, n_keys):
                idx = int(np.searchsorted(tbl, k))
                if idx < len(tbl) and tbl[idx] == k:
                    path.append(tid)
                    cur = turn_vec(cur, tid)
                    break
        return tuple(path)

    def solve_odd_group(self, vec: tuple[int, ...]) -> tuple[int, ...]:
        # 共轭求解：先 roll(16) -> 求偶数棱组解 -> 再用逆旋转映射回原坐标系操作！
        conjugated = roll_vec(vec, 16)
        even_sol = self.solve_even_group(conjugated)
        inv_roll_turns = ROLL_TURNS[REVERSE_ROLL_IDS[16]]
        return tuple(inv_roll_turns[t] for t in even_sol)

if __name__ == "__main__":
    if not os.path.exists("subspace_db/edge6_even_lvl_00.npy"):
        build_even_edge6_pdb()
    solver = SymmetricEdge6Solver()
    scramble = parse_path_str("FRuruRUrfRUrurFRf")
    state = apply_turns_vec(SOLVED_VEC, scramble)
    sol_a = solver.solve_even_group(state)
    sol_b = solver.solve_odd_group(state)
    # 校验偶数棱组 A 全部归位且朝向正确
    after_a = apply_turns_vec(state, sol_a)
    assert all(after_a[8 + i] == 2 * i for i in (0, 2, 4, 6, 8, 10)), "偶数棱组未完全归位！"
    # 校验奇数棱组 B 全部归位且朝向正确
    after_b = apply_turns_vec(state, sol_b)
    assert all(after_b[8 + i] == 2 * i for i in (1, 3, 5, 7, 9, 11)), "奇数棱组未完全归位！"
    print(f"测试打乱: {format_turns(scramble)}")
    print(f"  偶数6棱组最优解 ({len(sol_a)}步): {format_turns(sol_a)} -> 校验通过!")
    print(f"  共轭奇数6棱组解 ({len(sol_b)}步): {format_turns(sol_b)} -> 校验通过!")
