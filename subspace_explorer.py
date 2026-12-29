#===subspace_explorer.py===
from datetime import datetime
import os
import time
import numpy as np
from cube_core import SOLVED_VEC, TURN_Q, format_turns, turn_vec
from cube_core import TURN_SPARSE_LUT
from cube_numpy_fast import _SLOT_GRID, _SYM_GRID, _SYM_SRC, _SYM_VMAP

_TURN_SRC = np.broadcast_to(np.arange(20, dtype=np.intp), (18, 20)).copy()
_TURN_MAPS = np.broadcast_to(np.arange(24, dtype=np.uint8), (18, 20, 24)).copy()
for _tid in range(18):
    for _dst, _src, _vmap in TURN_SPARSE_LUT[_tid]:
        _TURN_SRC[_tid, _dst] = _src
        _TURN_MAPS[_tid, _dst, :] = _vmap
        
def project_vecs_np(vecs_arr: np.ndarray, mode: str) -> np.ndarray:
    """对批量 (B, 20) 状态向量按指定子空间模式投影并计算 48 倍空间对称最小代表元。"""
    # 先计算 48 种空间对称 (24旋转 x 2镜像) -> 形状: (B, 48, 20)
    gathered = vecs_arr[:, _SYM_SRC]
    all48 = _SYM_VMAP[_SYM_GRID[None, :, :], _SLOT_GRID[None, :, :], gathered]

    # 按子空间需求提取投影特征
    if mode == "corner_pos":
        proj = all48[:, :, :8] & np.uint8(7)
    elif mode == "corner_full":
        proj = all48[:, :, :8]
    elif mode == "edge_pos":
        proj = all48[:, :, 8:20] >> np.uint8(1)
    elif mode == "edge_full":
        proj = all48[:, :, 8:20]
    else:
        raise ValueError(f"Unknown projection mode: {mode}")

    b, _, cols = proj.shape
    best_mask = np.ones((b, 48), dtype=bool)
    for col in range(cols):
        col_vals = np.where(best_mask, proj[:, :, col], 255)
        min_vals = col_vals.min(axis=1, keepdims=True)
        best_mask &= (col_vals == min_vals)
    best_idx = best_mask.argmax(axis=1)
    # 返回对应的完整状态代表元 (B, 20) 以及投影特征签名 (B, cols)
    row_idx = np.arange(b, dtype=np.intp)
    return all48[row_idx, best_idx], proj[row_idx, best_idx]

def pack_proj_keys(proj_arr: np.ndarray) -> np.ndarray:
    """将投影特征矩阵 (B, cols) 打包为有序 uint64 整数键，便于毫秒级去重。"""
    b, cols = proj_arr.shape
    keys = np.zeros(b, dtype=np.uint64)
    for c in range(cols):
        keys = (keys << np.uint64(5)) | proj_arr[:, c].astype(np.uint64)
    return keys

def _expand_18_np(vecs_arr: np.ndarray) -> np.ndarray:
    """纯 NumPy 矩阵化单步扩展：将 (B, 20) 一次性转为 (B * 18, 20)，零 Python 循环。"""
    b = len(vecs_arr)
    # gathered 形状: (B, 18, 20)
    gathered = vecs_arr[:, _TURN_SRC]
    slot_idx = np.arange(20, dtype=np.intp)[None, None, :]
    turn_idx = np.arange(18, dtype=np.intp)[None, :, None]
    expanded = _TURN_MAPS[turn_idx, slot_idx, gathered]
    return expanded.reshape(b * 18, 20)

def explore_subspace(mode: str, save_dir: str = "subspace_db", max_levels: int = 20):
    os.makedirs(save_dir, exist_ok=True)
    t_total = time.perf_counter()
    print(f"============================================================")
    print(f"开始探索子空间全集: [{mode}] (48倍空间对称归一化 + 全矩阵加速)")
    print(f"============================================================")
    init_arr = np.array([SOLVED_VEC], dtype=np.uint8)
    canon_vecs, canon_proj = project_vecs_np(init_arr, mode)
    init_key = pack_proj_keys(canon_proj)
    visited_keys = init_key.copy()
    curr_vecs = canon_vecs
    level_counts = [1]
    np.save(os.path.join(save_dir, f"{mode}_lvl_00.npy"), curr_vecs)
    for lvl in range(1, max_levels + 1):
        t0 = time.perf_counter()
        num_parents = len(curr_vecs)
        if num_parents == 0:
            break
        next_canon_list = []
        next_keys_list = []
        batch_size = 32768
        for start in range(0, num_parents, batch_size):
            p_chunk = curr_vecs[start : start + batch_size]
            exp_arr = _expand_18_np(p_chunk)
            c_vecs, c_proj = project_vecs_np(exp_arr, mode)
            c_keys = pack_proj_keys(c_proj)
            u_keys, u_idx = np.unique(c_keys, return_index=True)
            next_keys_list.append(u_keys)
            next_canon_list.append(c_vecs[u_idx])
        all_keys = np.concatenate(next_keys_list)
        all_vecs = np.concatenate(next_canon_list, axis=0)
        u_keys, u_idx = np.unique(all_keys, return_index=True)
        u_vecs = all_vecs[u_idx]
        keep_mask = ~np.isin(u_keys, visited_keys, assume_unique=True)
        new_keys = u_keys[keep_mask]
        new_vecs = u_vecs[keep_mask]
        if len(new_keys) == 0:
            print(f"Level {lvl:2d}: 新增 0 个状态 —— 子空间全集已彻底穷举完毕！")
            break
        visited_keys = np.unique(np.concatenate([visited_keys, new_keys]))
        curr_vecs = new_vecs
        level_counts.append(len(new_keys))
        np.save(os.path.join(save_dir, f"{mode}_lvl_{lvl:02d}.npy"), curr_vecs)
        dt = time.perf_counter() - t0
        now_s = datetime.now().strftime("%H:%M:%S")
        print(f"[{now_s}] Level {lvl:2d}: 新增典型代表元 {len(new_keys):9d} 个 | 累计 {len(visited_keys):10d} | 耗时 {dt:6.2f}s")
    print(f"\n>>> [{mode}] 探索总结 <<<")
    print(f"  最大最短步数 (上帝之数): {len(level_counts) - 1} 步")
    print(f"  48倍对称代表元总计: {sum(level_counts)} 个")
    print(f"  各层分布: {level_counts}")
    print(f"  总耗时: {time.perf_counter() - t_total:.2f}s\n")

if __name__ == "__main__":
    # 1. 瞬间跑完：仅角块位置全集 (< 0.5秒)
    explore_subspace("corner_pos")
    # 2. 约30秒跑完：完整角块(位置+朝向)全集
    explore_subspace("corner_full")
    # 3. 约3分钟跑完：仅边块位置全集
    explore_subspace("edge_pos")
