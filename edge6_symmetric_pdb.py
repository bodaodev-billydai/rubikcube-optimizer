#===edge6_symmetric_pdb.py===
#双 6 棱对称分划
import os
import time
import numpy as np
from cube_core import (
    REVERSE_ROLL_IDS,
    ROLL_MAPPINGS,
    ROLL_TURNS,
    SOLVED_VEC,
    TURN_SPARSE_LUT,
    apply_turns_vec,
    format_turns,
    parse_path_str,
    roll_vec,
    turn_vec,
)
from cube_numpy_fast import _SLOT_GRID, _SYM_GRID, _SYM_SRC, _SYM_VMAP
from cube_symmetry import iter_next_vecs
_EVEN_PRESERVING_SYM_IDS = []
for _rid in range(24):
    _e_to = ROLL_MAPPINGS[_rid][1][0]
    if all(_e_to[i] % 2 == 0 for i in (0, 2, 4, 6, 8, 10)):
        _EVEN_PRESERVING_SYM_IDS.append(_rid)
_SYM24_IDX = np.array(_EVEN_PRESERVING_SYM_IDS, dtype=np.intp)
_SYM24_GRID = _SYM24_IDX[:, None]
_SYM24_SRC = _SYM_SRC[_SYM24_IDX]
_TURN_SRC = np.broadcast_to(np.arange(20, dtype=np.intp), (18, 20)).copy()
_TURN_MAPS = np.broadcast_to(np.arange(24, dtype=np.uint8), (18, 20, 24)).copy()
for _tid in range(18):
    for _dst, _src, _vmap in TURN_SPARSE_LUT[_tid]:
        _TURN_SRC[_tid, _dst] = _src
        _TURN_MAPS[_tid, _dst, :] = _vmap
def canonical_edge6_keys_np(vecs_arr: np.ndarray) -> np.ndarray:
    b = len(vecs_arr)
    num_sym = len(_EVEN_PRESERVING_SYM_IDS)
    gathered = vecs_arr[:, _SYM24_SRC]
    all_sym = _SYM_VMAP[_SYM24_GRID[None, :, :], _SLOT_GRID[None, :, :], gathered]
    edges_sym = all_sym[:, :, 8:20].reshape(b * num_sym, 12)
    piece_ids = edges_sym >> np.uint8(1)
    ori_vals = edges_sym & np.uint8(1)
    keys_sym = np.zeros(b * num_sym, dtype=np.uint64)
    row_arange = np.arange(b * num_sym, dtype=np.intp)
    for target_piece in (0, 2, 4, 6, 8, 10):
        slot_idx = (piece_ids == target_piece).argmax(axis=1).astype(np.uint64)
        ori = ori_vals[row_arange, slot_idx].astype(np.uint64)
        code = (slot_idx << np.uint64(1)) | ori
        keys_sym = (keys_sym << np.uint64(5)) | code
    return keys_sym.reshape(b, num_sym).min(axis=1)
def build_even_edge6_pdb(save_dir: str = "subspace_db"):
    os.makedirs(save_dir, exist_ok=True)
    t_total = time.perf_counter()
    print("=== 开始构建【双6棱对称全集 PDB】(严格规范30-bit键 + 物理状态保真) ===")
    curr_vecs = np.array([SOLVED_VEC], dtype=np.uint8)
    visited_keys = canonical_edge6_keys_np(curr_vecs)
    level_counts = [1]
    save_dict = {"lvl_00": visited_keys}
    for lvl in range(1, 20):
        t0 = time.perf_counter()
        num_parents = len(curr_vecs)
        if num_parents == 0:
            break
        new_keys_list, new_vecs_list = [], []
        batch_size = 2048
        for start in range(0, num_parents, batch_size):
            p_chunk = curr_vecs[start : start + batch_size]
            gathered = p_chunk[:, _TURN_SRC]
            slot_idx = np.arange(20, dtype=np.intp)[None, None, :]
            turn_idx = np.arange(18, dtype=np.intp)[None, :, None]
            exp_arr = _TURN_MAPS[turn_idx, slot_idx, gathered].reshape(-1, 20)
            c_keys = canonical_edge6_keys_np(exp_arr)
            u_keys, u_idx = np.unique(c_keys, return_index=True)
            keep = ~np.isin(u_keys, visited_keys, assume_unique=True)
            if np.any(keep):
                new_keys_list.append(u_keys[keep])
                new_vecs_list.append(exp_arr[u_idx[keep]])
        if not new_keys_list:
            print(f"Level {lvl:2d}: 新增 0 个状态 —— 6棱完整全集已彻底穷举完毕！")
            break
        u_keys, u_idx = np.unique(np.concatenate(new_keys_list), return_index=True)
        curr_vecs = np.concatenate(new_vecs_list, axis=0)[u_idx]
        visited_keys = np.unique(np.concatenate([visited_keys, u_keys]))
        level_counts.append(len(u_keys))
        save_dict[f"lvl_{lvl:02d}"] = u_keys
        print(f"Level {lvl:2d}: 新增代表元 {len(u_keys):8d} 个 | 累计 {len(visited_keys):9d} | 耗时 {time.perf_counter()-t0:5.2f}s")
    cache_fn = os.path.join(save_dir, "edge6_even_keys_cache.npz")
    np.savez(cache_fn, **save_dict)
    print(f"\n>>> 6棱完整全集总结 <<<")
    print(f"  单组6棱上帝之数: {len(level_counts) - 1} 步 | 代表元总数: {sum(level_counts)} 个 | 总耗时: {time.perf_counter()-t_total:.2f}s\n")
class SymmetricEdge6Solver:
    def __init__(self, save_dir: str = "subspace_db"):
        self.tables: list[np.ndarray] = []
        cache_fn = os.path.join(save_dir, "edge6_even_keys_cache.npz")
        if not os.path.exists(cache_fn):
            raise FileNotFoundError(f"未找到缓存文件 {cache_fn}，请先调用 build_even_edge6_pdb() 生成。")
        with np.load(cache_fn) as data:
            for lvl in range(20):
                k_name = f"lvl_{lvl:02d}"
                if k_name in data:
                    self.tables.append(data[k_name])
                else:
                    break
    def even_group_distance(self, vec: tuple[int, ...]) -> int:
        k = canonical_edge6_keys_np(np.array([vec], dtype=np.uint8))[0]
        for lvl, tbl in enumerate(self.tables):
            idx = int(np.searchsorted(tbl, k))
            if idx < len(tbl) and tbl[idx] == k:
                return lvl
        return -1
    def odd_group_distance(self, vec: tuple[int, ...]) -> int:
        conjugated = roll_vec(vec, 16)
        return self.even_group_distance(conjugated)
    def edges_12_lower_bound(self, vec: tuple[int, ...]) -> int:
        return max(self.even_group_distance(vec), self.odd_group_distance(vec))
    def solve_even_group(self, vec: tuple[int, ...]) -> tuple[int, ...]:
        cur = vec
        path = []
        visited_states = {bytes(cur)}
        for _ in range(25):
            cur_dist = self.even_group_distance(cur)
            if cur_dist == 0:
                return tuple(path)
            if cur_dist < 0:
                raise RuntimeError("状态未命中偶数6棱PDB表！")
            # 1. 优先尝试直接走 1 步使查表距离严格下降
            neighbors = list(iter_next_vecs(cur))
            n_arr = np.array([item[0] for item in neighbors], dtype=np.uint8)
            n_keys = canonical_edge6_keys_np(n_arr)
            best_step = None
            best_d = cur_dist
            for (nxt, tid), k in zip(neighbors, n_keys):
                if bytes(nxt) in visited_states:
                    continue
                d_nxt = -1
                for lvl in range(cur_dist):
                    tbl = self.tables[lvl]
                    idx = int(np.searchsorted(tbl, k))
                    if idx < len(tbl) and tbl[idx] == k:
                        d_nxt = lvl
                        break
                if 0 <= d_nxt < best_d:
                    best_d = d_nxt
                    best_step = (nxt, (tid,))
            if best_step is not None:
                cur, steps = best_step
                visited_states.add(bytes(cur))
                path.extend(steps)
                continue
            # 2. 若遇到共轭对称分支 1 步落差，展开 2 步局部邻域寻找严格降阶出口
            found_2step = False
            for nxt1, tid1 in neighbors:
                n2_list = list(iter_next_vecs(nxt1, tid1))
                n2_arr = np.array([item[0] for item in n2_list], dtype=np.uint8)
                n2_keys = canonical_edge6_keys_np(n2_arr)
                for (nxt2, tid2), k2 in zip(n2_list, n2_keys):
                    if bytes(nxt2) in visited_states:
                        continue
                    for lvl in range(cur_dist):
                        tbl = self.tables[lvl]
                        idx = int(np.searchsorted(tbl, k2))
                        if idx < len(tbl) and tbl[idx] == k2:
                            cur = nxt2
                            visited_states.add(bytes(cur))
                            path.extend((tid1, tid2))
                            found_2step = True
                            break
                    if found_2step:
                        break
                if found_2step:
                    break
            if not found_2step:
                raise RuntimeError(f"在距离 {cur_dist} 处局部2步仍未找到降阶出口！")
        return tuple(path)
    def solve_odd_group(self, vec: tuple[int, ...]) -> tuple[int, ...]:
        conjugated = roll_vec(vec, 16)
        even_sol = self.solve_even_group(conjugated)
        inv_roll_turns = ROLL_TURNS[REVERSE_ROLL_IDS[16]]
        return tuple(inv_roll_turns[t] for t in even_sol)
if __name__ == "__main__":
    cache_path = os.path.join("subspace_db", "edge6_even_keys_cache.npz")
    if not os.path.exists(cache_path):
        build_even_edge6_pdb()
    t_load = time.perf_counter()
    solver = SymmetricEdge6Solver()
    load_ms = (time.perf_counter() - t_load) * 1000
    print(f"加载双6棱对称PDB完成 (共 {len(solver.tables)} 层 | 耗时: {load_ms:.2f} ms)")
    scramble = parse_path_str("FRuruRUrfRUrurFRf")
    state = apply_turns_vec(SOLVED_VEC, scramble)
    sol_a = solver.solve_even_group(state)
    sol_b = solver.solve_odd_group(state)
    after_a = apply_turns_vec(state, sol_a)
    assert all(after_a[8 + i] == 2 * i for i in (0, 2, 4, 6, 8, 10)), "偶数棱组未完全归位！"
    after_b = apply_turns_vec(state, sol_b)
    assert all(after_b[8 + i] == 2 * i for i in (1, 3, 5, 7, 9, 11)), "奇数棱组未完全归位！"
    print(f"测试打乱: {format_turns(scramble)}")
    print(f"  偶数6棱组最优解 ({len(sol_a)}步): {format_turns(sol_a)} -> 校验通过!")
    print(f"  共轭奇数6棱组解 ({len(sol_b)}步): {format_turns(sol_b)} -> 校验通过!")
