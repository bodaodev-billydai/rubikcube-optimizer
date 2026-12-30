#===edge6_symmetric_pdb.py===
#双 6 棱对称分划
import os
import time
import numpy as np
from cube_core import (
    REVERSE_ROLL_IDS,
    ROLL_TURNS,
    SOLVED_VEC,
    TURN_SPARSE_LUT,
    apply_turns_vec,
    format_turns,
    parse_path_str,
    roll_vec,
    turn_vec,
)
from cube_symmetry import iter_next_vecs
TOTAL_STATES = 42_577_920
_TURN_SRC = np.broadcast_to(np.arange(20, dtype=np.intp), (18, 20)).copy()
_TURN_MAPS = np.broadcast_to(np.arange(24, dtype=np.uint8), (18, 20, 24)).copy()
for _tid in range(18):
    for _dst, _src, _vmap in TURN_SPARSE_LUT[_tid]:
        _TURN_SRC[_tid, _dst] = _src
        _TURN_MAPS[_tid, _dst, :] = _vmap
def encode_even_edge6_indices(vecs_arr: np.ndarray) -> np.ndarray:
    """将批量 (B, 20) 向量无碰撞双射编码为 0 ~ 42,577,919 的连续整数下标。"""
    b = len(vecs_arr)
    edges = vecs_arr[:, 8:20]
    piece_ids = edges >> np.uint8(1)
    ori_vals = edges & np.uint8(1)
    row_arange = np.arange(b, dtype=np.intp)
    slots = np.empty((b, 6), dtype=np.int64)
    ori_bits = np.zeros(b, dtype=np.int64)
    for k, target_piece in enumerate((0, 2, 4, 6, 8, 10)):
        s = (piece_ids == target_piece).argmax(axis=1)
        slots[:, k] = s
        ori_bits = (ori_bits << 1) | ori_vals[row_arange, s].astype(np.int64)
    # 变基阶乘编码 (12 * 11 * 10 * 9 * 8 * 7 = 665,280)
    perm_idx = np.zeros(b, dtype=np.int64)
    bases = (12, 11, 10, 9, 8, 7)
    for k in range(6):
        s_k = slots[:, k]
        # 统计前面已占用了多少个比 s_k 小的槽位
        less_cnt = np.zeros(b, dtype=np.int64)
        for j in range(k):
            less_cnt += (slots[:, j] < s_k)
        digit = s_k - less_cnt
        perm_idx = perm_idx * bases[k] + digit
    return (perm_idx << 6) | ori_bits
def build_even_edge6_pdb(save_dir: str = "subspace_db"):
    os.makedirs(save_dir, exist_ok=True)
    t_total = time.perf_counter()
    print("=== 开始构建【双6棱全集查表 PDB】(40.6MB 零碰撞O(1)数组映射，预计约40秒) ===")
    dist_table = np.full(TOTAL_STATES, 255, dtype=np.uint8)
    curr_vecs = np.array([SOLVED_VEC], dtype=np.uint8)
    init_idx = int(encode_even_edge6_indices(curr_vecs)[0])
    dist_table[init_idx] = 0
    level_counts = [1]
    slot_idx = np.arange(20, dtype=np.intp)[None, None, :]
    turn_idx = np.arange(18, dtype=np.intp)[None, :, None]
    for lvl in range(1, 15):
        t0 = time.perf_counter()
        num_parents = len(curr_vecs)
        if num_parents == 0:
            break
        next_vecs_list = []
        batch_size = 4096
        for start in range(0, num_parents, batch_size):
            p_chunk = curr_vecs[start : start + batch_size]
            gathered = p_chunk[:, _TURN_SRC]
            exp_arr = _TURN_MAPS[turn_idx, slot_idx, gathered].reshape(-1, 20)
            idxs = encode_even_edge6_indices(exp_arr)
            # O(1) 原地数组判重与标记，零二分查找、零内存膨胀！
            unvisited_mask = (dist_table[idxs] == 255)
            if np.any(unvisited_mask):
                cand_idxs = idxs[unvisited_mask]
                cand_vecs = exp_arr[unvisited_mask]
                # 批内去重后写入距离表
                u_idxs, first_pos = np.unique(cand_idxs, return_index=True)
                dist_table[u_idxs] = lvl
                next_vecs_list.append(cand_vecs[first_pos])
        if not next_vecs_list:
            print(f"Level {lvl:2d}: 新增 0 个状态 —— 6棱完整全集已彻底穷举完毕！")
            break
        curr_vecs = np.concatenate(next_vecs_list, axis=0)
        level_counts.append(len(curr_vecs))
        print(f"Level {lvl:2d}: 新增状态 {len(curr_vecs):9d} 个 | 累计 {sum(level_counts):10d} | 耗时 {time.perf_counter()-t0:5.2f}s")
    out_fn = os.path.join(save_dir, "edge6_dist_table.npy")
    np.save(out_fn, dist_table)
    print(f"\n>>> 6棱完整全集总结 <<<")
    print(f"  单组6棱上帝之数: {len(level_counts) - 1} 步 | 覆盖状态总数: {sum(level_counts)} / {TOTAL_STATES} | 总耗时: {time.perf_counter()-t_total:.2f}s\n")
class SymmetricEdge6Solver:
    def __init__(self, save_dir: str = "subspace_db"):
        fn = os.path.join(save_dir, "edge6_dist_table.npy")
        if not os.path.exists(fn):
            raise FileNotFoundError(f"未找到 {fn}，请先运行 build_even_edge6_pdb() 生成。")
        self.dist_table = np.load(fn)
    def even_group_distance(self, vec: tuple[int, ...]) -> int:
        idx = int(encode_even_edge6_indices(np.array([vec], dtype=np.uint8))[0])
        return int(self.dist_table[idx])
    def odd_group_distance(self, vec: tuple[int, ...]) -> int:
        conjugated = roll_vec(vec, 16)
        return self.even_group_distance(conjugated)
    def edges_12_lower_bound(self, vec: tuple[int, ...]) -> int:
        return max(self.even_group_distance(vec), self.odd_group_distance(vec))
    def solve_even_group(self, vec: tuple[int, ...]) -> tuple[int, ...]:
        cur = vec
        path = []
        for _ in range(15):
            cur_dist = self.even_group_distance(cur)
            if cur_dist == 0:
                return tuple(path)
            neighbors = list(iter_next_vecs(cur))
            n_arr = np.array([item[0] for item in neighbors], dtype=np.uint8)
            n_idxs = encode_even_edge6_indices(n_arr)
            n_dists = self.dist_table[n_idxs]
            for (_, tid), d in zip(neighbors, n_dists):
                if int(d) == cur_dist - 1:
                    path.append(tid)
                    cur = turn_vec(cur, tid)
                    break
        return tuple(path)
    def solve_odd_group(self, vec: tuple[int, ...]) -> tuple[int, ...]:
        conjugated = roll_vec(vec, 16)
        even_sol = self.solve_even_group(conjugated)
        inv_roll_turns = ROLL_TURNS[REVERSE_ROLL_IDS[16]]
        return tuple(inv_roll_turns[t] for t in even_sol)
if __name__ == "__main__":
    table_path = os.path.join("subspace_db", "edge6_dist_table.npy")
    if not os.path.exists(table_path):
        build_even_edge6_pdb()
    t_load = time.perf_counter()
    solver = SymmetricEdge6Solver()
    print(f"加载 40.6MB 6棱O(1)模式数据库完成 (耗时: {(time.perf_counter() - t_load)*1000:.2f} ms)")
    scramble = parse_path_str("FRuruRUrfRUrurFRf")
    state = apply_turns_vec(SOLVED_VEC, scramble)
    sol_a = solver.solve_even_group(state)
    sol_b = solver.solve_odd_group(state)
    after_a = apply_turns_vec(state, sol_a)
    assert all(after_a[8 + i] == 2 * i for i in (0, 2, 4, 6, 8, 10)), "偶数棱组未完全归位！"
    after_b = apply_turns_vec(state, sol_b)
    assert all(after_b[8 + i] == 2 * i for i in (1, 3, 5, 7, 9, 11)), "奇数棱组未完全归位！"
    print(f"测试打乱: {format_turns(scramble)}")
    print(f"  偶数6棱组上帝最优解 ({len(sol_a)}步): {format_turns(sol_a)} -> 校验通过!")
    print(f"  共轭奇数6棱组最优解 ({len(sol_b)}步): {format_turns(sol_b)} -> 校验通过!")
