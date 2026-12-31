#===god_ida_solver.py===
#===god_ida_solver.py===
import os
import random
import time
import numpy as np
from cube_core import (
    SOLVED_VEC,
    apply_turns_vec,
    format_turns,
    parse_path_str,
    roll_vec,
    turn_vec,
)
from cube_numpy_fast import _SLOT_GRID, _SYM_GRID, _SYM_SRC, _SYM_VMAP
from cube_symmetry import KnownCubeDB
_TURN_FACE = [(tid // 2) if tid < 12 else (tid - 12) for tid in range(18)]
_OPPOSITE_FACE = {0: 5, 5: 0, 1: 3, 3: 1, 2: 4, 4: 2}
_FACT8 = (5040, 720, 120, 24, 6, 2, 1, 0)
_E6_BASES = (12, 11, 10, 9, 8, 7)
def _encode_corners_batch(vecs_arr: np.ndarray) -> np.ndarray:
    b = len(vecs_arr)
    c_pos = (vecs_arr[:, :8] & np.uint8(7)).astype(np.int64)
    c_ori = (vecs_arr[:, :8] >> np.uint8(3)).astype(np.int64)
    perm_idx = np.zeros(b, dtype=np.int64)
    for k in range(7):
        pk = c_pos[:, k]
        less = np.zeros(b, dtype=np.int64)
        for j in range(k):
            less += (c_pos[:, j] < pk)
        perm_idx += (pk - less) * _FACT8[k]
    ori_idx = np.zeros(b, dtype=np.int64)
    for k in range(7):
        ori_idx = ori_idx * 3 + c_ori[:, k]
    return perm_idx * 2187 + ori_idx
def _encode_single_corner_o1(vec: tuple[int, ...]) -> int:
    perm_idx = 0
    for k in range(7):
        pk = vec[k] & 7
        less = 0
        for j in range(k):
            if (vec[j] & 7) < pk:
                less += 1
        perm_idx += (pk - less) * _FACT8[k]
    ori_idx = 0
    for k in range(7):
        ori_idx = ori_idx * 3 + (vec[k] >> 3)
    return perm_idx * 2187 + ori_idx
def _encode_single_e6_o1(vec: tuple[int, ...]) -> int:
    slots = [0] * 6
    ori_bits = 0
    for idx in range(12):
        val = vec[8 + idx]
        p = val >> 1
        if (p & 1) == 0:
            k = p >> 1
            slots[k] = idx
            ori_bits |= ((val & 1) << (5 - k))
    perm_idx = 0
    for k in range(6):
        sk = slots[k]
        less = 0
        for j in range(k):
            if slots[j] < sk:
                less += 1
        perm_idx = perm_idx * _E6_BASES[k] + (sk - less)
    return (perm_idx << 6) | ori_bits
class GodAlgorithmIDASolver:
    """结合角块84MB O(1)全集 + 双6棱40.6MB O(1)全集 + 8层全状态终端快照的 IDA* 全局上帝最短解求解器。"""
    def __init__(self, subspace_dir: str = "subspace_db", db_prefix: str = "fin_", terminal_depth: int = 8):
        t0 = time.perf_counter()
        self.terminal_depth = terminal_depth
        self.full_db = KnownCubeDB(prefix=db_prefix, max_depth=terminal_depth + 1)
        e6_fn = os.path.join(subspace_dir, "edge6_dist_table.npy")
        if not os.path.exists(e6_fn):
            raise FileNotFoundError(f"未找到 {e6_fn}，请先运行 python edge6_symmetric_pdb.py 生成。")
        self.edge6_table = np.load(e6_fn)
        self.corner_tables = self._load_corner_full_tables(subspace_dir)
        self.nodes_expanded = 0
        self.init_ms = (time.perf_counter() - t0) * 1000
    def _load_corner_full_tables(self, subspace_dir: str) -> np.ndarray:
        out_fn = os.path.join(subspace_dir, "corner_full_dist_table.npy")
        if os.path.exists(out_fn):
            return np.load(out_fn)
        print("首次运行：正在将 corner_full 展开为 84MB O(1) 零碰撞查询表 (约需 15 秒)...")
        tbl = np.full(88_179_840, 255, dtype=np.uint8)
        for lvl in range(12):
            fn = os.path.join(subspace_dir, f"corner_full_lvl_{lvl:02d}.npy")
            if not os.path.exists(fn):
                raise FileNotFoundError(f"未找到 {fn}，请先运行 python subspace_explorer.py 生成。")
            arr = np.load(fn)
            for s in range(0, len(arr), 8192):
                chunk = arr[s : s + 8192]
                gathered = chunk[:, _SYM_SRC]
                all48 = _SYM_VMAP[_SYM_GRID[None, :, :], _SLOT_GRID[None, :, :], gathered].reshape(-1, 20)
                tbl[_encode_corners_batch(all48)] = lvl
        np.save(out_fn, tbl)
        return tbl
    def heuristic(self, vec: tuple[int, ...]) -> int:
        dc = int(self.corner_tables[_encode_single_corner_o1(vec)])
        de_even = int(self.edge6_table[_encode_single_e6_o1(vec)])
        de_odd = int(self.edge6_table[_encode_single_e6_o1(roll_vec(vec, 16))])
        h = dc if dc >= de_even else de_even
        return h if h >= de_odd else de_odd
    def _dfs(self, vec: tuple[int, ...], g: int, bound: int, last_face: int, path: list[int]) -> tuple[int, tuple[int, ...] | None]:
        rem = bound - g
        if rem <= self.terminal_depth:
            dist = self.full_db.lookup_distance_vec(vec)
            if 0 <= dist <= rem:
                suffix = self.full_db.solve_known_vec(vec)
                if suffix is not None:
                    return -1, tuple(path) + suffix
            min_f = g + self.terminal_depth + 1
            return (min_f if min_f > bound else bound + 1), None
        h = self.heuristic(vec)
        f = g + h
        if f > bound:
            return f, None
        self.nodes_expanded += 1
        min_next_bound = 999
        for tid in range(18):
            face = _TURN_FACE[tid]
            if face == last_face:
                continue
            if last_face >= 0 and _OPPOSITE_FACE[face] == last_face and face > last_face:
                continue
            nxt = turn_vec(vec, tid)
            path.append(tid)
            t_res, sol = self._dfs(nxt, g + 1, bound, face, path)
            if sol is not None:
                return -1, sol
            path.pop()
            if t_res < min_next_bound:
                min_next_bound = t_res
        return min_next_bound, None
    def solve_optimal(self, state: tuple[int, ...], max_bound: int = 20) -> tuple[int, ...] | None:
        if state == SOLVED_VEC:
            return ()
        direct_d = self.full_db.lookup_distance_vec(state)
        if 0 <= direct_d <= self.terminal_depth:
            return self.full_db.solve_known_vec(state)
        self.nodes_expanded = 0
        bound = max(self.terminal_depth + 1, self.heuristic(state))
        path: list[int] = []
        while bound <= max_bound:
            next_bound, sol = self._dfs(state, 0, bound, -1, path)
            if sol is not None:
                assert apply_turns_vec(state, sol) == SOLVED_VEC, "IDA* 最短解校验失败！"
                return sol
            if next_bound > max_bound:
                break
            bound = next_bound
        return None
def main():
    solver = GodAlgorithmIDASolver()
    print(f"IDA* 全局上帝最短解引擎就绪 (初始化耗时: {solver.init_ms:.1f} ms)")
    print("启发式组件: 100% 完备 CornerFull O(1) PDB + 双6棱 40.6MB O(1) PDB + 0~8层全状态终端快照\n")
    test_formulas = [
        ("经典 Y-Perm (17步打乱 -> 已知上帝最短 13 步)", "FRuruRUrfRUrurFRf"),
        ("T-Perm + 干扰 (16步打乱)", "RUrurFR2uruRUrfU"),
        ("随机 13 步深度打乱", None),
        ("随机 14 步深度打乱", None),
    ]
    random.seed(2026)
    for idx, (name, f_str) in enumerate(test_formulas):
        if f_str is not None:
            scramble = parse_path_str(f_str)
        else:
            length = 13 if idx == 2 else 14
            seq = []
            last_f = -1
            for _ in range(length):
                tid = random.randrange(18)
                f = _TURN_FACE[tid]
                while f == last_f or (last_f >= 0 and _OPPOSITE_FACE[f] == last_f and f > last_f):
                    tid = random.randrange(18)
                    f = _TURN_FACE[tid]
                seq.append(tid)
                last_f = f
            scramble = tuple(seq)
        state = apply_turns_vec(SOLVED_VEC, scramble)
        t0 = time.perf_counter()
        opt_sol = solver.solve_optimal(state)
        dt_ms = (time.perf_counter() - t0) * 1000
        print(f"【{name}】")
        print(f"  打乱序列 ({len(scramble):2d} 步): {format_turns(scramble)}")
        if opt_sol is not None:
            print(f"  上帝最短 ({len(opt_sol):2d} 步): {format_turns(opt_sol)}")
            print(f"  扩展节点: {solver.nodes_expanded:6d} 个 | 总耗时: {dt_ms:7.2f} ms\n")
        else:
            print(f"  未在上限内找到解 (耗时: {dt_ms:7.2f} ms)\n")
if __name__ == "__main__":
    main()
