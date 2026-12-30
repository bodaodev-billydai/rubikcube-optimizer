#===coset_bridge_solver.py===
#陪集桥梁求解
import os
import time
import numpy as np
from cube_core import (
    SOLVED_VEC,
    UNTURN_TURN_IDS,
    apply_turns_vec,
    format_turns,
    normalize_pair_vec,
    parse_path_str,
    reverse_vec,
    turn_vec,
    unturn_vec,
)
from cube_symmetry import KnownCubeDB, iter_next_vecs
from subspace_explorer import _expand_18_np, pack_proj_keys, project_vecs_np

class EdgeBridgeSolver:
    """基于完备边归位模式数据库 (edge_pos) + 9层全状态库的无搜索桥梁求解器。"""

    def __init__(self, subspace_dir: str = "subspace_db", db_prefix: str = "fin_"):
        t0 = time.perf_counter()
        self.db = KnownCubeDB(prefix=db_prefix)
        self.edge_tables: list[np.ndarray] = []
        for lvl in range(15):
            fn = os.path.join(subspace_dir, f"edge_pos_lvl_{lvl:02d}.npy")
            if not os.path.exists(fn):
                break
            arr = np.load(fn)
            _, proj = project_vecs_np(arr, "edge_pos")
            keys = np.unique(pack_proj_keys(proj))
            self.edge_tables.append(keys)
        self.init_ms = (time.perf_counter() - t0) * 1000

    def _edge_distance(self, vec: tuple[int, ...]) -> int:
        arr = np.array([vec], dtype=np.uint8)
        _, proj = project_vecs_np(arr, "edge_pos")
        key = pack_proj_keys(proj)[0]
        for lvl, keys in enumerate(self.edge_tables):
            idx = int(np.searchsorted(keys, key))
            if idx < len(keys) and keys[idx] == key:
                return lvl
        return -1

    def solve_edge_pos(self, vec: tuple[int, ...]) -> tuple[int, ...] | None:
        """利用完备边块位置库，在毫秒级内求出将12个棱块归位的最短序列。"""
        dist = self._edge_distance(vec)
        if dist < 0:
            return None
        if dist == 0:
            return ()
        cur = vec
        path = []
        for rem in range(dist, 0, -1):
            neighbors = list(iter_next_vecs(cur))
            n_arr = np.array([item[0] for item in neighbors], dtype=np.uint8)
            _, projs = project_vecs_np(n_arr, "edge_pos")
            n_keys = pack_proj_keys(projs)
            target_table = self.edge_tables[rem - 1]
            found = False
            for (_, tid), k in zip(neighbors, n_keys):
                idx = int(np.searchsorted(target_table, k))
                if idx < len(target_table) and target_table[idx] == k:
                    path.append(tid)
                    cur = turn_vec(cur, tid)
                    found = True
                    break
            if not found:
                raise RuntimeError(f"Edge backtrack failed at distance {rem}")
        return tuple(path)

    def solve_via_edge_bridge(self, state: tuple[int, ...]) -> tuple[int, ...] | None:
        """你的 5 步桥梁求解方案：对逆状态求边归位解作为紧贴复原态的后缀，并逐步截断探测。"""
        # 1. 对逆状态 S^-1 求边归位解 Q_edge，取逆得到紧贴复原态 I 的物理后缀 P_suffix
        inv_state = reverse_vec(state)
        q_edge = self.solve_edge_pos(inv_state)
        if q_edge is None:
            return None
        p_suffix = tuple(UNTURN_TURN_IDS[t] for t in reversed(q_edge))

        # 2. 构造后缀上的所有桥梁中间态 B_k (从最远离复原态的完整后缀开始，逐步抛弃远端步骤)
        bridge_states = [SOLVED_VEC]
        cur = SOLVED_VEC
        for tid in reversed(p_suffix):
            cur = unturn_vec(cur, tid)
            bridge_states.append(cur)

        # k 从 len(p_suffix) 递减到 0，优先利用最长后缀，逐步抛弃距离复原态较远的步骤
        for k in range(len(p_suffix), -1, -1):
            b_k = bridge_states[k]
            # 计算从 state 走到桥梁点 b_k 的相对位移 delta_k
            delta_k = normalize_pair_vec(state, b_k)
            # 在已知 0~9 层全状态库中直接查询是否有解
            prefix_solve = self.db.solve_known_vec(delta_k)
            if prefix_solve is not None:
                # 拼接: (state -> b_k) + (b_k -> SOLVED_VEC)
                suffix_tail = p_suffix[len(p_suffix) - k :]
                full_path = prefix_solve + suffix_tail
                if apply_turns_vec(state, full_path) == SOLVED_VEC:
                    return full_path
        return None

def main():
    solver = EdgeBridgeSolver()
    print(f"边归位桥梁求解器就绪 (边库深度: {len(solver.edge_tables)-1}层 | 全状态库深度: {solver.db.depth-1}层 | 耗时: {solver.init_ms:.1f} ms)\n")

    import random
    random.seed(2026)
    for scramble_len in (10, 12, 14, 16, 18):
        seq = []
        last_f = -1
        for _ in range(scramble_len):
            tid = random.randrange(18)
            f = (tid // 2) if tid < 12 else (tid - 12)
            while f == last_f:
                tid = random.randrange(18)
                f = (tid // 2) if tid < 12 else (tid - 12)
            seq.append(tid)
            last_f = f
        state = apply_turns_vec(SOLVED_VEC, tuple(seq))

        t0 = time.perf_counter()
        sol = solver.solve_via_edge_bridge(state)
        dt_ms = (time.perf_counter() - t0) * 1000

        if sol is not None:
            assert apply_turns_vec(state, sol) == SOLVED_VEC
            print(f"[{scramble_len:2d}步随机打乱] 命中桥梁解! 解长: {len(sol):2d} 步 ({format_turns(sol)}) | 耗时: {dt_ms:6.2f} ms")
        else:
            print(f"[{scramble_len:2d}步随机打乱] 未命中直接桥梁 (耗时: {dt_ms:6.2f} ms)")

if __name__ == "__main__":
    main()
