#===sparse_synergy_miner.py===
# === sparse_synergy_miner.py ===
import time
from collections import defaultdict
from cube_core import (
    SOLVED_VEC,
    TURN_SHORT_NAMES,
    REVERSE_TURNS,
    turn_vec,
    apply_turns_vec,
    roll_vec,
    mirror_x_vec,
    format_turns,
)

# 1. 定义每个 turn_id (0~17) 所属的旋转轴: 0=UD, 1=LR, 2=FB
TURN_AXIS = (
    0, 0,  # 0:U, 1:u
    1, 1,  # 2:L, 3:l
    2, 2,  # 4:B, 5:b
    1, 1,  # 6:R, 7:r
    2, 2,  # 8:F, 9:f
    0, 0,  # 10:D, 11:d
    0,     # 12:U2
    1,     # 13:L2
    2,     # 14:B2
    1,     # 15:R2
    2,     # 16:F2
    0,     # 17:D2
)

# 2. 平行面协同复合动作 (Parallel Synergy Moves)
PARALLEL_SYNERGY_TURNS = (
    (6, 3), (7, 2), (15, 13), (6, 2), (7, 3),     # R & L 协同 (M层等效 + 对称钳制)
    (0, 11), (1, 10), (12, 17), (0, 10), (1, 11), # U & D 协同 (E层等效 + 对称钳制)
    (8, 5), (9, 4), (16, 14), (8, 4), (9, 5),     # F & B 协同 (S层等效 + 对称钳制)
)

# 合并加权算子: (turn_ids_tuple, htm_cost, axis)
MACRO_ACTIONS = []
for tid in range(18):
    MACRO_ACTIONS.append(((tid,), 1, TURN_AXIS[tid]))
for pair in PARALLEL_SYNERGY_TURNS:
    MACRO_ACTIONS.append((pair, 2, TURN_AXIS[pair[0]]))


def canonicalize_48(vec: tuple[int, ...]) -> tuple[int, ...]:
    """利用 cube_core 的 24 种整体旋转 + 镜像，取 48 对称等价类中的最小字典序代表元。"""
    best = vec
    m_vec = mirror_x_vec(vec)
    if m_vec < best:
        best = m_vec
    for rid in range(1, 24):
        r_vec = roll_vec(vec, rid)
        if r_vec < best:
            best = r_vec
        rm_vec = roll_vec(m_vec, rid)
        if rm_vec < best:
            best = rm_vec
    return best


def invert_path(path: tuple[int, ...]) -> tuple[int, ...]:
    """计算路径的逆操作序列。"""
    return tuple(REVERSE_TURNS[tid] for tid in reversed(path))


def analyze_vec_diff(vec: tuple[int, ...]) -> tuple[int, int, int, int]:
    """
    分析当前状态相对 SOLVED_VEC 的局部改动量:
    返回 (cp_diff, co_diff, ep_diff, eo_diff)
    - cp_diff: 位置发生移动的角块数量 (0 或 3~8)
    - co_diff: 位置未动但色向发生扭转的角块数量
    - ep_diff: 位置发生移动的棱块数量 (0 或 3~12)
    - eo_diff: 位置未动但色向发生翻转的棱块数量
    """
    cp_diff = co_diff = ep_diff = eo_diff = 0
    for i in range(8):
        val = vec[i]
        if val != i:
            if (val & 7) != i:
                cp_diff += 1
            else:
                co_diff += 1
    for i in range(12):
        val = vec[8 + i]
        target = i * 2
        if val != target:
            if (val >> 1) != i:
                ep_diff += 1
            else:
                eo_diff += 1
    return cp_diff, co_diff, ep_diff, eo_diff


class SparseFormulaMiner:
    def __init__(self):
        # depth -> dict[canon_vec, path_tuple]
        self.db_by_depth: dict[int, dict[tuple[int, ...], tuple[int, ...]]] = defaultdict(dict)

    def build_macro_db(self, max_htm_depth: int = 7) -> float:
        """加权 BFS + 同轴剪枝 + 48 对称归一化建库。"""
        t0 = time.perf_counter()
        self.db_by_depth.clear()
        self.db_by_depth[0][SOLVED_VEC] = ()
        best_cost = {SOLVED_VEC: 0}

        for cur_cost in range(max_htm_depth):
            frontier = self.db_by_depth[cur_cost]
            if not frontier:
                continue

            for state, path in frontier.items():
                last_axis = TURN_AXIS[path[-1]] if path else -1

                for act_tids, cost, axis in MACRO_ACTIONS:
                    next_cost = cur_cost + cost
                    if next_cost > max_htm_depth or axis == last_axis:
                        continue

                    next_state = state
                    for tid in act_tids:
                        next_state = turn_vec(next_state, tid)

                    canon = canonicalize_48(next_state)
                    prev = best_cost.get(canon)
                    if prev is None or next_cost < prev:
                        best_cost[canon] = next_cost
                        self.db_by_depth[next_cost][canon] = path + act_tids

        elapsed = time.perf_counter() - t0
        total = sum(len(v) for v in self.db_by_depth.values())
        print(f"[MacroDB 构建完成] 深度: 0~{max_htm_depth} | 归一化状态总数: {total:,} | 耗时: {elapsed * 1000:.1f} ms")
        return elapsed

    def mine_sparse_formulas(self, target_depth: int = 12, mode: str = "PURE_EDGE_PERM", max_results: int = 20):
        """
        基于角/棱签名分桶的 O(N) 双向碰面挖掘器 (d1 + d2 = target_depth)。
        支持模式:
        - "PURE_EDGE_PERM": 角块全不动，只移动棱块位置 (如 3棱循环、5棱循环)
        - "PURE_EDGE_ORI":  角块全不动，只原地翻转棱块 (如 2棱翻、4棱翻)
        - "PURE_CORNER_PERM": 棱块全不动，只移动角块位置 (如 3角循环)
        - "PURE_CORNER_ORI":  棱块全不动，只原地扭转角块 (如 2角扭、3角扭)
        """
        t0 = time.perf_counter()
        d1 = target_depth // 2
        d2 = target_depth - d1

        db1 = self.db_by_depth.get(d1, {})
        db2 = self.db_by_depth.get(d2, {})
        if not db1 or not db2:
            raise ValueError(f"请先构建至少深度 {max(d1, d2)} 的 MacroDB")

        # 确定分桶签名维度：挖纯棱公式则要求角块状态 (vec[:8]) 必须完全一致，反之亦然
        is_edge_target = mode.startswith("PURE_EDGE")
        buckets = defaultdict(list)

        # 为了匹配对称归一化后的状态，把 db2 的路径展开到真实可达状态或其对称变体
        # 注：由于 s1 和 s2 均已 canonicalize_48，若要覆盖所有相对方位，对 p2 展开后按签名分桶
        for _, p2 in db2.items():
            # 生成 p2 及其对称镜像在真实空间中的落点（此处直接用 p2 真实状态分桶）
            real_s2 = apply_turns_vec(SOLVED_VEC, p2)
            sig = real_s2[:8] if is_edge_target else real_s2[8:]
            buckets[sig].append((real_s2, p2))

        results = []
        seen_canons = set()

        for _, p1 in db1.items():
            real_s1 = apply_turns_vec(SOLVED_VEC, p1)
            sig = real_s1[:8] if is_edge_target else real_s1[8:]

            candidates = buckets.get(sig)
            if not candidates:
                continue

            for real_s2, p2 in candidates:
                # 拼接处同轴剪枝（同轴可直接合并，不产生有效新深度）
                if p1 and p2 and TURN_AXIS[p1[-1]] == TURN_AXIS[p2[-1]]:
                    continue

                inv_p2 = invert_path(p2)
                combined_vec = apply_turns_vec(real_s1, inv_p2)

                cp, co, ep, eo = analyze_vec_diff(combined_vec)
                matched = False
                if mode == "PURE_EDGE_PERM" and cp == 0 and co == 0 and ep > 0 and eo == 0:
                    matched = True
                elif mode == "PURE_EDGE_ORI" and cp == 0 and co == 0 and ep == 0 and eo > 0:
                    matched = True
                elif mode == "PURE_CORNER_PERM" and cp > 0 and co == 0 and ep == 0 and eo == 0:
                    matched = True
                elif mode == "PURE_CORNER_ORI" and cp == 0 and co > 0 and ep == 0 and eo == 0:
                    matched = True

                if matched:
                    c_vec = canonicalize_48(combined_vec)
                    if c_vec not in seen_canons:
                        seen_canons.add(c_vec)
                        full_path = p1 + inv_p2
                        results.append((full_path, (cp, co, ep, eo), combined_vec))
                        if len(results) >= max_results:
                            break
            if len(results) >= max_results:
                break

        elapsed = time.perf_counter() - t0
        print(f"\n[挖掘结果] 深度: {target_depth} 步 | 模式: {mode} | 命中独立公式: {len(results)} 条 | 耗时: {elapsed * 1000:.2f} ms")
        for idx, (path, diff, _) in enumerate(results, 1):
            print(f"  #{idx:02d} ({len(path)}步): {format_turns(path):<20} | 改动(角位,角色,棱位,棱色) = {diff}")
        return results


if __name__ == "__main__":
    miner = SparseFormulaMiner()
    # 构建 0~7 步复合基元库（即可直接碰撞挖掘最高 14 步的稀疏公式）
    miner.build_macro_db(max_htm_depth=7)

    # 测试挖掘 10 步、12 步、14 步的纯棱块与纯角块稀疏公式
    miner.mine_sparse_formulas(target_depth=10, mode="PURE_EDGE_PERM", max_results=10)
    miner.mine_sparse_formulas(target_depth=12, mode="PURE_EDGE_PERM", max_results=10)
    miner.mine_sparse_formulas(target_depth=12, mode="PURE_EDGE_ORI", max_results=10)
    miner.mine_sparse_formulas(target_depth=14, mode="PURE_CORNER_PERM", max_results=10)
