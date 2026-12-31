#===free_jump_bridge_solver.py===
import random
import time
import numpy as np
from cube_core import (
    ROLL_TURNS,
    SOLVED_VEC,
    UNTURN_TURN_IDS,
    apply_turns_vec,
    format_turns,
    normalize_pair_vec,
    parse_path_str,
)
from cube_numpy_fast import batch_canonical_keys_np
from cube_symmetry import KnownCubeDB, get_canonical_info_vec
from rule_rewriter import FastRuleRewriter

_TURN_FACE = [(tid // 2) if tid < 12 else (tid - 12) for tid in range(18)]

def build_compact_jump_pools(rewriter: FastRuleRewriter) -> tuple[list[tuple[int, ...]], list[tuple[int, ...]]]:
    state_to_seq: dict[tuple[int, ...], tuple[int, ...]] = {}
    for t1 in range(18):
        f1 = _TURN_FACE[t1]
        for t2 in range(18):
            f2 = _TURN_FACE[t2]
            if f2 == f1:
                continue
            for t3 in range(18):
                f3 = _TURN_FACE[t3]
                if f3 == f2:
                    continue
                seq = rewriter.optimize((t1, t2, t3))
                if len(seq) == 3:
                    end_v = apply_turns_vec(SOLVED_VEC, seq)
                    if end_v not in state_to_seq:
                        state_to_seq[end_v] = seq
    single_jumps = list(state_to_seq.values())

    core_seeds = [parse_path_str(s) for s in ("uLu", "uLU", "uL2u", "uL2U", "RUr", "Rur", "R2U", "F2U")]
    core_rotations: list[tuple[int, ...]] = []
    for sd in core_seeds:
        inv_sd = tuple(UNTURN_TURN_IDS[t] for t in reversed(sd))
        for q in (sd, inv_sd):
            for rid in range(24):
                rot = rewriter.optimize(tuple(ROLL_TURNS[rid][t] for t in q))
                if len(rot) == 3:
                    core_rotations.append(rot)
    core_rotations = sorted(set(core_rotations))

    double_by_state: dict[tuple[int, ...], tuple[int, ...]] = {}
    for j1 in core_rotations:
        for j2 in core_rotations:
            comb = rewriter.optimize(j1 + j2)
            if 4 <= len(comb) <= 5:
                end_v = apply_turns_vec(SOLVED_VEC, comb)
                if end_v != SOLVED_VEC and end_v not in state_to_seq:
                    if end_v not in double_by_state or len(comb) < len(double_by_state[end_v]):
                        double_by_state[end_v] = comb
            if len(double_by_state) >= 1500:
                break
        if len(double_by_state) >= 1500:
            break
    double_jumps = sorted(double_by_state.values(), key=len)
    return single_jumps, double_jumps

class FreeJumpBridgeSolver:
    def __init__(self, db_prefix: str = "fin_", rules_file: str = "minimal_rules.json"):
        t0 = time.perf_counter()
        self.rewriter = FastRuleRewriter(rules_file)
        self.single_jumps, self.double_jumps = build_compact_jump_pools(self.rewriter)
        self.single_bridges = [
            apply_turns_vec(SOLVED_VEC, tuple(UNTURN_TURN_IDS[t] for t in reversed(s))) for s in self.single_jumps
        ]
        self.double_bridges = [
            apply_turns_vec(SOLVED_VEC, tuple(UNTURN_TURN_IDS[t] for t in reversed(s))) for s in self.double_jumps
        ]
        self.db = KnownCubeDB(prefix=db_prefix, max_depth=9)
        self.corner_tbl = np.load("subspace_db/corner_full_dist_table.npy")
        self.edge6_tbl = np.load("subspace_db/edge6_dist_table.npy")
        self.init_ms = (time.perf_counter() - t0) * 1000

    def _rank_all_prefixes_lossless(
        self, state: tuple[int, ...], prefixes: list[tuple[int, ...]], max_allowed_h: int
    ) -> list[tuple[int, ...]]:
        """遍历全部前缀（一条不漏），用 O(1) PDB 计算启发式下界，淘汰数学上不可能连通的分支并按最优顺序排列。"""
        from cube_core import roll_vec
        from god_ida_solver import _encode_single_corner_o1, _encode_single_e6_o1
        scored = []
        for p in prefixes:
            nxt = apply_turns_vec(state, p)
            dc = int(self.corner_tbl[_encode_single_corner_o1(nxt)])
            de1 = int(self.edge6_tbl[_encode_single_e6_o1(nxt)])
            de2 = int(self.edge6_tbl[_encode_single_e6_o1(roll_vec(nxt, 16))])
            h = dc if dc >= de1 else de1
            if de2 > h:
                h = de2
            # 数学硬剪枝：若当前下界严格超过 (8步库 + 5步双后缀 = 13步)，则绝无可能在 L3/L4 连通，无损淘汰！
            if h <= max_allowed_h:
                scored.append((h, len(p), p))
        scored.sort(key=lambda x: (x[0], x[1]))
        return [item[2] for item in scored]

    def _batch_lookup_hot8_all(self, states: list[tuple[int, ...]]) -> list[int]:
        if not states:
            return []
        key_parts = []
        for s in range(0, len(states), 512):
            key_parts.append(batch_canonical_keys_np(states[s : s + 512]))
        keys = np.concatenate(key_parts)
        hits: list[int] = []
        seen: set[int] = set()
        for lvl in range(self.db.depth):
            mm = self.db.mmaps[lvl]
            if len(mm) == 0:
                continue
            hi_arr = mm["high"]
            lo_arr = mm["low"]
            q_hi = (keys >> np.uint64(64)).astype(np.uint64)
            q_lo = (keys & np.uint64(0xFFFFFFFFFFFFFFFF)).astype(np.uint64)
            left_idx = np.searchsorted(hi_arr, q_hi, side="left")
            right_idx = np.searchsorted(hi_arr, q_hi, side="right")
            cand_pos = np.nonzero(left_idx < right_idx)[0]
            for idx_np in cand_pos:
                idx = int(idx_np)
                if idx in seen:
                    continue
                l_pos = int(left_idx[idx])
                r_pos = int(right_idx[idx])
                sub_lo = lo_arr[l_pos:r_pos]
                sub_pos = int(np.searchsorted(sub_lo, q_lo[idx]))
                if sub_pos < len(sub_lo) and sub_lo[sub_pos] == q_lo[idx]:
                    hits.append(idx)
                    seen.add(idx)
                    if len(hits) >= 1:
                        return hits
        return hits

    def _probe_bridges(
        self,
        base_state: tuple[int, ...],
        suffix_pool: list[tuple[int, ...]],
        bridge_pool: list[tuple[int, ...]],
        prefix: tuple[int, ...] = (),
    ) -> tuple[int, tuple[int, ...]] | None:
        cands = [normalize_pair_vec(base_state, b_vec) for b_vec in bridge_pool]
        hit_indices = self._batch_lookup_hot8_all(cands)
        best_res: tuple[int, tuple[int, ...]] | None = None
        for hit_idx in hit_indices:
            mid_sol = self.db.solve_known_vec(cands[hit_idx])
            if mid_sol is None:
                continue
            suf = suffix_pool[hit_idx]
            inv_mid = tuple(UNTURN_TURN_IDS[t] for t in reversed(mid_sol))
            for cand_mid in (mid_sol, inv_mid):
                if apply_turns_vec(base_state, cand_mid + suf) == SOLVED_VEC:
                    full = self.rewriter.optimize(prefix + cand_mid + suf)
                    if best_res is None or len(full) < best_res[0]:
                        best_res = (len(full), full)
                    break
        return best_res

    def solve_with_free_jumps(self, state: tuple[int, ...]) -> tuple[str, tuple[int, ...]] | None:
        if self._batch_lookup_hot8_all([state]):
            sol = self.db.solve_known_vec(state)
            if sol is not None:
                return "L0-直接库命中", self.rewriter.optimize(sol)

        r1 = self._probe_bridges(state, self.single_jumps, self.single_bridges)
        if r1 is not None:
            return "L1-单自由后缀(3步)", r1[1]
        print("L1-单自由后缀(3步)未命中")

        r2 = self._probe_bridges(state, self.double_jumps, self.double_bridges)
        if r2 is not None:
            return "L2-优化双后缀(4~5步)", r2[1]
        print("L2-优化双后缀(4~6步)未命中")
        
        ranked_singles = self._rank_all_prefixes_lossless(state, self.single_jumps, max_allowed_h=12)
        print(f"  [L3 探测] 筛选出 {len(ranked_singles)} 条高价值单前缀 (探查 Top-40)...")
        for v_pre in ranked_singles[:40]:
            s_pre = apply_turns_vec(state, v_pre)
            r3 = self._probe_bridges(s_pre, self.double_jumps, self.double_bridges, prefix=v_pre)
            if r3 is not None:
                return "L3-单前缀+双后缀夹逼", r3[1]

        ranked_doubles = self._rank_all_prefixes_lossless(state, self.double_jumps, max_allowed_h=12)
        print(f"  [L4 探测] 筛选出 {len(ranked_doubles)} 条高价值双前缀 (探查 Top-40)...")
        for v_dpre in ranked_doubles[:40]:
            s_dpre = apply_turns_vec(state, v_dpre)
            r4 = self._probe_bridges(s_dpre, self.double_jumps, self.double_bridges, prefix=v_dpre)
            if r4 is not None:
                return "L4-双前缀+双后缀夹逼", r4[1]

        return None

def main():
    solver = FreeJumpBridgeSolver()
    print(f"极速自由双前/后缀桥梁求解器就绪 (单跳板: {len(solver.single_jumps)} | 优化双跳板: {len(solver.double_jumps)} | 初始化: {solver.init_ms:.1f} ms)\n")
    random.seed(2026)
    for sc_len in (11, 13, 14, 15, 16):
        seq = []
        last_f = -1
        for _ in range(sc_len):
            tid = random.randrange(18)
            f = _TURN_FACE[tid]
            while f == last_f:
                tid = random.randrange(18)
                f = _TURN_FACE[tid]
            seq.append(tid)
            last_f = f
        raw_inv_sol = tuple(UNTURN_TURN_IDS[t] for t in reversed(seq))
        state = apply_turns_vec(SOLVED_VEC, tuple(seq))
        t0 = time.perf_counter()
        res = solver.solve_with_free_jumps(state)
        dt_ms = (time.perf_counter() - t0) * 1000
        print(f"【随机 {sc_len:2d} 步打乱】")
        print(f"  打乱序列 ({sc_len:2d} 步): {format_turns(tuple(seq))}")
        print(f"  原始逆解 ({len(raw_inv_sol):2d} 步): {format_turns(raw_inv_sol)}")
        if res is not None:
            mode, sol = res
            assert apply_turns_vec(state, sol) == SOLVED_VEC
            print(f"  桥梁求解 ({len(sol):2d} 步): {format_turns(sol)}  <-- [{mode}] | 耗时: {dt_ms:6.1f} ms\n")
        else:
            print(f"  桥梁求解: 未命中 (耗时: {dt_ms:6.1f} ms)\n")

if __name__ == "__main__":
    main()

