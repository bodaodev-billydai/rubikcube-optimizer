#===six_way_god20_solver.py===
import os
import time
import numpy as np
from cube_core import (
    REVERSE_ROLL_IDS,
    REVERSE_TURNS,
    ROLL_TURNS,
    SOLVED_VEC,
    apply_turns_vec,
    reverse_vec,
    roll_vec,
    turn_vec,
)
from cube_numpy_fast import batch_canonical_keys_np
from kociemba_g1_solver import (
    G1_MOVES,
    KociembaG1Solver,
    MOVE_FACE,
    NEXT_P1,
    NEXT_P2,
    encode_flip,
    encode_p2_coords,
    encode_twist,
    encode_udslice,
)
from rule_rewriter import FastRuleRewriter

ORTHO_ROLL_IDS = (0, 4, 1)

class HtmG1Lookup11:
    """178.67MB 0~11步完备 HTM-G1 代表元零展开纯内存批量检索引擎（零磁盘IO）"""

    def __init__(self, npz_path: str = "subspace_db/htm_g1_0to11_canon.npz"):
        self.low = np.empty(0, dtype=np.uint64)
        self.high = np.empty(0, dtype=np.uint8)
        self.dist = np.empty(0, dtype=np.uint8)
        self.lookup_offsets = np.zeros(257, dtype=np.int64)
        self.available = False

        if os.path.exists(npz_path):
            data = np.load(npz_path)
            self.low = data["low"]
            self.high = data["high"]
            self.dist = data["dist"]
            self.lookup_offsets = np.searchsorted(self.high, np.arange(257, dtype=np.uint8), side="left")
            self.available = len(self.low) > 0

    def query_vecs_batch(self, vecs: list[tuple[int, ...]]) -> list[int | None]:
        if not self.available or not vecs:
            return [None] * len(vecs)
        keys = batch_canonical_keys_np(vecs)
        res: list[int | None] = []
        for k in keys:
            hi = (k >> 64) & 0xFF
            lo = np.uint64(k & 0xFFFFFFFFFFFFFFFF)
            l, r = int(self.lookup_offsets[hi]), int(self.lookup_offsets[hi + 1])
            if l >= r:
                res.append(None)
                continue
            pos = l + int(np.searchsorted(self.low[l:r], lo, side="left"))
            res.append(int(self.dist[pos]) if (pos < r and self.low[pos] == lo) else None)
        return res

    def probe_r2_shortcut(self, g1_vec: tuple[int, ...], max_r: int = 2) -> tuple[int, tuple[int, ...]] | None:
        """r=0 -> 1 -> 2 逐层渐进球面碰撞（探测 <= 10+r 步全球测地线，返回 (精确总长, 前缀步元组)）"""
        if not self.available:
            return None
        seen = {g1_vec: ()}
        frontier = [(g1_vec, -1, ())]

        for r in range(max_r + 1):
            if not frontier:
                break
            u_vecs = [item[0] for item in frontier]
            dists = self.query_vecs_batch(u_vecs)
            best_tot = 999
            best_prefix = None
            for (_, _, p), d_back in zip(frontier, dists):
                if d_back is not None and d_back <= 10 and (r + d_back) < best_tot:
                    best_tot = r + d_back
                    best_prefix = p
            if best_prefix is not None:
                return best_tot, best_prefix

            if r < max_r:
                nxt_f = []
                for v, last_f, p in frontier:
                    for idx_m in NEXT_P2[last_f + 1]:
                        m = G1_MOVES[idx_m]
                        nv = turn_vec(v, m)
                        if nv not in seen:
                            np_path = p + (m,)
                            seen[nv] = np_path
                            nxt_f.append((nv, MOVE_FACE[m], np_path))
                frontier = nxt_f
        return None
class SixWayGod20Solver:
    def __init__(
        self,
        cache_path: str = "subspace_db/kociemba_tables.npz",
        coupled_p2_path: str = "subspace_db/g1_cp_ep_table.npz",
        htm_g1_11_path: str = "subspace_db/htm_g1_0to11_canon.npz",
        rules_file: str = "minimal_rules.json",
    ):
        t0 = time.perf_counter()
        self.base = KociembaG1Solver(cache_path=cache_path)
        self.rewriter = FastRuleRewriter(rules_file)

        self.has_coupled_p2 = False
        if os.path.exists(coupled_p2_path):
            cdata = np.load(coupled_p2_path)
            self.cp_to_rep = cdata["cp_to_rep"].tolist()
            self.cp_to_sym = cdata["cp_to_sym"].tolist()
            self.ep_sym_map = cdata["ep_sym_map"].tolist()
            self.cp_ep_dist = cdata["cp_ep_dist"]
            self.has_coupled_p2 = True

        self.htm_g1_11 = HtmG1Lookup11(npz_path=htm_g1_11_path)
        self.init_ms = (time.perf_counter() - t0) * 1000

    def _p2_heuristic(self, cp: int, ep: int, sp: int) -> int:
        h1 = self.base.cp_sp_dist[cp][sp]
        h2 = self.base.ep8_sp_dist[ep][sp]
        h = h1 if h1 >= h2 else h2
        if self.has_coupled_p2:
            rep = self.cp_to_rep[cp]
            sym = self.cp_to_sym[cp]
            sym_ep = self.ep_sym_map[sym][ep]
            h3 = int(self.cp_ep_dist[rep, sym_ep])
            if h3 > h:
                h = h3
        return h

    def solve_phase2_fast(self, g1_state: tuple[int, ...], max_p2: int = 18, deadline: float = 0.0) -> tuple[int, ...] | None:
        cp0, ep0, sp0 = encode_p2_coords(g1_state)
        if cp0 == 0 and ep0 == 0 and sp0 == 0:
            return ()

        cp_mv, ep_mv, sp_mv = self.base.cp_move, self.base.ep8_move, self.base.sp_move
        nodes = 0
        timed_out = False

        def dfs(cp: int, ep: int, sp: int, g: int, bound: int, last_f: int, path: list[int]):
            nonlocal nodes, timed_out
            h = self._p2_heuristic(cp, ep, sp)
            if g + h > bound:
                return g + h, None
            if h == 0:
                return -1, tuple(G1_MOVES[idx] for idx in path)

            if deadline > 0.0:
                nodes += 1
                if (nodes & 4095) == 0 and time.perf_counter() > deadline:
                    timed_out = True
                    return 999, None

            min_nxt = 999
            for idx_m in NEXT_P2[last_f + 1]:
                path.append(idx_m)
                res, sol = dfs(cp_mv[cp][idx_m], ep_mv[ep][idx_m], sp_mv[sp][idx_m], g + 1, bound, MOVE_FACE[G1_MOVES[idx_m]], path)
                if sol is not None:
                    return -1, sol
                path.pop()
                if timed_out:
                    return 999, None
                if res < min_nxt:
                    min_nxt = res
            return min_nxt, None

        bound = self._p2_heuristic(cp0, ep0, sp0)
        while bound <= max_p2 and not timed_out:
            nxt_b, sol = dfs(cp0, ep0, sp0, 0, bound, -1, [])
            if sol is not None:
                return sol
            bound = nxt_b
        return None

    def solve_fast_g1(self, state: tuple[int, ...], deadline: float = 0.0) -> tuple[int, ...]:
        if state == SOLVED_VEC:
            return ()
        for cap_cands in (8, 48):
            p1_cands = self.base.solve_phase1(state, max_p1=12, max_cands=cap_cands)
            best_full = None
            for p1 in p1_cands:
                if deadline > 0.0 and time.perf_counter() > deadline:
                    break
                g1_vec = apply_turns_vec(state, p1)
                lim = 18 if best_full is None else (len(best_full) - len(p1) - 1)
                if lim < 0:
                    continue
                p2 = self.solve_phase2_fast(g1_vec, max_p2=lim, deadline=deadline)
                if p2 is not None:
                    full = self.rewriter.optimize(p1 + p2)
                    if best_full is None or len(full) < len(best_full):
                        best_full = full
            if best_full is not None:
                return best_full
            deadline = 0.0
        return ()
    def _collect_p1_diverse(
        self,
        state: tuple[int, ...],
        extra_depth: int = 2,
        max_cands: int = 200,
        max_nodes: int = 25000,
        deadline: float = 0.0,
    ) -> list[tuple[int, ...]]:
        tw0, fl0, sl0 = encode_twist(state), encode_flip(state), encode_udslice(state)
        if tw0 == 0 and fl0 == 0 and sl0 == self.base.solved_slice:
            return [()]

        sl_mv, tw_mv, fl_mv = self.base.slice_move, self.base.twist_move, self.base.flip_move
        st_d, sf_d = self.base.st_dist, self.base.sf_dist
        min_bound = max(st_d[sl0][tw0], sf_d[sl0][fl0])
        results = []
        nodes = 0
        timed_out = False

        for target_b in range(min_bound, min_bound + extra_depth + 1):
            if timed_out or len(results) >= max_cands:
                break
            layer_quota = max_cands if target_b == min_bound + extra_depth else (max_cands // 2)

            def dfs(sl: int, tw: int, fl: int, g: int, last_f: int, path: list[int]):
                nonlocal nodes, timed_out
                if timed_out or len(results) >= layer_quota:
                    return
                nodes += 1
                if nodes > max_nodes or (deadline > 0.0 and (nodes & 511) == 0 and time.perf_counter() > deadline):
                    timed_out = True
                    return
                h1, h2 = st_d[sl][tw], sf_d[sl][fl]
                h = h1 if h1 >= h2 else h2
                if g + h > target_b:
                    return
                if g == target_b and h == 0:
                    results.append(tuple(path))
                    return
                for m in NEXT_P1[last_f + 1]:
                    path.append(m)
                    dfs(sl_mv[sl][m], tw_mv[tw][m], fl_mv[fl][m], g + 1, MOVE_FACE[m], path)
                    path.pop()

            dfs(sl0, tw0, fl0, 0, -1, [])
        return results

    def _restore_view_solution(
        self, raw_seq: tuple[int, ...], is_inv: int, rid: int, inv_tmap: tuple[int, ...]
    ) -> tuple[int, ...]:
        if rid != 0:
            raw_seq = tuple(inv_tmap[m] for m in raw_seq)
        if is_inv:
            raw_seq = tuple(REVERSE_TURNS[m] for m in reversed(raw_seq))
        return self.rewriter.optimize(raw_seq)

    def solve_six_way(
        self,
        state: tuple[int, ...],
        target_cap: int = 20,
        extra_depth: int = 2,
        cands_per_view: int = 220,
        time_budget_ms: float = 900.0,
    ) -> tuple[int, ...]:
        """自适应节点预算 + r=2 渐进球面碰撞 + 6视角公平时间片轮转"""
        t0 = time.perf_counter()
        best_sol = self.solve_fast_g1(state, deadline=t0 + 0.12)
        if best_sol and len(best_sol) <= target_cap:
            return best_sol

        # 按总时间预算动态分配 Phase 1 深度与单视角节点预算 (800ms -> 36000节点, 200ms -> 9000节点)
        eff_depth = 3 if (time_budget_ms >= 600.0 and (not best_sol or len(best_sol) >= 23)) else extra_depth
        node_budget = max(8000, int(time_budget_ms * 45))
        collect_dl = t0 + (time_budget_ms * 0.30) / 1000.0
        total_deadline = t0 + time_budget_ms / 1000.0

        raw_entries = []
        for is_inv, base_vec in ((0, state), (1, reverse_vec(state))):
            for rid in ORTHO_ROLL_IDS:
                rot_vec = base_vec if rid == 0 else roll_vec(base_vec, rid)
                inv_tmap = ROLL_TURNS[REVERSE_ROLL_IDS[rid]]
                p1_list = self._collect_p1_diverse(
                    rot_vec,
                    extra_depth=eff_depth,
                    max_cands=cands_per_view,
                    max_nodes=node_budget,
                    deadline=collect_dl,
                )
                for p1 in p1_list:
                    p1_len = len(p1)
                    if best_sol and p1_len >= len(best_sol):
                        continue
                    g1_v = apply_turns_vec(rot_vec, p1)
                    raw_entries.append((p1_len, is_inv, rid, inv_tmap, g1_v, p1))

        # 1. 批量查询 r=0 (0~11步完备库)，优先锁定跨界捷径
        raw_entries.sort(key=lambda x: x[0])
        htm_dists: list[int | None] = [None] * len(raw_entries)
        if self.htm_g1_11.available and raw_entries:
            limit_p1 = (len(best_sol) - 1) if best_sol else 12
            query_indices = [i for i, item in enumerate(raw_entries) if item[0] <= min(12, limit_p1)][:160]
            if query_indices:
                q_res = self.htm_g1_11.query_vecs_batch([raw_entries[i][4] for i in query_indices])
                for idx_q, d_val in zip(query_indices, q_res):
                    htm_dists[idx_q] = d_val

        # 2. 对 Top-24 最浅未命中入口执行 r=2 渐进球面碰撞 (覆盖至 <=12 步全球测地线)
        if self.htm_g1_11.available and raw_entries:
            r2_cands = [i for i in range(min(24, len(raw_entries))) if htm_dists[i] is None]
            for idx_r in r2_cands:
                if time.perf_counter() > total_deadline:
                    break
                p1_len, is_inv, rid, inv_tmap, g1_v, p1 = raw_entries[idx_r]
                if best_sol and (p1_len + 11) >= len(best_sol):
                    continue
                hit = self.htm_g1_11.probe_r2_shortcut(g1_v, max_r=2)
                if hit is not None:
                    exact_tot_p2, prefix_p2 = hit
                    htm_dists[idx_r] = exact_tot_p2
                    if not best_sol or (p1_len + exact_tot_p2) < len(best_sol):
                        mid_v = apply_turns_vec(g1_v, prefix_p2)
                        rem_d = exact_tot_p2 - len(prefix_p2)
                        p2_tail = self.solve_phase2_fast(mid_v, max_p2=rem_d + 2, deadline=time.perf_counter() + 0.025)
                        if p2_tail is not None:
                            opt_sol = self._restore_view_solution(p1 + prefix_p2 + p2_tail, is_inv, rid, inv_tmap)
                            if not best_sol or len(opt_sol) < len(best_sol):
                                best_sol = opt_sol
                                if len(best_sol) <= target_cap:
                                    return best_sol

        # 3. 6视角公平时间片轮转 + 单入口30ms熔断
        buckets_map: dict[tuple[int, int], list] = {}
        for idx_e, (p1_len, is_inv, rid, inv_tmap, g1_v, p1) in enumerate(raw_entries):
            if best_sol and p1_len >= len(best_sol):
                continue
            exact_d = htm_dists[idx_e]
            if exact_d is not None:
                h_p2 = exact_d
            else:
                cp, ep, sp = encode_p2_coords(g1_v)
                h_p2 = self._p2_heuristic(cp, ep, sp)
                if self.htm_g1_11.available and h_p2 < 11:
                    h_p2 = 11
            est_total = p1_len + h_p2
            if not best_sol or est_total < len(best_sol):
                buckets_map.setdefault((is_inv, rid), []).append(
                    (est_total, p1_len, is_inv, rid, inv_tmap, g1_v, p1)
                )

        view_buckets = []
        for bkt in buckets_map.values():
            bkt.sort(key=lambda x: (x[0], x[1]))
            view_buckets.append(bkt)

        idx_ptr = 0
        while view_buckets and time.perf_counter() < total_deadline:
            next_buckets = []
            for bkt in view_buckets:
                if idx_ptr >= len(bkt):
                    continue
                est_total, p1_len, is_inv, rid, inv_tmap, g1_v, p1 = bkt[idx_ptr]
                if not best_sol or est_total < len(best_sol):
                    max_p2 = (len(best_sol) - p1_len - 1) if best_sol else 18
                    if max_p2 >= 0:
                        entry_dl = min(total_deadline, time.perf_counter() + 0.03)
                        p2 = self.solve_phase2_fast(g1_v, max_p2=max_p2, deadline=entry_dl)
                        if p2 is not None:
                            opt_sol = self._restore_view_solution(p1 + p2, is_inv, rid, inv_tmap)
                            if not best_sol or len(opt_sol) < len(best_sol):
                                best_sol = opt_sol
                                if len(best_sol) <= target_cap:
                                    return best_sol
                if idx_ptr + 1 < len(bkt):
                    next_buckets.append(bkt)
            view_buckets = next_buckets
            idx_ptr += 1

        return best_sol
