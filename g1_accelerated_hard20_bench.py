#===g1_accelerated_hard20_bench.py===
import os
import time
import numpy as np
from cube_codec import unzip_vec
from cube_core import (
    REVERSE_ROLL_IDS,
    REVERSE_TURNS,
    ROLL_TURNS,
    SOLVED_VEC,
    apply_turns_vec,
    format_turns,
    reverse_vec,
    roll_vec,
    turn_vec,
)
from eval_standard_datasets import parse_standard_line
from kociemba_g1_solver import G1_MOVES, MOVE_FACE, NEXT_P2, encode_p2_coords
from six_way_god20_solver import ORTHO_ROLL_IDS, SixWayGod20Solver

def _is_ud_g1(vec: tuple[int, ...]) -> bool:
    for i in range(8):
        if (vec[i] >> 3) != 0:
            return False
    for i in range(12):
        if (vec[8 + i] & 1) != 0:
            return False
    for i in range(4):
        if (vec[16 + i] >> 1) < 8:
            return False
    return True

class AcceleratedSixWayG1Solver(SixWayGod20Solver):
    """集成 0~8 层完备 HTM-G1 终端回溯字典的加速版六路求解器"""
    def __init__(self, htm_g1_npz: str = "subspace_db/htm_g1_0to8_canon.npz"):
        super().__init__()
        t0 = time.perf_counter()
        self.g1_exact_dist: dict[tuple[int, int, int], int] = {}
        self.g1_exact_path: dict[tuple[int, int, int], tuple[int, ...]] = {}
        self.term_max_d = 0

        if os.path.exists(htm_g1_npz):
            self._build_o1_terminal_dict(htm_g1_npz)
        self.term_init_ms = (time.perf_counter() - t0) * 1000

    def _build_o1_terminal_dict(self, npz_path: str):
        data = np.load(npz_path)
        lows = data["low"].tolist()
        highs = data["high"].tolist()
        dists = data["dist"].tolist()

        ud_states_by_d: dict[int, list[tuple[int, ...]]] = {}
        for lo, hi, d in zip(lows, highs, dists):
            base_v = unzip_vec((int(hi) << 64) | int(lo))
            if d > self.term_max_d:
                self.term_max_d = d
            for rev_v in (base_v, reverse_vec(base_v)):
                for rid in range(24):
                    rv = rev_v if rid == 0 else roll_vec(rev_v, rid)
                    if _is_ud_g1(rv):
                        coord = encode_p2_coords(rv)
                        if coord not in self.g1_exact_dist or d < self.g1_exact_dist[coord]:
                            self.g1_exact_dist[coord] = d
                            ud_states_by_d.setdefault(d, []).append(rv)

        self.g1_exact_path[(0, 0, 0)] = ()
        for d in range(1, self.term_max_d + 1):
            for vec in ud_states_by_d.get(d, []):
                coord = encode_p2_coords(vec)
                if coord in self.g1_exact_path:
                    continue
                found = False
                for m in G1_MOVES:
                    nxt = turn_vec(vec, m)
                    nc = encode_p2_coords(nxt)
                    if self.g1_exact_dist.get(nc) == d - 1 and nc in self.g1_exact_path:
                        self.g1_exact_path[coord] = (m,) + self.g1_exact_path[nc]
                        found = True
                        break
                if found:
                    continue
                for m1 in range(18):
                    v1 = turn_vec(vec, m1)
                    for m2 in range(18):
                        v2 = turn_vec(v1, m2)
                        if _is_ud_g1(v2):
                            nc2 = encode_p2_coords(v2)
                            if self.g1_exact_dist.get(nc2) == d - 2 and nc2 in self.g1_exact_path:
                                self.g1_exact_path[coord] = (m1, m2) + self.g1_exact_path[nc2]
                                found = True
                                break
                    if found:
                        break

    def solve_phase2_accel(self, g1_state: tuple[int, ...], max_p2: int = 18, deadline: float = 0.0) -> tuple[int, ...] | None:
        cp0, ep0, sp0 = encode_p2_coords(g1_state)
        c0 = (cp0, ep0, sp0)
        if c0 in self.g1_exact_path:
            p = self.g1_exact_path[c0]
            return p if len(p) <= max_p2 else None

        cp_mv, ep_mv, sp_mv = self.base.cp_move, self.base.ep8_move, self.base.sp_move
        exact_d_map = self.g1_exact_dist
        exact_p_map = self.g1_exact_path
        term_d = self.term_max_d
        nodes = 0
        timed_out = False

        def dfs(cp: int, ep: int, sp: int, g: int, bound: int, last_f: int, path: list[int]):
            nonlocal nodes, timed_out
            rem = bound - g
            if rem <= term_d:
                coord = (cp, ep, sp)
                ed = exact_d_map.get(coord)
                if ed is not None:
                    if ed > rem:
                        return g + ed, None
                    if coord in exact_p_map:
                        tail = exact_p_map[coord]
                        if g + len(tail) <= bound:
                            return -1, tuple(G1_MOVES[idx] for idx in path) + tail
                else:
                    return g + term_d + 1, None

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

        bound = max(self._p2_heuristic(cp0, ep0, sp0), term_d + 1)
        while bound <= max_p2 and not timed_out:
            nxt_b, sol = dfs(cp0, ep0, sp0, 0, bound, -1, [])
            if sol is not None:
                return sol
            bound = nxt_b
        return None
    def solve_six_way_accel(
        self,
        state: tuple[int, ...],
        target_cap: int = 20,
        extra_depth: int = 2,
        cands_per_view: int = 220,
        time_budget_ms: float = 600.0,
    ) -> tuple[int, ...]:
        t0 = time.perf_counter()
        p1_cands = self.base.solve_phase1(state, max_p1=12, max_cands=8)
        best_sol = None
        for p1 in p1_cands:
            g1_v = apply_turns_vec(state, p1)
            lim = 18 if best_sol is None else (len(best_sol) - len(p1) - 1)
            if lim >= 0:
                p2 = self.solve_phase2_accel(g1_v, max_p2=lim)
                if p2 is not None:
                    cand = self.rewriter.optimize(p1 + p2)
                    if best_sol is None or len(cand) < len(best_sol):
                        best_sol = cand
        if best_sol and len(best_sol) <= target_cap:
            return best_sol

        eff_depth = max(extra_depth, 3) if (not best_sol or len(best_sol) >= 23) else extra_depth
        collect_dl = t0 + (time_budget_ms * 0.35) / 1000.0
        total_deadline = t0 + time_budget_ms / 1000.0

        view_buckets = []
        for is_inv, base_vec in ((0, state), (1, reverse_vec(state))):
            for rid in ORTHO_ROLL_IDS:
                rot_vec = base_vec if rid == 0 else roll_vec(base_vec, rid)
                inv_tmap = ROLL_TURNS[REVERSE_ROLL_IDS[rid]]
                p1_list = self._collect_p1_diverse(
                    rot_vec, extra_depth=eff_depth, max_cands=cands_per_view, deadline=collect_dl
                )
                bucket = []
                for p1 in p1_list:
                    p1_len = len(p1)
                    if best_sol and p1_len >= len(best_sol):
                        continue
                    g1_v = apply_turns_vec(rot_vec, p1)
                    cp, ep, sp = encode_p2_coords(g1_v)
                    ed = self.g1_exact_dist.get((cp, ep, sp))
                    h_p2 = ed if ed is not None else max(self._p2_heuristic(cp, ep, sp), self.term_max_d + 1)
                    est_total = p1_len + h_p2
                    if not best_sol or est_total < len(best_sol):
                        bucket.append((est_total, p1_len, is_inv, rid, inv_tmap, g1_v, p1))
                bucket.sort(key=lambda x: (x[0], x[1]))
                if bucket:
                    view_buckets.append(bucket)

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
                        p2 = self.solve_phase2_accel(g1_v, max_p2=max_p2, deadline=entry_dl)
                        if p2 is not None:
                            raw_seq = p1 + p2
                            if rid != 0:
                                raw_seq = tuple(inv_tmap[m] for m in raw_seq)
                            if is_inv:
                                raw_seq = tuple(REVERSE_TURNS[m] for m in reversed(raw_seq))
                            opt_sol = self.rewriter.optimize(raw_seq)
                            if not best_sol or len(opt_sol) < len(best_sol):
                                best_sol = opt_sol
                                if len(best_sol) <= target_cap:
                                    return best_sol
                if idx_ptr + 1 < len(bkt):
                    next_buckets.append(bkt)
            view_buckets = next_buckets
            idx_ptr += 1

        return best_sol

def test_hard20_comparison(limit: int = 100):
    orig_solver = SixWayGod20Solver()
    accel_solver = AcceleratedSixWayG1Solver("subspace_db/htm_g1_0to8_canon.npz")
    print(
        f"加速引擎就绪 | 0~{accel_solver.term_max_d}层 HTM-G1 O(1)终端表: "
        f"{len(accel_solver.g1_exact_path):,d} 条路径 (加载耗时 {accel_solver.term_init_ms:.1f} ms)\n",
        flush=True,
    )

    with open("cube_random100.txt", "r", encoding="utf-8") as f:
        seqs = [parse_standard_line(line) for line in f if parse_standard_line(line)][:limit]

    orig_lens, accel_lens = [], []
    orig_times, accel_times = [], []

    for idx, seq in enumerate(seqs, 1):
        st = apply_turns_vec(SOLVED_VEC, seq)

        t0 = time.perf_counter()
        s_orig = orig_solver.solve_six_way(st, time_budget_ms=600.0)
        dt0 = (time.perf_counter() - t0) * 1000

        t1 = time.perf_counter()
        s_accel = accel_solver.solve_six_way_accel(st, time_budget_ms=600.0)
        dt1 = (time.perf_counter() - t1) * 1000

        assert apply_turns_vec(st, s_accel) == SOLVED_VEC
        orig_lens.append(len(s_orig))
        accel_lens.append(len(s_accel))
        orig_times.append(dt0)
        accel_times.append(dt1)

        if idx <= 15 or idx % 10 == 0 or len(s_accel) <= 20:
            star = "★ 20步极限!" if len(s_accel) == 20 else ""
            print(
                f"  [{idx:3d}/{limit}] 原六路: {len(s_orig):2d}步({dt0:5.1f}ms) | "
                f"终端加速六路: {len(s_accel):2d}步({dt1:5.1f}ms) {star:<9} | {format_turns(s_accel)}",
                flush=True,
            )

    o20 = sum(1 for x in orig_lens if x <= 20)
    a20 = sum(1 for x in accel_lens if x <= 20)
    print("\n" + "=" * 84)
    print(f"【Hard-20 (`cube_random100.txt`) 终端表加速前后对比】")
    print(f"  1. 原六路黄金入口 G1    : 平均 {sum(orig_lens)/limit:.2f} 步 | 平均耗时 {sum(orig_times)/limit:5.1f} ms | 命中20步: {o20}/{limit} ({o20}%)")
    print(f"  2. 0~8层HTM终端加速六路 : 平均 {sum(accel_lens)/limit:.2f} 步 | 平均耗时 {sum(accel_times)/limit:5.1f} ms | 命中20步: {a20}/{limit} ({a20}%)")
    print("=" * 84)

if __name__ == "__main__":
    test_hard20_comparison(limit=100)
