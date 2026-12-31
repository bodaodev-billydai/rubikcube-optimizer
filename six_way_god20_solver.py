#===six_way_god20_solver.py===
import time
from cube_core import (
    REVERSE_ROLL_IDS,
    REVERSE_TURNS,
    ROLL_TURNS,
    SOLVED_VEC,
    apply_turns_vec,
    reverse_vec,
    roll_vec,
)
from kociemba_g1_solver import (
    KociembaG1Solver,
    MOVE_FACE,
    NEXT_P1,
    encode_flip,
    encode_p2_coords,
    encode_twist,
    encode_udslice,
)
from rule_rewriter import FastRuleRewriter

ORTHO_ROLL_IDS = (0, 4, 1)

class SixWayGod20Solver:
    def __init__(self, cache_path: str = "subspace_db/kociemba_tables.npz", rules_file: str = "minimal_rules.json"):
        t0 = time.perf_counter()
        self.base = KociembaG1Solver(cache_path=cache_path)
        self.rewriter = FastRuleRewriter(rules_file)
        self.init_ms = (time.perf_counter() - t0) * 1000

    def solve_fast_g1(self, state: tuple[int, ...]) -> tuple[int, ...]:
        """单轴基础 G1 求解（约 50~200ms 基准线）"""
        sol = self.base.solve(state)
        return self.rewriter.optimize(sol) if sol is not None else ()

    def _collect_p1_diverse(self, state: tuple[int, ...], extra_depth: int = 2, max_cands: int = 300) -> list[tuple[int, ...]]:
        tw0, fl0, sl0 = encode_twist(state), encode_flip(state), encode_udslice(state)
        if tw0 == 0 and fl0 == 0 and sl0 == self.base.solved_slice:
            return [()]

        sl_mv, tw_mv, fl_mv = self.base.slice_move, self.base.twist_move, self.base.flip_move
        st_d, sf_d = self.base.st_dist, self.base.sf_dist
        min_bound = max(st_d[sl0][tw0], sf_d[sl0][fl0])
        results = []

        for target_b in range(min_bound, min_bound + extra_depth + 1):
            # 为防止单层前几个子树占满名额，按比例分配每层采集上限
            layer_quota = max_cands if target_b == min_bound + extra_depth else (max_cands // 2)

            def dfs(sl: int, tw: int, fl: int, g: int, last_f: int, path: list[int]):
                if len(results) >= layer_quota:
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

    def solve_six_way(
        self,
        state: tuple[int, ...],
        target_cap: int = 20,
        extra_depth: int = 2,
        cands_per_view: int = 250,
        time_budget_ms: float = 1200.0,
    ) -> tuple[int, ...]:
        """
        6 路视角 (U/D, L/R, F/B 三轴 × 正反路径逆元) + 黄金 Phase 2 下界优先调度。
        """
        t0 = time.perf_counter()
        deadline = t0 + time_budget_ms / 1000.0
        best_sol = self.solve_fast_g1(state)
        if len(best_sol) <= target_cap:
            return best_sol

        cs_d, es_d = self.base.cp_sp_dist, self.base.ep8_sp_dist
        tasks = []

        # 构造 6 个正交+逆元视角
        views = [(False, state), (True, reverse_vec(state))]
        for is_inv, base_vec in views:
            for rid in ORTHO_ROLL_IDS:
                rot_vec = base_vec if rid == 0 else roll_vec(base_vec, rid)
                inv_tmap = ROLL_TURNS[REVERSE_ROLL_IDS[rid]]
                p1_list = self._collect_p1_diverse(rot_vec, extra_depth=extra_depth, max_cands=cands_per_view)

                for p1 in p1_list:
                    p1_len = len(p1)
                    if p1_len >= len(best_sol):
                        continue
                    g1_v = apply_turns_vec(rot_vec, p1)
                    cp, ep, sp = encode_p2_coords(g1_v)
                    h_p2 = max(cs_d[cp][sp], es_d[ep][sp])
                    est_total = p1_len + h_p2
                    if est_total < len(best_sol):
                        tasks.append((est_total, p1_len, is_inv, rid, inv_tmap, g1_v, p1))

        # 核心调度：严格按 (预估总步数下界 est_total, P1长度) 升序优先搜索黄金入口
        tasks.sort(key=lambda x: (x[0], x[1]))

        for est_total, p1_len, is_inv, rid, inv_tmap, g1_v, p1 in tasks:
            if est_total >= len(best_sol):
                break
            if (time.perf_counter() - t0) * 1000 > time_budget_ms:
                break

            max_p2 = len(best_sol) - p1_len - 1
            if max_p2 < 0:
                continue

            p2 = self.base.solve_phase2(g1_v, max_p2=max_p2, deadline=deadline)
            if p2 is not None:
                raw_seq = p1 + p2
                if rid != 0:
                    raw_seq = tuple(inv_tmap[m] for m in raw_seq)
                if is_inv:
                    raw_seq = tuple(REVERSE_TURNS[m] for m in reversed(raw_seq))
                opt_sol = self.rewriter.optimize(raw_seq)
                if len(opt_sol) < len(best_sol):
                    best_sol = opt_sol
                    if len(best_sol) <= target_cap:
                        break

        return best_sol
