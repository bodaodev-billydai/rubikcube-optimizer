#===tri_axis_god20_optimizer.py===
import json
import time
from cube_core import (
    REVERSE_ROLL_IDS,
    ROLL_TURNS,
    SOLVED_VEC,
    apply_turns_vec,
    format_turns,
    parse_path_str,
    roll_vec,
)
from kociemba_g1_solver import KociembaG1Solver
from overnight_god20_hunt import collect_multi_level_p1
from rule_rewriter import FastRuleRewriter

# 三个正交主轴对应的整体旋转编号 (0: U/D轴, 4: L/R轴, 1: F/B轴)
ORTHO_ROLL_IDS = (0, 4, 1)

class TriAxisGod20Solver:
    def __init__(self):
        self.base = KociembaG1Solver()
        self.rewriter = FastRuleRewriter("minimal_rules.json")

    def solve_tri_axis(
        self,
        state: tuple[int, ...],
        target_cap: int = 20,
        extra_depth: int = 2,
        cands_per_axis: int = 200,
        time_budget_ms: float = 800.0,
    ) -> tuple[int, ...]:
        """
        三轴向 (U/D, L/R, F/B) 并发收集多层级 G1 入口 + 动态上界剪枝，
        一旦达到 target_cap (<=20步) 立即早停返回。
        """
        t0 = time.perf_counter()
        best_sol = self.rewriter.optimize(self.base.solve(state))
        if len(best_sol) <= target_cap:
            return best_sol

        # 为三个正交轴分别收集候选入口，并按 (预估总下界, P1步长) 混合排序优先探索
        axis_tasks = []
        for rid in ORTHO_ROLL_IDS:
            rot_state = state if rid == 0 else roll_vec(state, rid)
            inv_tmap = ROLL_TURNS[REVERSE_ROLL_IDS[rid]]
            p1_list = collect_multi_level_p1(
                self.base, rot_state, extra_depth=extra_depth, max_cands=cands_per_axis
            )
            for p1 in p1_list:
                axis_tasks.append((len(p1), rid, rot_state, inv_tmap, p1))

        # 优先尝试 P1 更短的入口，快速收紧上界
        axis_tasks.sort(key=lambda x: x[0])

        for p1_len, rid, rot_state, inv_tmap, p1 in axis_tasks:
            if (time.perf_counter() - t0) * 1000 > time_budget_ms:
                break
            max_p2 = len(best_sol) - p1_len - 1
            if max_p2 < 0:
                continue

            g1_v = apply_turns_vec(rot_state, p1)
            p2 = self.base.solve_phase2(g1_v, max_p2=max_p2)
            if p2 is not None:
                raw_rot_sol = p1 + p2
                actual_sol = raw_rot_sol if rid == 0 else tuple(inv_tmap[m] for m in raw_rot_sol)
                opt_sol = self.rewriter.optimize(actual_sol)
                if len(opt_sol) < len(best_sol):
                    best_sol = opt_sol
                    if len(best_sol) <= target_cap:
                        break

        return best_sol

def benchmark_on_hard_cases(limit: int = 40):
    with open("hard_scrambles.json", "r", encoding="utf-8") as f:
        hard_list = json.load(f)[:limit]

    tri_solver = TriAxisGod20Solver()
    print(f"=== 三轴向 (U/D + L/R + F/B) 并发冲击 <=20步 硬骨头专项测试 (样本数: {len(hard_list)}) ===\n", flush=True)

    old_lens, new_lens, times = [], [], []
    for idx, item in enumerate(hard_list, 1):
        scramble = parse_path_str(item["scramble"])
        state = apply_turns_vec(SOLVED_VEC, scramble)
        old_steps = item["steps"]

        t0 = time.perf_counter()
        new_sol = tri_solver.solve_tri_axis(state, target_cap=20, extra_depth=2, cands_per_axis=250, time_budget_ms=1000.0)
        dt = (time.perf_counter() - t0) * 1000

        assert apply_turns_vec(state, new_sol) == SOLVED_VEC
        old_lens.append(old_steps)
        new_lens.append(len(new_sol))
        times.append(dt)

        tag = "★ 攻克 <=20步!" if len(new_sol) <= 20 else f"(-{old_steps - len(new_sol)}步)"
        print(f"[{idx:2d}/{len(hard_list)}] 原深搜: {old_steps}步 -> 三轴向并发: {len(new_sol):2d}步 {tag:<12} ({dt:6.1f} ms) | {format_turns(new_sol)}", flush=True)

    le20 = sum(1 for x in new_lens if x <= 20)
    print("\n" + "=" * 72)
    print(f"硬骨头专项攻坚总结 ({len(hard_list)} 组原本 >=22步样本):")
    print(f"  - 原单轴深度平均 : {sum(old_lens)/len(old_lens):.2f} 步")
    print(f"  - 三轴向并发平均 : {sum(new_lens)/len(new_lens):.2f} 步 (平均再削减 {(sum(old_lens)-sum(new_lens))/len(old_lens):.2f} 步)")
    print(f"  - 成功打入 <=20步 : {le20}/{len(hard_list)} ({le20*100/len(hard_list):.1f}%) | 平均耗时: {sum(times)/len(times):.1f} ms")

if __name__ == "__main__":
    benchmark_on_hard_cases(limit=40)
