#===optimize_edge_macros.py===
import json
import time
from cube_core import (
    ROLL_TURNS,
    SOLVED_VEC,
    UNTURN_TURN_IDS,
    apply_turns_vec,
    format_turns,
    parse_path_str,
)
from god_ida_solver import GodAlgorithmIDASolver
from rule_rewriter import FastRuleRewriter

def _conjugate_seq(setup: tuple[int, ...], core: tuple[int, ...]) -> tuple[int, ...]:
    inv_setup = tuple(UNTURN_TURN_IDS[t] for t in reversed(setup))
    return setup + core + inv_setup

def optimize_seed_formula(ida: GodAlgorithmIDASolver, name: str, formula_str: str) -> tuple[int, ...]:
    raw = parse_path_str(formula_str)
    target_state = apply_turns_vec(SOLVED_VEC, raw)
    # 求解从 target_state 回到 SOLVED_VEC 的最短路径，取逆即为从 SOLVED_VEC 到达 target_state 的最短公式
    t0 = time.perf_counter()
    back_sol = ida.solve_optimal(target_state, max_bound=len(raw))
    dt_ms = (time.perf_counter() - t0) * 1000
    assert back_sol is not None
    opt_forward = tuple(UNTURN_TURN_IDS[t] for t in reversed(back_sol))
    assert apply_turns_vec(SOLVED_VEC, opt_forward) == target_state
    print(f"【{name}】")
    print(f"  原公式 ({len(raw):2d} 步): {format_turns(raw)}")
    print(f"  上帝最短 ({len(opt_forward):2d} 步): {format_turns(opt_forward)}  (净省 {len(raw) - len(opt_forward)} 步 | 耗时 {dt_ms:.1f} ms)\n")
    return opt_forward

def main():
    ida = GodAlgorithmIDASolver()
    rewriter = FastRuleRewriter("minimal_rules.json")
    print(f"公式炼丹炉就绪 (IDA* 初始化耗时: {ida.init_ms:.1f} ms)\n")

    seeds = [
        ("1. 双面协同 5 边循环 (用户原创)", "LrBlRd"),
        ("2. 纯 3 边循环 U-Perm", "RuRURURuruR2"),
        ("3. 双对换 H-Perm", "R2L2UR2L2U2R2L2U"),
        ("4. 邻对换 Z-Perm", "R2L2DR2L2UR2L2DR2L2U"),
        ("5. 纯双边翻公式 (原22步合成种子)", "R2fRFRFRfrfRL2dLDLDLdldL"),
    ]

    opt_seeds = {}
    for name, f_str in seeds:
        opt_seeds[name] = optimize_seed_formula(ida, name, f_str)

    # 利用优化后的最短纯双边翻种子 + 24旋转 + 2步共轭，重新生成全覆盖 66 种双棱翻转的紧凑宏表
    best_flip_seed = opt_seeds["5. 纯双边翻公式 (原22步合成种子)"]
    setups_2 = [()]
    for t1 in range(18):
        setups_2.append((t1,))
        f1 = (t1 // 2) if t1 < 12 else (t1 - 12)
        for t2 in range(18):
            f2 = (t2 // 2) if t2 < 12 else (t2 - 12)
            if f2 != f1:
                setups_2.append((t1, t2))

    flip_map: dict[tuple[int, ...], tuple[int, ...]] = {}
    for rid in range(24):
        rot_seed = tuple(ROLL_TURNS[rid][t] for t in best_flip_seed)
        for st in setups_2:
            cand = rewriter.optimize(_conjugate_seq(st, rot_seed))
            vec = apply_turns_vec(SOLVED_VEC, cand)
            if vec[:8] == SOLVED_VEC[:8] and all((vec[8 + i] >> 1) == i for i in range(12)):
                e_oris = tuple(vec[8 + i] & 1 for i in range(12))
                if sum(e_oris) == 2:
                    if e_oris not in flip_map or len(cand) < len(flip_map[e_oris]):
                        flip_map[e_oris] = cand

    avg_flip_len = sum(len(v) for v in flip_map.values()) / len(flip_map)
    print(f">>> 66 种双棱翻转宏表已全面瘦身！平均长度降至 {avg_flip_len:.2f} 步 (原平均 ~24 步) <<<")

    out_data = {
        "seeds": {k: format_turns(v) for k, v in opt_seeds.items()},
        "flips": [list(v) for v in sorted(flip_map.values(), key=len)],
    }
    with open("optimized_edge_macros.json", "w", encoding="utf-8") as f:
        json.dump(out_data, f, indent=2, ensure_ascii=False)
    print("已保存至 optimized_edge_macros.json！")

if __name__ == "__main__":
    main()
