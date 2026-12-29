#===hybrid_optimizer.py===
import time
from cube_core import SOLVED_VEC, UNTURN_TURN_IDS, apply_turns_vec, format_turns, parse_path_str
from cube_symmetry import KnownCubeDB
from rule_rewriter import FastRuleRewriter

class HybridPathOptimizer:
    """两级混合魔方路径优化器：微秒级极小规则重写 + 8层全状态数据库双向交汇收尾。"""

    def __init__(self, rules_file: str = "minimal_rules.json", db_prefix: str = "fin_"):
        t0 = time.perf_counter()
        self.rewriter = FastRuleRewriter(rules_file)
        self.db = KnownCubeDB(prefix=db_prefix)
        self.init_ms = (time.perf_counter() - t0) * 1000

    def optimize_str(self, formula_str: str, max_extra_steps: int = 4) -> str:
        turns = parse_path_str(formula_str)
        opt_turns = self.optimize_turns(turns, max_extra_steps=max_extra_steps)
        return format_turns(opt_turns)

    def optimize_turns(self, turns: tuple[int, ...], max_extra_steps: int = 4) -> tuple[int, ...]:
        # 第一级：微秒级纯序列极小规则重写（消除所有 <=6 步局部冗余与环路）
        stage1 = self.rewriter.optimize(turns)
        # 第二级：利用 8 层全状态库 + 双向交汇消除大尺度后缀冗余
        stage2 = self.db.optimize_full_path_mitm(stage1, max_extra_steps=max_extra_steps)
        # 收尾：若第二级拼接处产生新的相邻可合并操作，再用微秒级重写扫一遍
        return self.rewriter.optimize(stage2)

def main():
    opt = HybridPathOptimizer()
    print(f"两级混合引擎初始化完成 (规则数: 39,660 | 数据库深度: {opt.db.depth - 1}层 | 耗时: {opt.init_ms:.1f} ms)\n")
    samples = [
        ("36步超长打乱+多重绕路", "LLLLfufLLuddddurFUfdUBbRBBBBrDLLbDUd"),
        ("Y-Perm (17步速拧公式)", "FRuruRUrfRUrurFRf"),
        ("长度6交换子 + OLL + PLL 混合长序列", "U2L2R2U2D2RUrUruFRfRUrurFR2uruRUrf"),
    ]
    for title, f_str in samples:
        raw = parse_path_str(f_str)
        scrambled = apply_turns_vec(SOLVED_VEC, tuple(UNTURN_TURN_IDS[t] for t in reversed(raw)))
        t0 = time.perf_counter()
        res = opt.optimize_turns(raw, max_extra_steps=4)
        dt_ms = (time.perf_counter() - t0) * 1000
        assert apply_turns_vec(scrambled, res) == SOLVED_VEC
        print(f"【{title}】")
        print(f"  原始 ({len(raw):2d} 步): {format_turns(raw)}")
        print(f"  最终 ({len(res):2d} 步): {format_turns(res)}")
        print(f"  净缩减: {len(raw) - len(res):2d} 步 | 总耗时: {dt_ms:.2f} ms\n")

if __name__ == "__main__":
    main()
