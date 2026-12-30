#===window9_optimizer.py===
import time
from cube_core import (
    SOLVED_VEC,
    UNTURN_TURN_IDS,
    apply_turns_vec,
    format_turns,
    parse_path_str,
)
from cube_symmetry import KnownCubeDB
from rule_rewriter import FastRuleRewriter

class LadderWindowOptimizer:
    def __init__(self, rules_file: str = "minimal_rules.json", db_prefix: str = "fin_"):
        t0 = time.perf_counter()
        self.rewriter = FastRuleRewriter(rules_file)
        self.db = KnownCubeDB(prefix=db_prefix)
        self.dead_9: set[bytes] = set()
        self.dead_10: set[bytes] = set()
        self.init_ms = (time.perf_counter() - t0) * 1000

    def _lookup_bounded(self, state: tuple[int, ...], max_level: int) -> int:
        from cube_symmetry import get_canonical_info_vec
        kz, _, _, _ = get_canonical_info_vec(state)
        limit = min(self.db.depth - 1, max_level)
        for lvl in range(limit + 1):
            if self.db._contains_in_level(lvl, kz):
                return lvl
        return -1

    def _run_single_window_pass(self, turns: list[int], window_size: int, max_search_level: int) -> tuple[list[int], bool]:
        n = len(turns)
        if n < window_size:
            return turns, False
        dead_cache = self.dead_9 if window_size == 9 else self.dead_10
        for i in range(n - window_size + 1):
            sub = tuple(turns[i : i + window_size])
            state = apply_turns_vec(SOLVED_VEC, sub)
            state_b = bytes(state)
            if state_b in dead_cache:
                continue
            dist = self._lookup_bounded(state, max_level=max_search_level)
            if 0 <= dist < window_size:
                solve_opt = self.db.solve_known_vec(state)
                if solve_opt is not None and len(solve_opt) < window_size:
                    forward_opt = [UNTURN_TURN_IDS[t] for t in reversed(solve_opt)]
                    turns[i : i + window_size] = forward_opt
                    turns = list(self.rewriter.optimize(tuple(turns)))
                    return turns, True
            dead_cache.add(state_b)
        return turns, False

    def optimize_ladder(self, turns: tuple[int, ...]) -> tuple[int, ...]:
        cur = list(self.rewriter.optimize(turns))
        has_lvl9 = (self.db.depth >= 10)
        while True:
            cur, hit1 = self._run_single_window_pass(cur, window_size=9, max_search_level=8)
            if hit1:
                continue
            if has_lvl9:
                cur, hit2 = self._run_single_window_pass(cur, window_size=10, max_search_level=9)
                if hit2:
                    continue
            break
        return tuple(cur)

def main():
    opt = LadderWindowOptimizer()
    print(f"双阶梯窗口优化器就绪 (可用深度: 0~{opt.db.depth - 1} 层 | 初始化耗时: {opt.init_ms:.1f} ms)\n")

    test_cases = [
        ("案例1: 经典 Y-Perm 速拧公式 (17步)", "FRuruRUrfRUrurFRf"),
        ("案例2: T-Perm + OLL 连续组合 (23步)", "RUrurFR2uruRUrfRUrUruFRf"),
        ("案例3: 首尾干扰 + 中间复杂交换子 (21步)", "R2UFRuruRUrfRUrurFRfuR2"),
        ("案例4: 36步超深打乱+多重绕路", "LLLLfufLLuddddurFUfdUBbRBBBBrDLLbDUd"),
        ("案例5: 连续两套跨公式组合 (28步)", "U2L2R2U2D2RUrUruFRfRUrurFR2uruRUrf"),
        ("案例6: Ja-Perm + T-Perm 连续双PLL (24步)", "lUFlU2rURuR2" + "RUrurFR2uruRUrf"),
    ]

    for name, f_str in test_cases:
        raw = parse_path_str(f_str)
        scrambled = apply_turns_vec(SOLVED_VEC, tuple(UNTURN_TURN_IDS[t] for t in reversed(raw)))
        assert apply_turns_vec(scrambled, raw) == SOLVED_VEC

        t0 = time.perf_counter()
        res = opt.optimize_ladder(raw)
        dt_ms = (time.perf_counter() - t0) * 1000

        assert apply_turns_vec(scrambled, res) == SOLVED_VEC, f"{name} 状态校验失败！"

        print(f"【{name}】")
        print(f"  原始路径 ({len(raw):2d} 步): {format_turns(raw)}")
        print(f"  双阶梯优 ({len(res):2d} 步): {format_turns(res)}")
        print(f"  缩短步数: {len(raw) - len(res):2d} 步 | 总耗时: {dt_ms:.2f} ms\n")

if __name__ == "__main__":
    main()
