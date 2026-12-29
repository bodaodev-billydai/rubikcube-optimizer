#===rule_rewriter.py===
import json
import time
from cube_core import SOLVED_VEC, UNTURN_TURN_IDS, apply_turns_vec, format_turns, parse_path_str

class FastRuleRewriter:
    def __init__(self, rules_file: str = "minimal_rules.json"):
        t0 = time.perf_counter()
        with open(rules_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        raw_table: dict[str, str] = data["expanded_lookup_table"]
        self.rules_by_len: dict[int, dict[tuple[int, ...], tuple[int, ...]]] = {}
        for bad_str, good_str in raw_table.items():
            b_tup = parse_path_str(bad_str)
            g_tup = parse_path_str(good_str) if good_str else ()
            r_len = len(b_tup)
            self.rules_by_len.setdefault(r_len, {})[b_tup] = g_tup
        # 自动补全全部 6 个面的长度为 2 同面合并/抵消规则 (共 6 * 9 = 54 条)
        len2_map = self.rules_by_len.setdefault(2, {})
        for face in range(6):
            cw, ccw, half = face * 2, face * 2 + 1, 12 + face
            len2_map[(cw, ccw)] = ()
            len2_map[(ccw, cw)] = ()
            len2_map[(half, half)] = ()
            len2_map[(cw, cw)] = (half,)
            len2_map[(ccw, ccw)] = (half,)
            len2_map[(cw, half)] = (ccw,)
            len2_map[(half, cw)] = (ccw,)
            len2_map[(ccw, half)] = (cw,)
            len2_map[(half, ccw)] = (cw,)
        self.sorted_lengths = sorted(self.rules_by_len.keys())
        self.load_ms = (time.perf_counter() - t0) * 1000

    def optimize(self, turns: tuple[int, ...]) -> tuple[int, ...]:
        seq = list(turns)
        changed = True
        while changed:
            changed = False
            n = len(seq)
            for r_len in self.sorted_lengths:
                if r_len > n:
                    break
                table = self.rules_by_len[r_len]
                for i in range(n - r_len + 1):
                    sub = tuple(seq[i : i + r_len])
                    if sub in table:
                        seq[i : i + r_len] = list(table[sub])
                        changed = True
                        break
                if changed:
                    break
        return tuple(seq)

def main():
    rewriter = FastRuleRewriter("minimal_rules.json")
    print(f"加载 {sum(len(v) for v in rewriter.rules_by_len.values())} 条展开规则完成，耗时 {rewriter.load_ms:.1f} ms\n")
    test_cases = [
        ("基础同面与对面冗余", "lfuUUUrUDu"),
        ("36步超深打乱+多重绕路", "LLLLfufLLuddddurFUfdUBbRBBBBrDLLbDUd"),
        ("Y-Perm (17步速拧公式)", "FRuruRUrfRUrurFRf"),
        ("长度6非平凡交换子捷径测试", "U2L2R2U2D2" + "RUrurFR2uruRUrf"),
    ]
    for name, f_str in test_cases:
        raw_turns = parse_path_str(f_str)
        scrambled = apply_turns_vec(SOLVED_VEC, tuple(UNTURN_TURN_IDS[t] for t in reversed(raw_turns)))
        t0 = time.perf_counter()
        opt_turns = rewriter.optimize(raw_turns)
        dt_us = (time.perf_counter() - t0) * 1_000_000
        assert apply_turns_vec(scrambled, opt_turns) == SOLVED_VEC, f"{name} 状态校验失败！"
        print(f"【{name}】")
        print(f"  原始 ({len(raw_turns):2d} 步): {format_turns(raw_turns)}")
        print(f"  重写 ({len(opt_turns):2d} 步): {format_turns(opt_turns)}")
        print(f"  缩短 {len(raw_turns) - len(opt_turns)} 步 | 纯序列重写耗时: {dt_us:.1f} μs (微秒)\n")

if __name__ == "__main__":
    main()
