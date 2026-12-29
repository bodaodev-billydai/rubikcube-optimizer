#===deep_peel_optimizer.py===
import time
from cube_core import (
    SOLVED_VEC,
    UNTURN_TURN_IDS,
    apply_turns_vec,
    format_turns,
    parse_path_str,
)
from hybrid_optimizer import HybridPathOptimizer

class DeepPeelOptimizer(HybridPathOptimizer):
    """在两级混合优化基础上，增加【双端内缩剥离】与【逐步去首后缀重搜】深度优化。"""

    def _query_shorter_equivalent(self, sub_turns: tuple[int, ...], max_extra_steps: int = 4) -> tuple[int, ...] | None:
        sub_len = len(sub_turns)
        if sub_len <= 2:
            return None
        # 先走微秒级规则重写快速探测
        rewritten = self.rewriter.optimize(sub_turns)
        if len(rewritten) < sub_len:
            return rewritten
        # 仅当子片段长度在 (数据库深度 + max_extra_steps) 范围内时，启动状态空间精确查找
        max_reach = (self.db.depth - 1) + max_extra_steps
        if sub_len > max_reach:
            return None
        state = apply_turns_vec(SOLVED_VEC, sub_turns)
        solve_opt = self.db.solve_meet_in_middle(state, max_extra_steps=max_extra_steps)
        if solve_opt is not None and len(solve_opt) < sub_len:
            # 将回到复原态的路径取逆，转为正向等价操作序列
            return tuple(UNTURN_TURN_IDS[t] for t in reversed(solve_opt))
        return None

    def _peel_both_ends_pass(self, turns: tuple[int, ...], max_extra_steps: int = 4) -> tuple[int, ...]:
        """阶段 A：从外向内交替剥离首尾步骤，探测中间子片段是否存在更短等价替换。"""
        cur = turns
        changed = True
        while changed:
            changed = False
            n = len(cur)
            # 按剥离总步数 trim = 0, 1, 2, ... 由浅入深探索（trim=0 即整条路径本身）
            for trim in range(0, n - 2):
                for left_trim in range(trim + 1):
                    right_trim = trim - left_trim
                    l_idx = left_trim
                    r_idx = n - right_trim
                    if r_idx - l_idx <= 2:
                        continue
                    sub = cur[l_idx:r_idx]
                    opt = self._query_shorter_equivalent(sub, max_extra_steps=max_extra_steps)
                    if opt is not None and len(opt) < len(sub):
                        cur = self.rewriter.optimize(cur[:l_idx] + opt + cur[r_idx:])
                        changed = True
                        break
                if changed:
                    break
        return cur

    def _trim_prefix_pass(self, turns: tuple[int, ...], max_extra_steps: int = 4) -> tuple[int, ...]:
        """阶段 B：依次去除首步骤 (1步, 2步, 3步...)，对剩余尾部反复尝试全局最短路径优化。"""
        cur = turns
        changed = True
        while changed:
            changed = False
            n = len(cur)
            for l_idx in range(1, n - 2):
                sub = cur[l_idx:]
                opt = self._query_shorter_equivalent(sub, max_extra_steps=max_extra_steps)
                if opt is not None and len(opt) < len(sub):
                    cur = self.rewriter.optimize(cur[:l_idx] + opt)
                    changed = True
                    break
        return cur

    def deep_optimize(self, turns: tuple[int, ...], max_extra_steps: int = 4) -> tuple[int, ...]:
        # 1. 基础两级混合优化打底
        base = self.optimize_turns(turns, max_extra_steps=max_extra_steps)
        # 2. 双端内缩剥离 + 逐步去首重搜，直到达到全局局部双不动点
        cur = base
        while True:
            after_both = self._peel_both_ends_pass(cur, max_extra_steps=max_extra_steps)
            after_prefix = self._trim_prefix_pass(after_both, max_extra_steps=max_extra_steps)
            if after_prefix == cur:
                break
            cur = after_prefix
        return cur

def main():
    t0 = time.perf_counter()
    opt = DeepPeelOptimizer()
    print(f"深度剥离优化器就绪 (当前数据库深度: {opt.db.depth - 1} 层 | 加载耗时: {(time.perf_counter()-t0)*1000:.1f} ms)\n")

    test_cases = [
        ("案例1: 首尾包裹式隐藏捷径 (首尾各加2步干扰 + 中间Y-Perm)", "R2U" + "FRuruRUrfRUrurFRf" + "uR2"),
        ("案例2: OLL + PLL 连续长公式 (23步)", "RUrUruFRfRUrurFR2uruRUrf"),
        ("案例3: 复杂Setup + 交换子 + 收尾干扰 (26步)", "F2U" + "RUrurFR2uruRUrf" + "F2RUrUru" + "dL"),
        ("案例4: 双层嵌套绕路长序列 (30步)", "L2B" + "FRuruRUrfRUrurFRf" + "RUrUru" + "bL2"),
    ]

    for name, f_str in test_cases:
        raw = parse_path_str(f_str)
        scrambled = apply_turns_vec(SOLVED_VEC, tuple(UNTURN_TURN_IDS[t] for t in reversed(raw)))
        assert apply_turns_vec(scrambled, raw) == SOLVED_VEC

        t1 = time.perf_counter()
        res_basic = opt.optimize_turns(raw, max_extra_steps=2)
        ms_basic = (time.perf_counter() - t1) * 1000

        t2 = time.perf_counter()
        res_deep = opt.deep_optimize(raw, max_extra_steps=2)
        ms_deep = (time.perf_counter() - t2) * 1000

        assert apply_turns_vec(scrambled, res_deep) == SOLVED_VEC, f"{name} 深度优化状态校验失败！"

        print(f"【{name}】")
        print(f"  原始公式 ({len(raw):2d} 步): {format_turns(raw)}")
        print(f"  基础优化 ({len(res_basic):2d} 步): {format_turns(res_basic)}  (耗时 {ms_basic:6.1f} ms)")
        print(f"  深度剥离 ({len(res_deep):2d} 步): {format_turns(res_deep)}  (耗时 {ms_deep:6.1f} ms | 额外再省 {len(res_basic) - len(res_deep)} 步)\n")

if __name__ == "__main__":
    main()

