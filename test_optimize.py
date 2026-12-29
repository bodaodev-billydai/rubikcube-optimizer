#===test_optimize.py===
"""
test_optimize.py
基于已生成的 6 层代表元数据库 (fin_cube_1..7.dat)，实测全路径滑动窗口 + 后缀最优化效果。
"""

import random
import time
from cube_core import (
    SOLVED_VEC,
    apply_turns_vec,
    format_turns,
    normalize_pair_vec,
    parse_path_str,
)
from cube_symmetry import KnownCubeDB


def make_redundant_solve_path(scramble_len: int, detour_pairs: int = 5) -> tuple[int, ...]:
    scramble = []
    last = -1
    for _ in range(scramble_len):
        tid = random.randrange(12)
        while last >= 0 and (tid ^ 1) == last:
            tid = random.randrange(12)
        scramble.append(tid)
        last = tid

    naive_solve = [tid ^ 1 for tid in reversed(scramble)]
    noisy_solve = list(naive_solve)
    for _ in range(detour_pairs):
        pos = random.randint(0, len(noisy_solve))
        move = random.randrange(12)
        if random.random() < 0.5:
            noisy_solve[pos:pos] = [move, move ^ 1]
        else:
            noisy_solve[pos:pos] = [move, move, move, move]

    return tuple(noisy_solve)


def verify_and_print_case(db: KnownCubeDB, title: str, raw_turns: tuple[int, ...]):
    scrambled_vec = apply_turns_vec(SOLVED_VEC, tuple(t ^ 1 for t in reversed(raw_turns)))
    assert apply_turns_vec(scrambled_vec, raw_turns) == SOLVED_VEC

    t0 = time.perf_counter()
    opt_turns = db.optimize_full_path(raw_turns)
    dt_ms = (time.perf_counter() - t0) * 1000

    assert apply_turns_vec(scrambled_vec, opt_turns) == SOLVED_VEC

    saved = len(raw_turns) - len(opt_turns)
    print(f"【{title}】")
    print(f"  原始路径 ({len(raw_turns):2d} 步): {format_turns(raw_turns)}")
    print(f"  优化结果 ({len(opt_turns):2d} 步): {format_turns(opt_turns)}")
    print(f"  压缩效果: 减少 {saved} 步 | 耗时: {dt_ms:.2f} ms\n")


def main():
    print("正在加载已知深度数据库...")
    t0 = time.perf_counter()
    db = KnownCubeDB(prefix="fin_")
    print(f"加载完成！当前可用深度: {db.depth - 1} 层 (耗时 {(time.perf_counter() - t0)*1000:.1f} ms)\n")

    detour_solve_4 = parse_path_str("lfuUUUr")
    verify_and_print_case(db, "测试1: 深度内冗余路径坍缩 (QTM 12操作度量)", detour_solve_4)

    random.seed(42)
    long_noisy_path = make_redundant_solve_path(scramble_len=20, detour_pairs=5)
    verify_and_print_case(db, "测试2: 超深打乱(20步) + 全路径滑动窗口与后缀压缩", long_noisy_path)

    state_a = apply_turns_vec(SOLVED_VEC, parse_path_str("RUF"))
    path_a_to_b = parse_path_str("LDllBBRRbb")
    state_b = apply_turns_vec(state_a, path_a_to_b)
    norm_target = normalize_pair_vec(state_a, state_b)
    assert apply_turns_vec(SOLVED_VEC, path_a_to_b) == norm_target
    opt_a_to_b = db.optimize_full_path(path_a_to_b)
    assert apply_turns_vec(state_a, opt_a_to_b) == state_b
    assert apply_turns_vec(SOLVED_VEC, opt_a_to_b) == norm_target

    print("【测试3: 任意两点 State A -> State B 路径优化】")
    print(f"  原始 A->B ({len(path_a_to_b):2d} 步): {format_turns(path_a_to_b)}")
    print(f"  优化 A->B ({len(opt_a_to_b):2d} 步): {format_turns(opt_a_to_b)}")
    print("  验证状态一致性: apply(A, opt_path) == B -> True\n")

if __name__ == "__main__":
    main()
