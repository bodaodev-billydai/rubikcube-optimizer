#===test_mitm.py===
import random
import time
from cube_core import SOLVED_VEC, UNTURN_TURN_IDS, apply_turns_vec, format_turns, parse_path_str
from cube_symmetry import KnownCubeDB

def random_scramble(length: int) -> tuple[int, ...]:
    seq = []
    last_face = -1
    for _ in range(length):
        tid = random.randrange(18)
        face = (tid // 2) if tid < 12 else (tid - 12)
        while face == last_face:
            tid = random.randrange(18)
            face = (tid // 2) if tid < 12 else (tid - 12)
        seq.append(tid)
        last_face = face
    return tuple(seq)

def main():
    t0 = time.perf_counter()
    db = KnownCubeDB(prefix="fin_")
    print(f"加载 {db.depth - 1} 层数据库完成，耗时 {(time.perf_counter() - t0)*1000:.1f} ms")
    # 1. 测试 8 步直接查表精确求解
    random.seed(100)
    s8 = random_scramble(8)
    vec8 = apply_turns_vec(SOLVED_VEC, s8)
    t1 = time.perf_counter()
    sol8 = db.solve_known_vec(vec8)
    print(f"\n[8步随机打乱] 打乱: {format_turns(s8)}")
    print(f"  直接查表最优解 ({len(sol8)}步): {format_turns(sol8)} | 耗时: {(time.perf_counter()-t1)*1000:.2f} ms")
    assert apply_turns_vec(vec8, sol8) == SOLVED_VEC
    # 2. 测试 12 步双向交汇全局最优求解 (8层库 + 4步前向交汇)
    s12 = random_scramble(12)
    vec12 = apply_turns_vec(SOLVED_VEC, s12)
    t2 = time.perf_counter()
    sol12 = db.solve_meet_in_middle(vec12, max_extra_steps=4)
    print(f"\n[12步随机打乱] 打乱: {format_turns(s12)}")
    print(f"  双向交汇最优解 ({len(sol12)}步): {format_turns(sol12)} | 耗时: {(time.perf_counter()-t2)*1000:.2f} ms")
    assert apply_turns_vec(vec12, sol12) == SOLVED_VEC
    # 3. 测试 28 步超长冗余路径全自动压榨 (滑动窗口 + 12步双向交汇后缀)
    naive_solve = tuple(UNTURN_TURN_IDS[t] for t in reversed(s12))
    detour = parse_path_str("RUrUru") + naive_solve[:6] + parse_path_str("LULul") + naive_solve[6:]
    scrambled_long = apply_turns_vec(SOLVED_VEC, tuple(UNTURN_TURN_IDS[t] for t in reversed(detour)))
    t3 = time.perf_counter()
    opt_long = db.optimize_full_path_mitm(detour, max_extra_steps=4)
    print(f"\n[23步绕路还原优化] 原始 ({len(detour)}步): {format_turns(detour)}")
    print(f"  全自动最优压缩 ({len(opt_long)}步): {format_turns(opt_long)} | 耗时: {(time.perf_counter()-t3)*1000:.2f} ms")
    assert apply_turns_vec(scrambled_long, opt_long) == SOLVED_VEC

if __name__ == "__main__":
    main()
