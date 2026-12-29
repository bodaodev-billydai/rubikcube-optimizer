#===test_cfop_opt.py===
import time
from cube_core import SOLVED_VEC, UNTURN_TURN_IDS, apply_turns_vec, format_turns, parse_path_str
from cube_symmetry import KnownCubeDB

def test_formula(db: KnownCubeDB, name: str, formula_str: str):
    turns = parse_path_str(formula_str)
    # 构造该公式对应的目标状态：从复原态执行逆公式即得待还原状态
    scrambled = apply_turns_vec(SOLVED_VEC, tuple(UNTURN_TURN_IDS[t] for t in reversed(turns)))
    assert apply_turns_vec(scrambled, turns) == SOLVED_VEC
    t0 = time.perf_counter()
    opt_turns = db.optimize_full_path_mitm(turns, max_extra_steps=4)
    dt_ms = (time.perf_counter() - t0) * 1000
    assert apply_turns_vec(scrambled, opt_turns) == SOLVED_VEC, f"{name} 优化后状态不一致！"
    saved = len(turns) - len(opt_turns)
    print(f"【{name}】")
    print(f"  人类速拧公式 ({len(turns):2d} 步): {format_turns(turns)}")
    print(f"  上帝视角最优 ({len(opt_turns):2d} 步): {format_turns(opt_turns)}")
    print(f"  压缩收益: 减少 {saved} 步 | 耗时: {dt_ms:.1f} ms\n")

def main():
    t0 = time.perf_counter()
    db = KnownCubeDB(prefix="fin_")
    print(f"加载 {db.depth - 1} 层数据库完成，耗时 {(time.perf_counter() - t0)*1000:.1f} ms\n")
    cases = [
        ("PLL - T-Perm (经典顺手公式)", "RUrurFR2uruRUrf"),
        ("PLL - Y-Perm (经典17步公式)", "FRuruRUrfRUrurFRf"),
        ("PLL - Ja-Perm (邻角邻棱换)", "lUFlU2rURuR2"),
        ("OLL + PLL 连续组合 (隐藏跨公式抵消)", "RUrUruFRf" + "RUrurFR2uruRUrf"),
        ("带冗余Setup的复杂交换子组合 (22步)", "F2RUrurFR2uruRUrfF2" + "RUrUru"),
    ]
    for name, f_str in cases:
        test_formula(db, name, f_str)

if __name__ == "__main__":
    main()
