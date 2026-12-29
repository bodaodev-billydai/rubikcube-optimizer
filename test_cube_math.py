#===test_cube_math.py===
"""
test_cube_math.py
魔方群论公理、对称变换逆元、及二进制编解码完整性自检套件。
（提炼自原 rubikcube1.py、rubikcubezipped.py 与 sample21 的断言验证）
"""

import random
from itertools import product
from cube_core import (
    SOLVED_CUBE,
    TURN_Q,
    MIRROR_X_TURNS,
    REVERSE_ROLL_IDS,
    ROLL_TURNS,
    joint,
    mirror_x,
    normalize_pair,
    reverse_cube,
    roll_cube,
    turn_cube,
)
from cube_codec import unzip_cube, zip_cube
from cube_symmetry import get_canonical_info, recover_from_canonical


def generate_random_cube() -> tuple:
    """生成随机合法排列魔方状态（用于群代数性质压力测试）。"""
    corners = list(range(8))
    random.shuffle(corners)
    corners = [pos + random.randrange(3) * 8 for pos in corners]

    edges = list(range(0, 24, 2))
    random.shuffle(edges)
    edges = [pos + random.randrange(2) for pos in edges]

    return (tuple(corners), tuple(edges))


def test_group_inverses_and_rolls(trials: int = 100):
    """验证逆元对合性 (S^-1)^-1 = S 以及 24 种旋转的 3阶/4阶循环与逆旋转表。"""
    for _ in range(trials):
        rc = generate_random_cube()
        assert reverse_cube(reverse_cube(rc)) == rc, "Reverse involution failed"

        for rid in range(24):
            r1 = roll_cube(rc, rid)
            r2 = roll_cube(r1, rid)
            r3 = roll_cube(r2, rid)
            r4 = roll_cube(r3, rid)
            assert rc == r3 or rc == r4, f"Roll {rid} order is neither 3 nor 4"

            inv_rid = REVERSE_ROLL_IDS[rid]
            assert roll_cube(r1, inv_rid) == rc, f"Inverse roll mismatch for {rid} <-> {inv_rid}"


def test_codec_roundtrip(trials: int = 50):
    """验证二进制压缩编码与解码的无损可逆性。"""
    for _ in range(trials):
        rc = generate_random_cube()
        z = zip_cube(rc)
        assert unzip_cube(z) == rc, f"Codec roundtrip failed for {rc}"


def test_canonical_and_path_recovery():
    """验证 3 步全排列空间下的 96 倍等价归约与坐标逆向还原（原 sample21 核心校验）。"""
    ts = tuple(turn_cube(SOLVED_CUBE, i) for i in range(12))

    # 验证单步互逆与镜像共轭
    for i in range(6):
        assert joint(ts[i * 2], ts[i * 2 + 1]) == SOLVED_CUBE
    for i in range(12):
        assert mirror_x(ts[i]) == ts[MIRROR_X_TURNS[i]]

    # 验证 12^3 = 1728 种三步组合的等价代表元恢复
    for i, j, k in product(range(12), repeat=3):
        c = joint(ts[i], ts[j], ts[k])
        zr, rid, is_rev, is_mir = get_canonical_info(c)
        eigen_cube = unzip_cube(zr)

        # 1. 状态恢复校验
        recovered = recover_from_canonical(eigen_cube, rid, is_rev, is_mir)
        assert recovered == c, f"State recovery failed for turns {(i, j, k)}"

        # 2. 路径平移归一校验
        assert normalize_pair(c, c) == SOLVED_CUBE


if __name__ == "__main__":
    test_group_inverses_and_rolls()
    test_codec_roundtrip()
    test_canonical_and_path_recovery()
    print("All group theory, symmetry, and codec assertions passed!")
