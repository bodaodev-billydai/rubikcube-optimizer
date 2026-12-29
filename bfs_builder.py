#===bfs_builder.py===
"""
bfs_builder.py
BFS 逐层生成 96 倍对称归约状态库，支持中断续算与进度日志。
"""

from itertools import chain
from cube_core import SOLVED_CUBE, reverse_cube
from cube_codec import (
    bind_turns,
    latest_known_level,
    open_storage,
    unbind_turns,
    unzip_cube,
    zip_cube,
)
from cube_symmetry import get_canonical_with_turns, iter_next_cubes


def init_level_zero(prefix: str = "fin_"):
    """初始化第 0 层（复原态）。"""
    oz = zip_cube(SOLVED_CUBE)
    with open_storage(prefix, "wb+") as wf:
        wf.set(0, 0, oz, 0)


def build_next_level(level: int, fin_prefix: str = "fin_", raw_prefix: str = "raw_"):
    """
    基于第 level 层已去重文件 (fin_cube_{level+1}.dat)，
    生成第 level + 1 层去重后的代表元文件 (fin_cube_{level+2}.dat)。
    """
    print(f"=== [Level {level} -> {level + 1}] Phase 1: Expanding raw states ===")
    with open_storage(fin_prefix, "rb") as rf, open_storage(raw_prefix, "wb+") as wr:
        n = 0
        for z, t in rf.iter_all(level):
            cur_cube = unzip_cube(z)
            first_turn, last_turn = unbind_turns(t)

            # 正向与逆向双路扩展
            for _ in range(2):
                effective_last = last_turn if level > 0 else -1
                for nxt_cube, tid in iter_next_cubes(cur_cube, effective_last):
                    eff_first = tid if level == 0 else first_turn
                    z1, t1 = get_canonical_with_turns(zip_cube(nxt_cube), bind_turns(eff_first, tid))
                    wr.set(level + 1, n, z1, t1)
                    n += 1
                cur_cube = reverse_cube(cur_cube)
                first_turn, last_turn = last_turn ^ 1, first_turn ^ 1

    print(f"=== [Level {level} -> {level + 1}] Phase 2: Deduplicating & sorting ({n} raw records) ===")
    with (
        open_storage(fin_prefix, "rb") as rf,
        open_storage(raw_prefix, "rb") as rr,
        open_storage(fin_prefix, "wb+") as wf,
    ):
        prev_states = {z for z, _ in chain(*(rf.iter_all(l) for l in range(level + 1)))}
        new_states = {}
        for z, t in rr.iter_all(level + 1):
            if z not in prev_states and z not in new_states:
                new_states[z] = t

        for idx, (z, t) in enumerate(sorted(new_states.items())):
            wf.set(level + 1, idx, z, t)

    print(f"=== [Level {level + 1}] Done! Unique canonical states: {len(new_states)} ===\n")


def run_build(target_level: int = 8, fin_prefix: str = "fin_", raw_prefix: str = "raw_"):
    """自动检测当前进度并续算至 target_level 层。"""
    current = latest_known_level(fin_prefix)
    if current == 0:
        init_level_zero(fin_prefix)
        current = 1

    for lvl in range(current - 1, target_level):
        build_next_level(lvl, fin_prefix=fin_prefix, raw_prefix=raw_prefix)


if __name__ == "__main__":
    # 示例：构建前 5 层代表元库（只需几秒即可验证全链路）
    run_build(target_level=5, fin_prefix="fin_", raw_prefix="raw_")
