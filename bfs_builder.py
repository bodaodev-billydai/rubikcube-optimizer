#===bfs_builder.py===
"""
bfs_builder.py
BFS 逐层生成 96 倍对称归约状态库（原生 20 维扁平向量热路径）。
"""

from itertools import chain
from cube_core import SOLVED_VEC, reverse_vec, UNTURN_TURN_IDS
from cube_codec import (
    bind_turns,
    latest_known_level,
    open_storage,
    unbind_turns,
    unzip_vec,
    zip_vec,
)
from cube_symmetry import iter_next_vecs
from cube_numpy_fast import get_canonical_with_turns_np as get_canonical_with_turns_vec


def init_level_zero(prefix: str = "fin_"):
    oz = zip_vec(SOLVED_VEC)
    with open_storage(prefix, "wb+") as wf:
        wf.set(0, 0, oz, 0)


def build_next_level(level: int, fin_prefix: str = "fin_", raw_prefix: str = "raw_"):
    total_parents = 0
    with open_storage(fin_prefix, "rb") as rf:
        total_parents = rf.count(level)
    print(f"=== [Level {level} -> {level + 1}] Phase 1: Expanding {total_parents} states ===")
    with open_storage(fin_prefix, "rb") as rf, open_storage(raw_prefix, "wb+") as wr:
        n = 0
        buf = bytearray()
        pad = b"\x00" * 2
        for idx, (z, t) in enumerate(rf.iter_all(level), 1):
            cur_vec = unzip_vec(z)
            first_turn, last_turn = unbind_turns(t)
            for _ in range(2):
                effective_last = last_turn if level > 0 else -1
                for nxt_vec, tid in iter_next_vecs(cur_vec, effective_last):
                    eff_first = tid if level == 0 else first_turn
                    z1, t1 = get_canonical_with_turns_vec(nxt_vec, bind_turns(eff_first, tid))
                    buf.extend(z1.to_bytes(9, "little"))
                    buf.extend(t1.to_bytes(2, "little"))
                    buf.extend(pad)
                    n += 1
                cur_vec = reverse_vec(cur_vec)
                first_turn, last_turn = UNTURN_TURN_IDS[last_turn], UNTURN_TURN_IDS[first_turn]
            if idx % 5000 == 0 or idx == total_parents:
                f = wr._get_file(level + 1)
                f.write(buf)
                buf.clear()
                print(f"  Progress: {idx}/{total_parents} ({idx * 100 // total_parents}%) -> {n} raw records")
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
        wf_file = wf._get_file(level + 1)
        out_buf = bytearray()
        pad = b"\x00" * 2
        for z, t in sorted(new_states.items()):
            out_buf.extend(z.to_bytes(9, "little"))
            out_buf.extend(t.to_bytes(2, "little"))
            out_buf.extend(pad)
        wf_file.write(out_buf)
    print(f"=== [Level {level + 1}] Done! Unique canonical states: {len(new_states)} ===\n")



def run_build(target_level: int = 6, fin_prefix: str = "fin_", raw_prefix: str = "raw_"):
    current = latest_known_level(fin_prefix)
    if current == 0:
        init_level_zero(fin_prefix)
        current = 1

    for lvl in range(current - 1, target_level):
        build_next_level(lvl, fin_prefix=fin_prefix, raw_prefix=raw_prefix)


if __name__ == "__main__":
    import time
    t0 = time.perf_counter()
    run_build(target_level=6)
    print(f"Elapsed: {time.perf_counter() - t0:.2f}s")
