#===bfs_builder.py===
"""
bfs_builder.py
BFS 逐层生成 96 倍对称归约状态库（原生 20 维扁平向量热路径）。
"""

from datetime import datetime
from itertools import chain
import time
from cube_core import SOLVED_VEC, UNTURN_TURN_IDS, reverse_vec
from cube_codec import (
    latest_known_level,
    open_storage,
    unbind_turns,
    unzip_vec,
    zip_vec,
)
from cube_symmetry import iter_next_vecs
from cube_numpy_fast import batch_canonical_with_turns_np

BATCH_SIZE = 4096

def _now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def init_level_zero(prefix: str = "fin_"):
    oz = zip_vec(SOLVED_VEC)
    with open_storage(prefix, "wb+") as wf:
        wf.set(0, 0, oz, 0)

def build_next_level(level: int, fin_prefix: str = "fin_", raw_prefix: str = "raw_"):
    with open_storage(fin_prefix, "rb") as rf:
        total_parents = rf.count(level)
    t_start = time.perf_counter()
    print(f"[{_now_str()}] === [Level {level} -> {level + 1}] Phase 1: Expanding {total_parents} states ===")
    with open_storage(fin_prefix, "rb") as rf, open_storage(raw_prefix, "wb+") as wr:
        n = 0
        buf = bytearray()
        pad = b"\x00" * 2
        batch_vecs = []
        batch_f = []
        batch_l = []
        f_out = wr._get_file(level + 1)
        def flush_batch():
            nonlocal n
            if not batch_vecs:
                return
            pairs = batch_canonical_with_turns_np(batch_vecs, batch_f, batch_l)
            for z1, t1 in pairs:
                buf.extend(z1.to_bytes(9, "little"))
                buf.extend(t1.to_bytes(2, "little"))
                buf.extend(pad)
            n += len(pairs)
            batch_vecs.clear()
            batch_f.clear()
            batch_l.clear()
        for idx, (z, t) in enumerate(rf.iter_all(level), 1):
            cur_vec = unzip_vec(z)
            first_turn, last_turn = unbind_turns(t)
            for _ in range(2):
                effective_last = last_turn if level > 0 else -1
                for nxt_vec, tid in iter_next_vecs(cur_vec, effective_last):
                    eff_first = tid if level == 0 else first_turn
                    batch_vecs.append(nxt_vec)
                    batch_f.append(eff_first)
                    batch_l.append(tid)
                    if len(batch_vecs) >= BATCH_SIZE:
                        flush_batch()
                cur_vec = reverse_vec(cur_vec)
                first_turn, last_turn = UNTURN_TURN_IDS[last_turn], UNTURN_TURN_IDS[first_turn]
            if idx % 10000 == 0 or idx == total_parents:
                flush_batch()
                f_out.write(buf)
                buf.clear()
                elapsed = time.perf_counter() - t_start
                print(f"[{_now_str()}]   Progress: {idx}/{total_parents} ({idx * 100 // total_parents}%) -> {n} raw records | {elapsed:.1f}s")
    print(f"[{_now_str()}] === [Level {level} -> {level + 1}] Phase 2: Deduplicating & sorting ({n} raw records) ===")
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
    total_sec = time.perf_counter() - t_start
    print(f"[{_now_str()}] === [Level {level + 1}] Done! Unique canonical states: {len(new_states)} (Total: {total_sec:.1f}s) ===\n")

def run_build(target_level: int = 6, fin_prefix: str = "fin_", raw_prefix: str = "raw_"):
    current = latest_known_level(fin_prefix)
    if current == 0:
        init_level_zero(fin_prefix)
        current = 1
    for lvl in range(current - 1, target_level):
        build_next_level(lvl, fin_prefix=fin_prefix, raw_prefix=raw_prefix)

if __name__ == "__main__":
    run_build(target_level=8)
