#===bfs_builder.py===
"""
bfs_builder.py
BFS 逐层生成 96 倍对称归约状态库（原生 20 维扁平向量热路径）。
"""
from datetime import datetime
import os
import shutil
import time
import numpy as np
from cube_core import SOLVED_VEC, UNTURN_TURN_IDS, reverse_vec
from cube_codec import (
    RECORD_STRIDE,
    latest_known_level,
    level_filename,
    open_storage,
    unbind_turns,
    unzip_vec,
    zip_vec,
)
from cube_symmetry import iter_next_vecs
from cube_numpy_fast import batch_canonical_with_turns_np
BATCH_SIZE = 8192
NUM_BUCKETS = 256
REC_DTYPE = np.dtype([("low", "<u8"), ("high", "u1"), ("turn", "<u2"), ("pad", "u1", 2)])
def _now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
def index_filename(level: int, prefix: str = "fin_") -> str:
    return f"{prefix}cube_{level + 1}.idx"
def init_level_zero(prefix: str = "fin_"):
    oz = zip_vec(SOLVED_VEC)
    with open_storage(prefix, "wb+") as wf:
        wf.set(0, 0, oz, 0)
    bounds = np.ones(257, dtype=np.int64)
    bounds[0] = 0
    bounds.tofile(index_filename(0, prefix))
def _expand_to_buckets(level: int, fin_prefix: str, bucket_dir: str, t_start: float) -> int:
    if os.path.exists(bucket_dir):
        shutil.rmtree(bucket_dir)
    os.makedirs(bucket_dir, exist_ok=True)
    with open_storage(fin_prefix, "rb") as rf:
        total_parents = rf.count(level)
    print(f"[{_now_str()}] === [Level {level} -> {level + 1}] Phase 1: Expanding {total_parents} states into {NUM_BUCKETS} disk buckets ===")
    bucket_files = [open(os.path.join(bucket_dir, f"b_{b:03d}.bin"), "wb") for b in range(NUM_BUCKETS)]
    bucket_bufs = [bytearray() for _ in range(NUM_BUCKETS)]
    pad = b"\x00" * 2
    batch_vecs, batch_f, batch_l = [], [], []
    total_raw = 0
    def flush_batch():
        nonlocal total_raw
        if not batch_vecs:
            return
        pairs = batch_canonical_with_turns_np(batch_vecs, batch_f, batch_l)
        for z1, t1 in pairs:
            hi = (z1 >> 64) & 0xFF
            buf = bucket_bufs[hi]
            buf.extend(z1.to_bytes(9, "little"))
            buf.extend(t1.to_bytes(2, "little"))
            buf.extend(pad)
        total_raw += len(pairs)
        batch_vecs.clear()
        batch_f.clear()
        batch_l.clear()
    def flush_io_buffers():
        for b in range(NUM_BUCKETS):
            if bucket_bufs[b]:
                bucket_files[b].write(bucket_bufs[b])
                bucket_bufs[b].clear()
    try:
        with open_storage(fin_prefix, "rb") as rf:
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
                if idx % 25000 == 0 or idx == total_parents:
                    flush_batch()
                    flush_io_buffers()
                    elapsed = time.perf_counter() - t_start
                    print(f"[{_now_str()}]   Progress: {idx}/{total_parents} ({idx * 100 // total_parents}%) -> {total_raw} raw | {elapsed:.1f}s")
    finally:
        flush_batch()
        flush_io_buffers()
        for f in bucket_files:
            f.close()
    return total_raw

def _load_prev_bucket_lows(level: int, fin_prefix: str, bucket_id: int) -> np.ndarray:
    """仅加载第 level 层与 level-1 层在当前桶 (high == bucket_id) 内的有序 uint64 数组用于去重。"""
    arrays = []
    for prev_lvl in range(max(0, level - 1), level + 1):
        fn = level_filename(prev_lvl, fin_prefix)
        if not os.path.exists(fn):
            continue
        mm = np.memmap(fn, dtype=REC_DTYPE, mode="r")
        idx_fn = index_filename(prev_lvl, fin_prefix)
        if os.path.exists(idx_fn):
            bounds = np.fromfile(idx_fn, dtype=np.int64)
            s, e = int(bounds[bucket_id]), int(bounds[bucket_id + 1])
        else:
            highs = mm["high"]
            s = int(np.searchsorted(highs, bucket_id, side="left"))
            e = int(np.searchsorted(highs, bucket_id, side="right"))
        if s < e:
            arrays.append(np.array(mm["low"][s:e], copy=True))
        del mm
    if not arrays:
        return np.empty(0, dtype=np.uint64)
    return np.unique(np.concatenate(arrays))
def build_next_level(level: int, fin_prefix: str = "fin_", raw_prefix: str = "raw_"):
    t_start = time.perf_counter()
    bucket_dir = f"{raw_prefix}buckets_lvl_{level + 1}"
    total_raw = _expand_to_buckets(level, fin_prefix, bucket_dir, t_start)
    print(f"[{_now_str()}] === [Level {level} -> {level + 1}] Phase 2: External bucket deduplication ({total_raw} raw) ===")
    out_fn = level_filename(level + 1, fin_prefix)
    idx_fn = index_filename(level + 1, fin_prefix)
    bounds = np.zeros(NUM_BUCKETS + 1, dtype=np.int64)
    total_unique = 0
    with open(out_fn, "wb") as fout:
        for b in range(NUM_BUCKETS):
            b_fn = os.path.join(bucket_dir, f"b_{b:03d}.bin")
            if os.path.exists(b_fn) and os.path.getsize(b_fn) > 0:
                raw_recs = np.fromfile(b_fn, dtype=REC_DTYPE)
                # 1. 按 low 字段升序排列并利用 np.unique 极速去除本桶内部重复
                order = np.argsort(raw_recs["low"], kind="mergesort")
                sorted_recs = raw_recs[order]
                uniq_lows, uniq_idx = np.unique(sorted_recs["low"], return_index=True)
                dedup_recs = sorted_recs[uniq_idx]
                # 2. 剔除已在第 level 层或 level-1 层出现过的状态
                prev_lows = _load_prev_bucket_lows(level, fin_prefix, b)
                if len(prev_lows) > 0 and len(uniq_lows) > 0:
                    keep_mask = ~np.isin(uniq_lows, prev_lows, assume_unique=True)
                    dedup_recs = dedup_recs[keep_mask]
                if len(dedup_recs) > 0:
                    fout.write(dedup_recs.tobytes())
                    total_unique += len(dedup_recs)
            bounds[b + 1] = total_unique
            if (b + 1) % 64 == 0:
                elapsed = time.perf_counter() - t_start
                print(f"[{_now_str()}]   Merged buckets: {b + 1}/{NUM_BUCKETS} -> {total_unique} unique | {elapsed:.1f}s")
    bounds.tofile(idx_fn)
    shutil.rmtree(bucket_dir, ignore_errors=True)
    total_sec = time.perf_counter() - t_start
    print(f"[{_now_str()}] === [Level {level + 1}] Done! Unique canonical states: {total_unique} (Total: {total_sec:.1f}s) ===\n")
def run_build(target_level: int = 9, fin_prefix: str = "fin_", raw_prefix: str = "raw_"):
    current = latest_known_level(fin_prefix)
    if current == 0:
        init_level_zero(fin_prefix)
        current = 1
    for lvl in range(current - 1, target_level):
        build_next_level(lvl, fin_prefix=fin_prefix, raw_prefix=raw_prefix)
if __name__ == "__main__":
    run_build(target_level=9)

