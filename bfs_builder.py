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
MAX_PARENTS_PER_WAVE = 50_000_000
REC_DTYPE = np.dtype([("low", "<u8"), ("high", "u1"), ("turn", "<u2"), ("pad", "u1", 2)])
SUB_SPLIT_THRESHOLD = 4_000_000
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
def _expand_wave_to_buckets(
    level: int,
    fin_prefix: str,
    bucket_dir: str,
    wave_start: int,
    wave_end: int,
    t_start: float,
) -> int:
    os.makedirs(bucket_dir, exist_ok=True)
    ckpt_file = os.path.join(bucket_dir, "checkpoint.txt")
    resume_idx = wave_start
    if os.path.exists(ckpt_file):
        with open(ckpt_file, "r", encoding="utf-8") as cf:
            saved = cf.read().strip()
            if saved.isdigit():
                resume_idx = max(wave_start, min(wave_end, int(saved)))
        print(f"[{_now_str()}]   [层内断点恢复] 从父节点序号 {resume_idx} / {wave_end} 继续扩展...")
    # 对齐截断所有桶文件至 RECORD_STRIDE (13字节) 整数倍，防止异常中断产生残缺记录
    for b in range(NUM_BUCKETS):
        b_fn = os.path.join(bucket_dir, f"b_{b:03d}.bin")
        if os.path.exists(b_fn):
            sz = os.path.getsize(b_fn)
            aligned = (sz // RECORD_STRIDE) * RECORD_STRIDE
            if aligned != sz:
                os.truncate(b_fn, aligned)
    bucket_files = [open(os.path.join(bucket_dir, f"b_{b:03d}.bin"), "ab") for b in range(NUM_BUCKETS)]
    bucket_bufs = [bytearray() for _ in range(NUM_BUCKETS)]
    pad = b"\x00" * 2
    batch_vecs, batch_f, batch_l = [], [], []
    wave_raw = 0
    def flush_batch():
        nonlocal wave_raw
        if not batch_vecs:
            return
        pairs = batch_canonical_with_turns_np(batch_vecs, batch_f, batch_l)
        for z1, t1 in pairs:
            hi = (z1 >> 64) & 0xFF
            buf = bucket_bufs[hi]
            buf.extend(z1.to_bytes(9, "little"))
            buf.extend(t1.to_bytes(2, "little"))
            buf.extend(pad)
        wave_raw += len(pairs)
        batch_vecs.clear()
        batch_f.clear()
        batch_l.clear()
    def flush_io_and_ckpt(current_idx: int):
        for b in range(NUM_BUCKETS):
            if bucket_bufs[b]:
                bucket_files[b].write(bucket_bufs[b])
                bucket_files[b].flush()
                bucket_bufs[b].clear()
        with open(ckpt_file, "w", encoding="utf-8") as cf:
            cf.write(str(current_idx))
    parent_fn = level_filename(level, fin_prefix)
    try:
        with open(parent_fn, "rb") as pf:
            pf.seek(resume_idx * RECORD_STRIDE, os.SEEK_SET)
            for idx in range(resume_idx + 1, wave_end + 1):
                raw_state = pf.read(9)
                if not raw_state or len(raw_state) < 9:
                    break
                z = int.from_bytes(raw_state, "little")
                t = int.from_bytes(pf.read(2), "little")
                pf.read(RECORD_STRIDE - 11)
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
                if idx % 25000 == 0 or idx == wave_end:
                    flush_batch()
                    flush_io_and_ckpt(idx)
                    elapsed = time.perf_counter() - t_start
                    done_in_wave = idx - wave_start
                    total_in_wave = wave_end - wave_start
                    print(f"[{_now_str()}]   Progress: {idx}/{wave_end} ({done_in_wave * 100 // total_in_wave}%) -> +{wave_raw} raw | {elapsed:.1f}s")
    finally:
        flush_batch()
        for b in range(NUM_BUCKETS):
            if bucket_bufs[b]:
                bucket_files[b].write(bucket_bufs[b])
                bucket_bufs[b].clear()
            bucket_files[b].close()
    return wave_raw
def _load_known_bucket_lows(level: int, fin_prefix: str, partial_fn: str, partial_idx_fn: str, bucket_id: int) -> np.ndarray:
    """加载第 level 层、level-1 层以及本层前序波次中 bucket_id 桶的有序 uint64，用于增量去重。"""
    arrays = []
    sources = [
        (level_filename(max(0, level - 1), fin_prefix), index_filename(max(0, level - 1), fin_prefix)),
        (level_filename(level, fin_prefix), index_filename(level, fin_prefix)),
    ]
    if os.path.exists(partial_fn):
        sources.append((partial_fn, partial_idx_fn))
    seen_fns = set()
    for fn, idx_fn in sources:
        if fn in seen_fns or not os.path.exists(fn) or os.path.getsize(fn) == 0:
            continue
        seen_fns.add(fn)
        mm = np.memmap(fn, dtype=REC_DTYPE, mode="r")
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
def _dedup_chunk(recs: np.ndarray, known_lows: np.ndarray) -> np.ndarray:
    if len(recs) == 0:
        return recs
    order = np.argsort(recs["low"], kind="mergesort")
    sorted_recs = recs[order]
    uniq_lows, uniq_idx = np.unique(sorted_recs["low"], return_index=True)
    dedup_recs = sorted_recs[uniq_idx]
    if len(known_lows) > 0 and len(uniq_lows) > 0:
        keep_mask = ~np.isin(uniq_lows, known_lows, assume_unique=True)
        dedup_recs = dedup_recs[keep_mask]
    return dedup_recs
def _dedup_large_bucket_subbuckets(b_fn: str, known_lows: np.ndarray) -> np.ndarray:
    sub_dir = b_fn + "_sub"
    if os.path.exists(sub_dir):
        shutil.rmtree(sub_dir)
    os.makedirs(sub_dir, exist_ok=True)
    sub_files = [open(os.path.join(sub_dir, f"s_{sb:03d}.bin"), "wb") for sb in range(256)]
    try:
        mm = np.memmap(b_fn, dtype=REC_DTYPE, mode="r")
        total = len(mm)
        step = 2_000_000
        for start in range(0, total, step):
            chunk = mm[start : start + step]
            sub_ids = (chunk["low"] >> np.uint64(56)).astype(np.uint8)
            order = np.argsort(sub_ids, kind="mergesort")
            sorted_chunk = chunk[order]
            sorted_ids = sub_ids[order]
            splits = np.searchsorted(sorted_ids, np.arange(257, dtype=np.uint16))
            for sb in range(256):
                s, e = int(splits[sb]), int(splits[sb + 1])
                if s < e:
                    sub_files[sb].write(sorted_chunk[s:e].tobytes())
        del mm
    finally:
        for f in sub_files:
            f.close()
    res_parts = []
    for sb in range(256):
        s_fn = os.path.join(sub_dir, f"s_{sb:03d}.bin")
        if os.path.exists(s_fn) and os.path.getsize(s_fn) > 0:
            sub_recs = np.fromfile(s_fn, dtype=REC_DTYPE)
            lo_min = np.uint64(sb) << np.uint64(56)
            lo_max = np.uint64(sb + 1) << np.uint64(56) if sb < 255 else np.uint64(0xFFFFFFFFFFFFFFFF)
            ps = int(np.searchsorted(known_lows, lo_min, side="left"))
            pe = int(np.searchsorted(known_lows, lo_max, side="right" if sb == 255 else "left"))
            dedup = _dedup_chunk(sub_recs, known_lows[ps:pe])
            if len(dedup) > 0:
                res_parts.append(dedup)
    shutil.rmtree(sub_dir, ignore_errors=True)
    if not res_parts:
        return np.empty(0, dtype=REC_DTYPE)
    return np.concatenate(res_parts)
def _merge_wave_into_partial(
    level: int,
    fin_prefix: str,
    bucket_dir: str,
    partial_fn: str,
    partial_idx_fn: str,
    t_start: float,
) -> int:
    next_partial_fn = partial_fn + ".next"
    next_idx_fn = partial_idx_fn + ".next"
    bounds = np.zeros(NUM_BUCKETS + 1, dtype=np.int64)
    total_unique = 0
    has_prev_partial = os.path.exists(partial_fn) and os.path.getsize(partial_fn) > 0
    prev_mm = np.memmap(partial_fn, dtype=REC_DTYPE, mode="r") if has_prev_partial else None
    prev_bounds = np.fromfile(partial_idx_fn, dtype=np.int64) if has_prev_partial else None
    try:
        with open(next_partial_fn, "wb") as fout:
            for b in range(NUM_BUCKETS):
                prev_part_recs = np.empty(0, dtype=REC_DTYPE)
                if has_prev_partial:
                    ps, pe = int(prev_bounds[b]), int(prev_bounds[b + 1])
                    if ps < pe:
                        prev_part_recs = np.array(prev_mm[ps:pe], copy=True)
                new_recs = np.empty(0, dtype=REC_DTYPE)
                b_fn = os.path.join(bucket_dir, f"b_{b:03d}.bin")
                if os.path.exists(b_fn) and os.path.getsize(b_fn) > 0:
                    num_recs = os.path.getsize(b_fn) // RECORD_STRIDE
                    known_lows = _load_known_bucket_lows(level, fin_prefix, partial_fn, partial_idx_fn, b)
                    if num_recs > SUB_SPLIT_THRESHOLD:
                        new_recs = _dedup_large_bucket_subbuckets(b_fn, known_lows)
                    else:
                        raw_recs = np.fromfile(b_fn, dtype=REC_DTYPE)
                        new_recs = _dedup_chunk(raw_recs, known_lows)
                if len(prev_part_recs) > 0 and len(new_recs) > 0:
                    merged = np.concatenate([prev_part_recs, new_recs])
                    merged = merged[np.argsort(merged["low"], kind="mergesort")]
                elif len(prev_part_recs) > 0:
                    merged = prev_part_recs
                else:
                    merged = new_recs
                if len(merged) > 0:
                    fout.write(merged.tobytes())
                    total_unique += len(merged)
                bounds[b + 1] = total_unique
    finally:
        if prev_mm is not None:
            del prev_mm
    bounds.tofile(next_idx_fn)
    if os.path.exists(partial_fn):
        os.remove(partial_fn)
    if os.path.exists(partial_idx_fn):
        os.remove(partial_idx_fn)
    os.replace(next_partial_fn, partial_fn)
    os.replace(next_idx_fn, partial_idx_fn)
    shutil.rmtree(bucket_dir, ignore_errors=True)
    return total_unique
def build_next_level(level: int, fin_prefix: str = "fin_", raw_prefix: str = "raw_"):
    t_start = time.perf_counter()
    with open_storage(fin_prefix, "rb") as rf:
        total_parents = rf.count(level)
    out_fn = level_filename(level + 1, fin_prefix)
    idx_fn = index_filename(level + 1, fin_prefix)
    partial_fn = out_fn + ".partial"
    partial_idx_fn = idx_fn + ".partial"
    wave_meta_fn = f"{raw_prefix}wave_lvl_{level + 1}.txt"
    start_wave = 0
    if os.path.exists(wave_meta_fn):
        with open(wave_meta_fn, "r", encoding="utf-8") as wf:
            val = wf.read().strip()
            if val.isdigit():
                start_wave = int(val)
    num_waves = max(1, (total_parents + MAX_PARENTS_PER_WAVE - 1) // MAX_PARENTS_PER_WAVE)
    print(f"[{_now_str()}] === [Level {level} -> {level + 1}] 总父节点 {total_parents} 个，分 {num_waves} 个波次滚动构建 ===")
    total_unique = 0
    for w in range(start_wave, num_waves):
        w_start = w * MAX_PARENTS_PER_WAVE
        w_end = min(total_parents, (w + 1) * MAX_PARENTS_PER_WAVE)
        bucket_dir = f"{raw_prefix}buckets_lvl_{level + 1}_w{w}"
        print(f"[{_now_str()}] --- 波次 {w + 1}/{num_waves}: 父节点区间 [{w_start}, {w_end}) ---")
        wave_raw = _expand_wave_to_buckets(level, fin_prefix, bucket_dir, w_start, w_end, t_start)
        print(f"[{_now_str()}] --- 波次 {w + 1}/{num_waves} 归并去重 ({wave_raw} raw) ---")
        total_unique = _merge_wave_into_partial(level, fin_prefix, bucket_dir, partial_fn, partial_idx_fn, t_start)
        with open(wave_meta_fn, "w", encoding="utf-8") as wf:
            wf.write(str(w + 1))
        print(f"[{_now_str()}] --- 波次 {w + 1}/{num_waves} 完成，当前累计唯一代表元: {total_unique} ---")
    os.replace(partial_fn, out_fn)
    os.replace(partial_idx_fn, idx_fn)
    if os.path.exists(wave_meta_fn):
        os.remove(wave_meta_fn)
    total_sec = time.perf_counter() - t_start
    print(f"[{_now_str()}] === [Level {level + 1}] Done! Unique canonical states: {total_unique} (Total: {total_sec:.1f}s) ===\n")
def run_build(target_level: int = 10, fin_prefix: str = "fin_", raw_prefix: str = "raw_"):
    current = latest_known_level(fin_prefix)
    if current == 0:
        init_level_zero(fin_prefix)
        current = 1
    for lvl in range(current - 1, target_level):
        build_next_level(lvl, fin_prefix=fin_prefix, raw_prefix=raw_prefix)
if __name__ == "__main__":
    run_build(target_level=10)

