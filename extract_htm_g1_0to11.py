#===extract_htm_g1_0to11.py===
import os
import time
import numpy as np
from cube_codec import unzip_vec
from cube_core import MIRROR_X_LUT, ROLL_LUT, TURN_SPARSE_LUT
from cube_numpy_fast import batch_canonical_keys_np
from cube_symmetry import KnownCubeDB
from kociemba_g1_solver import G1_MOVES

_MOVE_SRC = np.tile(np.arange(20, dtype=np.intp), (18, 1))
_MOVE_VMAP = np.tile(np.arange(24, dtype=np.uint8), (18, 20, 1))
for m in range(18):
    for dst, src, vmap in TURN_SPARSE_LUT[m]:
        _MOVE_SRC[m, dst] = src
        _MOVE_VMAP[m, dst, :] = vmap

_DIM20 = np.arange(20, dtype=np.intp)[None, :]
_SYM48_SRC = np.zeros((48, 20), dtype=np.intp)
_SYM48_VMAP = np.zeros((48, 20, 24), dtype=np.uint8)
_ms, _mv = MIRROR_X_LUT
_idx = 0
for rid, (src_i, v_m) in enumerate(ROLL_LUT):
    _SYM48_SRC[_idx] = src_i
    for d in range(20):
        _SYM48_VMAP[_idx, d, :] = v_m[d]
    _idx += 1
    for d in range(20):
        _SYM48_SRC[_idx, d] = src_i[_ms[d]]
        for v in range(24):
            _SYM48_VMAP[_idx, d, v] = _mv[d][v_m[_ms[d]][v]]
    _idx += 1


def fast_filter_mmap_chunk_np(chunk: np.ndarray) -> np.ndarray:
    """结合 low (uint64) + high (uint8) 的 72-bit 精确并行预筛，100% 零漏检"""
    low = chunk["low"]
    high = chunk["high"].astype(np.uint64)
    cur_hi = high.copy()
    cur_lo = low.copy()
    bad_e = np.zeros(len(low), dtype=np.uint8)
    TWO64 = np.uint64(18446744073709551615)

    for t in range(1, 13):
        bad_e += (cur_lo & np.uint64(1)).astype(np.uint8)
        cur_lo = (cur_lo >> np.uint64(1)) | ((cur_hi & np.uint64(1)) << np.uint64(63))
        cur_hi = cur_hi >> np.uint64(1)
        tu = np.uint64(t)
        rem_hi = cur_hi % tu
        cur_hi = cur_hi // tu
        q_part = (rem_hi * (TWO64 // tu)) + (cur_lo // tu)
        r_part = (rem_hi * ((TWO64 % tu) + np.uint64(1))) + (cur_lo % tu)
        cur_lo = q_part + (r_part // tu)

    cand_idx = np.nonzero(bad_e <= 4)[0]
    if len(cand_idx) == 0:
        return np.empty((0, 20), dtype=np.uint8)

    sub = chunk[cand_idx]
    vecs = np.array(
        [unzip_vec((int(hi) << 64) | int(lo)) for lo, hi in zip(sub["low"].tolist(), sub["high"].tolist())],
        dtype=np.uint8,
    )
    bad_c = np.sum((vecs[:, :8] >> 3) != 0, axis=1)
    return vecs[bad_c <= 4]


def _chunked_canonical_keys(vecs_arr: np.ndarray, sub_batch: int = 20_000) -> list[int]:
    n = len(vecs_arr)
    if n == 0:
        return []
    out = []
    for i in range(0, n, sub_batch):
        sub = vecs_arr[i : i + sub_batch]
        out.extend(batch_canonical_keys_np([tuple(row) for row in sub.tolist()]))
    return out


def extract_canonical_g1_keys(vecs_arr: np.ndarray, seen_keys: set[int]) -> list[int]:
    if len(vecs_arr) == 0:
        return []
    gathered = vecs_arr[:, _SYM48_SRC]
    all48 = _SYM48_VMAP[np.arange(48)[None, :, None], _DIM20[None, :, :], gathered].reshape(-1, 20)
    c_ok = np.all((all48[:, :8] >> 3) == 0, axis=1)
    e_ok = np.all((all48[:, 8:20] & 1) == 0, axis=1)
    s_ok = np.all((all48[:, 16:20] >> 1) >= 8, axis=1)
    g1_vecs = all48[c_ok & e_ok & s_ok]
    if len(g1_vecs) == 0:
        return []

    keys = _chunked_canonical_keys(g1_vecs, sub_batch=20_000)
    new_keys = []
    for k in keys:
        if k not in seen_keys:
            seen_keys.add(k)
            new_keys.append(k)
    return new_keys


def _save_keys_npz(path: str, keys: list[int], extra: dict | None = None):
    low = np.array([k & 0xFFFFFFFFFFFFFFFF for k in keys], dtype=np.uint64)
    high = np.array([(k >> 64) & 0xFF for k in keys], dtype=np.uint8)
    payload = {"low": low, "high": high}
    if extra:
        payload.update(extra)
    tmp_path = path + ".tmp.npz"
    np.savez(tmp_path, **payload)
    os.replace(tmp_path, path)


def _load_keys_npz(path: str) -> tuple[list[int], dict]:
    data = np.load(path)
    lows = data["low"].tolist()
    highs = data["high"].tolist()
    keys = [(int(hi) << 64) | int(lo) for lo, hi in zip(lows, highs)]
    extras = {k: data[k] for k in data.files if k not in ("low", "high")}
    return keys, extras


def extract_htm_g1_resumable(
    db_prefix: str = "fin_",
    ckpt_dir: str = "subspace_db/g1_ckpt",
    out_path: str = "subspace_db/htm_g1_0to11_canon.npz",
):
    t0 = time.perf_counter()
    os.makedirs(ckpt_dir, exist_ok=True)
    db = KnownCubeDB(prefix=db_prefix, max_depth=10)
    assert db.depth >= 10, "需要完整 0~9 层数据库"

    canon_by_level: dict[int, list[int]] = {}
    seen_keys: set[int] = set()

    print("=== 步骤 1/3: 提取 0~8 层完备 G1 对称代表元 (支持断点恢复) ===", flush=True)
    for lvl in range(9):
        lvl_ckpt = os.path.join(ckpt_dir, f"lvl_{lvl:02d}.npz")
        if os.path.exists(lvl_ckpt):
            lvl_keys, _ = _load_keys_npz(lvl_ckpt)
            seen_keys.update(lvl_keys)
            canon_by_level[lvl] = lvl_keys
            print(f"  [断点加载] HTM-G1 Level {lvl:2d}: {len(lvl_keys):8,d} 态", flush=True)
            continue

        t_l = time.perf_counter()
        mm = db.mmaps[lvl]
        lvl_keys = []
        for s in range(0, len(mm), 500_000):
            cands = fast_filter_mmap_chunk_np(mm[s : s + 500_000])
            lvl_keys.extend(extract_canonical_g1_keys(cands, seen_keys))
        canon_by_level[lvl] = lvl_keys
        _save_keys_npz(lvl_ckpt, lvl_keys)
        print(f"  HTM-G1 代表元 Level {lvl:2d}: {len(lvl_keys):8,d} 态 | 耗时 {time.perf_counter()-t_l:.2f}s (已存盘)", flush=True)
    print("\n=== 步骤 2/3: 扫描第 9 层大库提取完备 L9 & L10 G1 (每 500 万条自动存档) ===", flush=True)
    t_910 = time.perf_counter()
    mm9 = db.mmaps[9]
    total_mm9 = len(mm9)

    l9_ckpt = os.path.join(ckpt_dir, "lvl_09.npz")
    l10_ckpt = os.path.join(ckpt_dir, "lvl_10.npz")
    step2_ckpt = os.path.join(ckpt_dir, "step2_progress.npz")

    if os.path.exists(l9_ckpt) and os.path.exists(l10_ckpt):
        lvl9_keys, _ = _load_keys_npz(l9_ckpt)
        lvl10_keys, _ = _load_keys_npz(l10_ckpt)
        seen_keys.update(lvl9_keys)
        seen_keys.update(lvl10_keys)
        print(f"  [断点加载] 完备 L9={len(lvl9_keys):,d} 态, 完备 L10={len(lvl10_keys):,d} 态", flush=True)
    else:
        start_cursor = 0
        lvl9_keys, lvl10_keys = [], []
        if os.path.exists(step2_ckpt):
            lvl9_keys, ext9 = _load_keys_npz(step2_ckpt)
            start_cursor = int(ext9["cursor"][0])
            l10_lows = ext9["l10_low"].tolist()
            l10_highs = ext9["l10_high"].tolist()
            lvl10_keys = [(int(hi) << 64) | int(lo) for lo, hi in zip(l10_lows, l10_highs)]
            seen_keys.update(lvl9_keys)
            seen_keys.update(lvl10_keys)
            print(
                f"  [断点续算] 从游标 {start_cursor:,d}/{total_mm9:,d} ({start_cursor*100.0/total_mm9:.1f}%) 恢复 | "
                f"已存 L9={len(lvl9_keys):,d}, L10={len(lvl10_keys):,d}",
                flush=True,
            )

        batch = 1_000_000
        save_interval = 5_000_000

        for s in range(start_cursor, total_mm9, batch):
            cands9 = fast_filter_mmap_chunk_np(mm9[s : s + batch])
            if len(cands9) > 0:
                lvl9_keys.extend(extract_canonical_g1_keys(cands9, seen_keys))

                # 群同构等价提速 16 倍：只需展开 3 个正交主轴 (0, 4, 1)，同轴旋转与镜像在 canonical 归约中自动等价！
                hits10 = []
                for rid in (0, 4, 1):
                    r_src, r_vmap = ROLL_LUT[rid]
                    rv = np.array(r_vmap, dtype=np.uint8)[_DIM20, cands9[:, r_src]]
                    for m in range(18):
                        nxt = _MOVE_VMAP[m][_DIM20, rv[:, _MOVE_SRC[m]]]
                        c_ok = np.all((nxt[:, :8] >> 3) == 0, axis=1)
                        e_ok = np.all((nxt[:, 8:20] & 1) == 0, axis=1)
                        s_ok = np.all((nxt[:, 16:20] >> 1) >= 8, axis=1)
                        valid = nxt[c_ok & e_ok & s_ok]
                        if len(valid) > 0:
                            hits10.append(valid)

                if hits10:
                    merged_h = np.concatenate(hits10, axis=0)
                    ks10 = _chunked_canonical_keys(merged_h, sub_batch=20_000)
                    for k in ks10:
                        if k not in seen_keys:
                            seen_keys.add(k)
                            lvl10_keys.append(k)

            next_s = min(s + batch, total_mm9)
            if next_s % save_interval == 0 or next_s == total_mm9:
                l10_lo = np.array([k & 0xFFFFFFFFFFFFFFFF for k in lvl10_keys], dtype=np.uint64)
                l10_hi = np.array([(k >> 64) & 0xFF for k in lvl10_keys], dtype=np.uint8)
                _save_keys_npz(
                    step2_ckpt,
                    lvl9_keys,
                    extra={
                        "cursor": np.array([next_s], dtype=np.int64),
                        "l10_low": l10_lo,
                        "l10_high": l10_hi,
                    },
                )
                pct = next_s * 100.0 / total_mm9
                print(
                    f"    [存档 {pct:5.1f}%] 游标 {next_s:,d}/{total_mm9:,d} | "
                    f"L9={len(lvl9_keys):,d}, L10={len(lvl10_keys):,d} ({time.perf_counter()-t_910:.1f}s)",
                    flush=True,
                )

        _save_keys_npz(l9_ckpt, lvl9_keys)
        _save_keys_npz(l10_ckpt, lvl10_keys)

    canon_by_level[9] = lvl9_keys
    canon_by_level[10] = lvl10_keys
    print(f"  HTM-G1 代表元 Level  9 (完备): {len(lvl9_keys):8,d} 态", flush=True)
    print(f"  HTM-G1 代表元 Level 10 (完备): {len(lvl10_keys):8,d} 态 | 联合耗时 {time.perf_counter()-t_910:.2f}s", flush=True)

    print("\n=== 步骤 3/3: 提取纯真第 11 层 G1 代表元 ===", flush=True)
    l11_ckpt = os.path.join(ckpt_dir, "lvl_11.npz")
    if os.path.exists(l11_ckpt):
        lvl11_keys, _ = _load_keys_npz(l11_ckpt)
        print(f"  [断点加载] 纯真第 11 层 G1: {len(lvl11_keys):8,d} 态", flush=True)
    else:
        t_11 = time.perf_counter()
        lvl11_keys = []
        if lvl10_keys:
            for s in range(0, len(lvl10_keys), 30_000):
                v10 = np.array([unzip_vec(k) for k in lvl10_keys[s : s + 30_000]], dtype=np.uint8)
                for m in G1_MOVES:
                    nxt = _MOVE_VMAP[m][_DIM20, v10[:, _MOVE_SRC[m]]]
                    ks = _chunked_canonical_keys(nxt, sub_batch=20_000)
                    for k in ks:
                        if k not in seen_keys:
                            seen_keys.add(k)
                            lvl11_keys.append(k)
        _save_keys_npz(l11_ckpt, lvl11_keys)
        print(f"  HTM-G1 代表元 Level 11 (纯真子集): {len(lvl11_keys):8,d} 态 | 耗时 {time.perf_counter()-t_11:.2f}s", flush=True)

    canon_by_level[11] = lvl11_keys

    all_k = [k for d in range(12) for k in canon_by_level[d]]
    all_d = [d for d in range(12) for _ in canon_by_level[d]]

    low_arr = np.array([k & 0xFFFFFFFFFFFFFFFF for k in all_k], dtype=np.uint64)
    high_arr = np.array([(k >> 64) & 0xFF for k in all_k], dtype=np.uint8)
    dist_arr = np.array(all_d, dtype=np.uint8)

    order = np.lexsort((low_arr, high_arr))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.savez(out_path, low=low_arr[order], high=high_arr[order], dist=dist_arr[order])
    sz_mb = os.path.getsize(out_path) / 1048576
    print(f"\n提取完毕! 总计 {len(all_k):,d} 个 0~11 步 HTM-G1 对称代表元保存至 {out_path} ({sz_mb:.2f} MB, 总耗时: {time.perf_counter()-t0:.2f}s)")


if __name__ == "__main__":
    extract_htm_g1_resumable()
