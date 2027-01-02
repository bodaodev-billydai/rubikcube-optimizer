#===extract_htm_g1_0to8.py===
import os
import time
import numpy as np
from cube_codec import unzip_vec
from cube_core import MIRROR_X_LUT, ROLL_LUT, SOLVED_VEC, apply_turns_vec
from cube_numpy_fast import batch_canonical_keys_np
from cube_symmetry import KnownCubeDB
from kociemba_g1_solver import KociembaG1Solver

# 未来扩展时只需修改此处 (8 -> 10 或 11)
MAX_G1_LEVEL = 8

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

def _fast_filter_72bit(chunk: np.ndarray) -> np.ndarray:
    low = chunk["low"]
    high = chunk["high"].astype(np.uint64)
    cur_hi, cur_lo = high.copy(), low.copy()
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

def _extract_canonical_g1(vecs_arr: np.ndarray, seen_keys: set[int]) -> list[int]:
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

    new_keys = []
    for i in range(0, len(g1_vecs), 20_000):
        sub = g1_vecs[i : i + 20_000]
        for k in batch_canonical_keys_np([tuple(r) for r in sub.tolist()]):
            if k not in seen_keys:
                seen_keys.add(k)
                new_keys.append(k)
    return new_keys

def build_and_verify_g1_subset(
    max_level: int = MAX_G1_LEVEL,
    ckpt_dir: str = "subspace_db/g1_ckpt",
    out_path: str | None = None,
):
    if out_path is None:
        out_path = f"subspace_db/htm_g1_0to{max_level}_canon.npz"

    t0 = time.perf_counter()
    os.makedirs(ckpt_dir, exist_ok=True)
    db = KnownCubeDB(prefix="fin_", max_depth=max_level + 1)
    seen_keys: set[int] = set()
    canon_by_level: dict[int, list[int]] = {}

    print(f"=== 构建 0~{max_level} 层完备 HTM-G1 对称代表元库 ===", flush=True)
    for lvl in range(max_level + 1):
        lvl_ckpt = os.path.join(ckpt_dir, f"lvl_{lvl:02d}.npz")
        if os.path.exists(lvl_ckpt):
            data = np.load(lvl_ckpt)
            keys = [(int(hi) << 64) | int(lo) for lo, hi in zip(data["low"].tolist(), data["high"].tolist())]
            seen_keys.update(keys)
            canon_by_level[lvl] = keys
            print(f"  [断点复用] Level {lvl:2d}: {len(keys):8,d} 代表元", flush=True)
            continue

        t_l = time.perf_counter()
        mm = db.mmaps[lvl]
        keys = []
        for s in range(0, len(mm), 500_000):
            cands = _fast_filter_72bit(mm[s : s + 500_000])
            keys.extend(_extract_canonical_g1(cands, seen_keys))
        canon_by_level[lvl] = keys

        low = np.array([k & 0xFFFFFFFFFFFFFFFF for k in keys], dtype=np.uint64)
        high = np.array([(k >> 64) & 0xFF for k in keys], dtype=np.uint8)
        np.savez(lvl_ckpt, low=low, high=high)
        print(f"  [新提取]   Level {lvl:2d}: {len(keys):8,d} 代表元 | 耗时 {time.perf_counter()-t_l:.2f}s", flush=True)

    all_k = [k for d in range(max_level + 1) for k in canon_by_level[d]]
    all_d = [d for d in range(max_level + 1) for _ in canon_by_level[d]]

    low_arr = np.array([k & 0xFFFFFFFFFFFFFFFF for k in all_k], dtype=np.uint64)
    high_arr = np.array([(k >> 64) & 0xFF for k in all_k], dtype=np.uint8)
    dist_arr = np.array(all_d, dtype=np.uint8)

    order = np.lexsort((low_arr, high_arr))
    np.savez(out_path, low=low_arr[order], high=high_arr[order], dist=dist_arr[order])
    sz_mb = os.path.getsize(out_path) / 1048576
    print(f"\n打包完成! 共 {len(all_k):,d} 条代表元保存至 {out_path} ({sz_mb:.2f} MB, 耗时 {time.perf_counter()-t0:.2f}s)\n", flush=True)

    # 抽样验证第 max_level 层中的“跨界测地线”红利
    if len(canon_by_level[max_level]) > 0:
        g1_solver = KociembaG1Solver()
        sample_keys = canon_by_level[max_level][:50]
        shortcut_cnt = 0
        for k in sample_keys:
            # 将代表元还原并旋回 U/D 轴的合法 G1 状态
            raw_v = unzip_vec(k)
            g1_v = None
            for rid in (0, 4, 1):
                from cube_core import roll_vec
                rv = raw_v if rid == 0 else roll_vec(raw_v, rid)
                if all((rv[i] >> 3) == 0 for i in range(8)) and all((rv[8 + i] & 1) == 0 for i in range(12)) and all((rv[16 + i] >> 1) >= 8 for i in range(4)):
                    g1_v = rv
                    break
            if g1_v is not None:
                p2_pure = g1_solver.solve_phase2(g1_v, max_p2=15)
                if p2_pure is not None and len(p2_pure) > max_level:
                    shortcut_cnt += 1
        print(f"=== 跨界测地线抽样检验 (Level {max_level} 前 50 代表元) ===")
        print(f"  纯 G1 生成元下需要 >{max_level} 步、但借道全群 18-HTM 仅需 {max_level} 步的比例: {shortcut_cnt}/50 ({shortcut_cnt*2}%)")

if __name__ == "__main__":
    build_and_verify_g1_subset(max_level=MAX_G1_LEVEL)
