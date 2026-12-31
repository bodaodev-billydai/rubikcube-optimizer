#===edge_suffix_lookup.py===
import struct
import time
import numpy as np
from cube_core import (
    SOLVED_VEC, ROLL_LUT, MIRROR_X_LUT,
    ROLL_TURNS, MIRROR_X_TURNS,
    turn_vec, apply_turns_vec, format_turns, parse_path_str
)

def _build_sym48_and_all_turn_maps():
    sym_src = np.zeros((48, 12), dtype=np.int64)
    sym_vmap = np.zeros((48, 12, 24), dtype=np.int64)
    all_tmaps = []

    ms, mv = MIRROR_X_LUT
    m_src = [ms[8 + i] - 8 for i in range(12)]
    m_vmap = [mv[8 + i] for i in range(12)]

    idx = 0
    for rid, (src_idx, val_maps) in enumerate(ROLL_LUT):
        e_src = [src_idx[8 + i] - 8 for i in range(12)]
        e_vmap = [val_maps[8 + i] for i in range(12)]
        rt = ROLL_TURNS[rid]

        for d in range(12):
            sym_src[idx, d] = e_src[d]
            sym_vmap[idx, d, :] = e_vmap[d]
        all_tmaps.append(rt)
        idx += 1

        for d in range(12):
            sym_src[idx, d] = e_src[m_src[d]]
            for v in range(24):
                sym_vmap[idx, d, v] = m_vmap[d][e_vmap[m_src[d]][v]]
        all_tmaps.append(tuple(MIRROR_X_TURNS[rt[t]] for t in range(18)))
        idx += 1

    shifts = np.arange(55, -1, -5, dtype=np.uint64)
    return sym_src, sym_vmap, shifts, tuple(all_tmaps)

SYM_SRC, SYM_VMAP, SHIFTS, ALL_TURN_MAPS = _build_sym48_and_all_turn_maps()
DIM12 = np.arange(12, dtype=np.int64)[None, :]
SOLVED_EDGES = SOLVED_VEC[8:]

class EdgeSuffix4to12DB:
    def __init__(self, bin_path="edge_suffix_4to12.bin"):
        t0 = time.time()
        with open(bin_path, "rb") as f:
            magic, count = struct.unpack("<4sI", f.read(8))
            assert magic == b"EDG4", "无效的后缀库文件头"
            raw = f.read(count * 18)

        dt = np.dtype([("ekey", "<u8"), ("pmoves", "<u8"), ("depth", "u1"), ("bad_c", "u1")])
        arr = np.frombuffer(raw, dtype=dt)
        self.table = dict(
            zip(
                arr["ekey"].tolist(),
                zip(arr["pmoves"].tolist(), arr["depth"].tolist(), arr["bad_c"].tolist())
            )
        )
        print(f"EdgeSuffix4to12DB 加载完成: {len(self.table):,} 条记录 (耗时 {(time.time()-t0)*1000:.1f} ms)")

    def query(self, vec: tuple[int, ...]):
        edges = np.array(vec[8:], dtype=np.int64)
        gathered = edges[SYM_SRC]
        mapped = SYM_VMAP[np.arange(48)[:, None], DIM12, gathered].astype(np.uint64)
        keys_48 = np.bitwise_or.reduce(mapped << SHIFTS, axis=1)

        min_key = int(keys_48.min())
        hit = self.table.get(min_key)
        if hit is None:
            return None

        pmoves, depth, bad_c = hit
        rep_moves = tuple((pmoves >> (4 + i * 5)) & 31 for i in range(depth))

        # 在 48 个空间对称动作映射中直接锁定能 100% 还原 12 条边的精确动作序列
        best_moves = None
        min_bad_c = 9
        for tmap in ALL_TURN_MAPS:
            cand = tuple(tmap[m] for m in rep_moves)
            res_vec = apply_turns_vec(vec, cand)
            if res_vec[8:] == SOLVED_EDGES:
                cur_bc = sum(1 for i in range(8) if res_vec[i] != i)
                if cur_bc < min_bad_c:
                    min_bad_c = cur_bc
                    best_moves = cand
                    if cur_bc == 0:
                        break

        if best_moves is None:
            return None
        return best_moves, depth, min_bad_c

    def solve_with_soft_bridge(
        self,
        vec: tuple[int, ...],
        known_db_query_fn=None,
        pdb_heuristic_fn=None,
        max_trim: int = 3
    ):
        if vec == SOLVED_VEC:
            return ()

        hit = self.query(vec)
        if hit is None:
            return None

        moves, depth, _ = hit
        states = [vec]
        cur = vec
        for m in moves:
            cur = turn_vec(cur, m)
            states.append(cur)

        if states[depth] == SOLVED_VEC:
            return moves

        if known_db_query_fn is None:
            return None

        best_tail = None
        min_k = max(1, depth - max_trim)
        for k in range(depth, min_k - 1, -1):
            st_k = states[k]
            if st_k == SOLVED_VEC:
                cand = moves[:k]
                if best_tail is None or len(cand) < len(best_tail):
                    best_tail = cand
                continue

            if pdb_heuristic_fn is not None and pdb_heuristic_fn(st_k) > 9:
                continue

            tail_moves = known_db_query_fn(st_k)
            if tail_moves is not None:
                cand = moves[:k] + tuple(tail_moves)
                if best_tail is None or len(cand) < len(best_tail):
                    best_tail = cand

        return best_tail


if __name__ == "__main__":
    db = EdgeSuffix4to12DB("edge_suffix_4to12.bin")

    s1 = parse_path_str("RUrURU2r")
    v1 = apply_turns_vec(SOLVED_VEC, s1)
    m1, d1, bc1 = db.query(v1)
    r1 = apply_turns_vec(v1, m1)
    print(f"[自检1] 打乱 {format_turns(s1)} -> 命中 {d1} 步后缀: {format_turns(m1)} | 12边全归位: {r1[8:] == SOLVED_VEC[8:]} | 坏角数: {bc1}")

    s2 = parse_path_str("F2urLF2RluF2")
    v2 = apply_turns_vec(SOLVED_VEC, s2)
    m2, d2, bc2 = db.query(v2)
    r2 = apply_turns_vec(v2, m2)
    print(f"[自检2] 9步U-Perm {format_turns(s2)} -> 命中 {d2} 步后缀: {format_turns(m2)} | 全魔方还原: {r2 == SOLVED_VEC}")
