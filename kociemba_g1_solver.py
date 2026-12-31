#===kociemba_g1_solver.py===
import math
import os
import random
import time
import numpy as np
from cube_core import (
    SOLVED_VEC,
    apply_turns_vec,
    format_turns,
    turn_vec,
)

MOVE_FACE = tuple([i // 2 for i in range(12)] + [i for i in range(6)])
OPPOSITE_FACE = (5, 3, 4, 1, 2, 0)
G1_MOVES = (0, 1, 10, 11, 12, 13, 14, 15, 16, 17)

NEXT_P1 = tuple(
    tuple(
        m for m in range(18)
        if last_f == -1 or (
            MOVE_FACE[m] != last_f
            and not (OPPOSITE_FACE[MOVE_FACE[m]] == last_f and MOVE_FACE[m] < last_f)
        )
    )
    for last_f in range(-1, 6)
)

NEXT_P2 = tuple(
    tuple(
        idx for idx, m in enumerate(G1_MOVES)
        if last_f == -1 or (
            MOVE_FACE[m] != last_f
            and not (OPPOSITE_FACE[MOVE_FACE[m]] == last_f and MOVE_FACE[m] < last_f)
        )
    )
    for last_f in range(-1, 6)
)

_FACT8 = (5040, 720, 120, 24, 6, 2, 1, 0)
_FACT4 = (6, 2, 1, 0)

def encode_perm8(p: list[int] | tuple[int, ...]) -> int:
    idx = 0
    for i in range(7):
        less = 0
        pi = p[i]
        for j in range(i):
            if p[j] < pi:
                less += 1
        idx += (pi - less) * _FACT8[i]
    return idx

def decode_perm8(idx: int) -> list[int]:
    rem = idx
    avail = list(range(8))
    res = [0] * 8
    for i in range(7):
        q, rem = divmod(rem, _FACT8[i])
        res[i] = avail.pop(q)
    res[7] = avail[0]
    return res

def encode_perm4(p: list[int] | tuple[int, ...]) -> int:
    idx = 0
    for i in range(3):
        less = 0
        pi = p[i]
        for j in range(i):
            if p[j] < pi:
                less += 1
        idx += (pi - less) * _FACT4[i]
    return idx

def decode_perm4(idx: int) -> list[int]:
    rem = idx
    avail = list(range(4))
    res = [0] * 4
    for i in range(3):
        q, rem = divmod(rem, _FACT4[i])
        res[i] = avail.pop(q)
    res[3] = avail[0]
    return res

def encode_twist(vec: tuple[int, ...]) -> int:
    t = 0
    for i in range(7):
        t = t * 3 + (vec[i] >> 3)
    return t

def encode_flip(vec: tuple[int, ...]) -> int:
    f = 0
    for i in range(11):
        f = (f << 1) | (vec[8 + i] & 1)
    return f

def encode_udslice(vec: tuple[int, ...]) -> int:
    s = 0
    k = 3
    for j in range(11, -1, -1):
        if (vec[8 + j] >> 1) >= 8:
            if j >= k + 1:
                s += math.comb(j, k + 1)
            k -= 1
            if k < 0:
                break
    return s

def encode_p2_coords(vec: tuple[int, ...]) -> tuple[int, int, int]:
    cp = encode_perm8([vec[i] & 7 for i in range(8)])
    ep8 = encode_perm8([vec[8 + i] >> 1 for i in range(8)])
    sp = encode_perm4([(vec[16 + i] >> 1) - 8 for i in range(4)])
    return cp, ep8, sp

def _load_or_build_kociemba_tables(cache_path: str = "subspace_db/kociemba_tables.npz"):
    if os.path.exists(cache_path):
        data = np.load(cache_path)
        return {k: data[k] for k in data.files}

    print("[首次运行] 正在构建 Kociemba Phase 1 & Phase 2 全套内存查表并持久化 (约需 15 秒)...", flush=True)
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)

    twist_move = np.zeros((2187, 18), dtype=np.int16)
    flip_move = np.zeros((2048, 18), dtype=np.int16)
    slice_move = np.zeros((495, 18), dtype=np.int16)

    for t in range(2187):
        v = [0] * 20
        tmp, s = t, 0
        for i in range(6, -1, -1):
            o = tmp % 3
            v[i] = i + o * 8
            s += o
            tmp //= 3
        v[7] = 7 + ((3 - (s % 3)) % 3) * 8
        vt = tuple(v)
        for m in range(18):
            twist_move[t, m] = encode_twist(turn_vec(vt, m))

    for f in range(2048):
        v = list(SOLVED_VEC)
        s = 0
        for i in range(10, -1, -1):
            o = (f >> (10 - i)) & 1
            v[8 + i] = (i * 2) | o
            s ^= o
        v[19] = (11 * 2) | s
        vt = tuple(v)
        for m in range(18):
            flip_move[f, m] = encode_flip(turn_vec(vt, m))

    for sl in range(495):
        v = [0] * 20
        rem, k = sl, 3
        is_mid = [False] * 12
        for j in range(11, -1, -1):
            c = math.comb(j, k + 1) if j >= k + 1 else 0
            if rem >= c:
                rem -= c
                is_mid[j] = True
                k -= 1
                if k < 0:
                    break
        mid_id, ud_id = 8, 0
        for j in range(12):
            if is_mid[j]:
                v[8 + j] = mid_id * 2
                mid_id += 1
            else:
                v[8 + j] = ud_id * 2
                ud_id += 1
        vt = tuple(v)
        for m in range(18):
            slice_move[sl, m] = encode_udslice(turn_vec(vt, m))

    s0 = encode_udslice(SOLVED_VEC)
    st_dist = np.full((495, 2187), -1, dtype=np.int8)
    sf_dist = np.full((495, 2048), -1, dtype=np.int8)

    st_dist[s0, 0] = 0
    q = [(s0, 0)]
    for sl, tw in q:
        d = st_dist[sl, tw] + 1
        for m in range(18):
            nsl, ntw = int(slice_move[sl, m]), int(twist_move[tw, m])
            if st_dist[nsl, ntw] == -1:
                st_dist[nsl, ntw] = d
                q.append((nsl, ntw))

    sf_dist[s0, 0] = 0
    q = [(s0, 0)]
    for sl, fl in q:
        d = sf_dist[sl, fl] + 1
        for m in range(18):
            nsl, nfl = int(slice_move[sl, m]), int(flip_move[fl, m])
            if sf_dist[nsl, nfl] == -1:
                sf_dist[nsl, nfl] = d
                q.append((nsl, nfl))

    # Phase 2 专用转移表 (40320 x 10 & 24 x 10)
    cp_move = np.zeros((40320, 10), dtype=np.int32)
    ep8_move = np.zeros((40320, 10), dtype=np.int32)
    sp_move = np.zeros((24, 10), dtype=np.int16)

    for i in range(40320):
        p = decode_perm8(i)
        vc = tuple(p + list(SOLVED_VEC[8:]))
        ve = tuple(list(range(8)) + [x * 2 for x in p] + list(SOLVED_VEC[16:]))

        for idx_m, m in enumerate(G1_MOVES):
            nvc = turn_vec(vc, m)
            cp_move[i, idx_m] = encode_perm8([nvc[k] & 7 for k in range(8)])
            nve = turn_vec(ve, m)
            ep8_move[i, idx_m] = encode_perm8([nve[8 + k] >> 1 for k in range(8)])

    for i in range(24):
        p4 = decode_perm4(i)
        vs = tuple(list(range(8)) + [j * 2 for j in range(8)] + [(x + 8) * 2 for x in p4])
        for idx_m, m in enumerate(G1_MOVES):
            nvs = turn_vec(vs, m)
            sp_move[i, idx_m] = encode_perm4([(nvs[16 + k] >> 1) - 8 for k in range(4)])

    # Phase 2 联合剪枝表: cp_sp_dist (40320 x 24) & ep8_sp_dist (40320 x 24)
    cp_sp_dist = np.full((40320, 24), -1, dtype=np.int8)
    ep8_sp_dist = np.full((40320, 24), -1, dtype=np.int8)

    cp_sp_dist[0, 0] = 0
    q = [(0, 0)]
    for c, s in q:
        d = cp_sp_dist[c, s] + 1
        for idx_m in range(10):
            nc, ns = int(cp_move[c, idx_m]), int(sp_move[s, idx_m])
            if cp_sp_dist[nc, ns] == -1:
                cp_sp_dist[nc, ns] = d
                q.append((nc, ns))

    ep8_sp_dist[0, 0] = 0
    q = [(0, 0)]
    for e, s in q:
        d = ep8_sp_dist[e, s] + 1
        for idx_m in range(10):
            ne, ns = int(ep8_move[e, idx_m]), int(sp_move[s, idx_m])
            if ep8_sp_dist[ne, ns] == -1:
                ep8_sp_dist[ne, ns] = d
                q.append((ne, ns))

    tables = {
        "twist_move": twist_move,
        "flip_move": flip_move,
        "slice_move": slice_move,
        "st_dist": st_dist,
        "sf_dist": sf_dist,
        "solved_slice": np.array([s0], dtype=np.int16),
        "cp_move": cp_move,
        "ep8_move": ep8_move,
        "sp_move": sp_move,
        "cp_sp_dist": cp_sp_dist,
        "ep8_sp_dist": ep8_sp_dist,
    }
    np.savez(cache_path, **tables)
    return tables

class KociembaG1Solver:
    def __init__(self, cache_path: str = "subspace_db/kociemba_tables.npz"):
        t0 = time.perf_counter()
        t = _load_or_build_kociemba_tables(cache_path)
        self.twist_move = t["twist_move"].tolist()
        self.flip_move = t["flip_move"].tolist()
        self.slice_move = t["slice_move"].tolist()
        self.st_dist = t["st_dist"].tolist()
        self.sf_dist = t["sf_dist"].tolist()
        self.solved_slice = int(t["solved_slice"][0])

        self.cp_move = t["cp_move"].tolist()
        self.ep8_move = t["ep8_move"].tolist()
        self.sp_move = t["sp_move"].tolist()
        self.cp_sp_dist = t["cp_sp_dist"].tolist()
        self.ep8_sp_dist = t["ep8_sp_dist"].tolist()
        self.init_ms = (time.perf_counter() - t0) * 1000

    def solve_phase1(self, state: tuple[int, ...], max_p1: int = 12, max_cands: int = 8) -> list[tuple[int, ...]]:
        tw0 = encode_twist(state)
        fl0 = encode_flip(state)
        sl0 = encode_udslice(state)
        if tw0 == 0 and fl0 == 0 and sl0 == self.solved_slice:
            return [()]

        solutions = []
        sl_mv, tw_mv, fl_mv = self.slice_move, self.twist_move, self.flip_move
        st_d, sf_d = self.st_dist, self.sf_dist

        def dfs(sl: int, tw: int, fl: int, g: int, bound: int, last_f: int, path: list[int]):
            h1 = st_d[sl][tw]
            h2 = sf_d[sl][fl]
            h = h1 if h1 >= h2 else h2
            if g + h > bound:
                return g + h
            if h == 0:
                solutions.append(tuple(path))
                return -1

            min_nxt = 999
            for m in NEXT_P1[last_f + 1]:
                path.append(m)
                res = dfs(sl_mv[sl][m], tw_mv[tw][m], fl_mv[fl][m], g + 1, bound, MOVE_FACE[m], path)
                path.pop()
                if res != -1 and res < min_nxt:
                    min_nxt = res
                if len(solutions) >= max_cands:
                    return -1
            return min_nxt

        bound = max(st_d[sl0][tw0], sf_d[sl0][fl0])
        while bound <= max_p1 and not solutions:
            nxt_b = dfs(sl0, tw0, fl0, 0, bound, -1, [])
            if solutions:
                break
            bound = nxt_b
        return solutions

    def solve_phase2(self, g1_state: tuple[int, ...], max_p2: int = 18, deadline: float = 0.0) -> tuple[int, ...] | None:
        cp0, ep0, sp0 = encode_p2_coords(g1_state)
        if cp0 == 0 and ep0 == 0 and sp0 == 0:
            return ()

        cp_mv, ep_mv, sp_mv = self.cp_move, self.ep8_move, self.sp_move
        cs_d, es_d = self.cp_sp_dist, self.ep8_sp_dist
        nodes = 0
        timed_out = False

        def dfs(cp: int, ep: int, sp: int, g: int, bound: int, last_f: int, path: list[int]):
            nonlocal nodes, timed_out
            h1 = cs_d[cp][sp]
            h2 = es_d[ep][sp]
            h = h1 if h1 >= h2 else h2
            if g + h > bound:
                return g + h, None
            if h == 0:
                return -1, tuple(G1_MOVES[idx] for idx in path)

            if deadline > 0.0:
                nodes += 1
                if (nodes & 4095) == 0 and time.perf_counter() > deadline:
                    timed_out = True
                    return 999, None

            min_nxt = 999
            for idx_m in NEXT_P2[last_f + 1]:
                path.append(idx_m)
                res, sol = dfs(cp_mv[cp][idx_m], ep_mv[ep][idx_m], sp_mv[sp][idx_m], g + 1, bound, MOVE_FACE[G1_MOVES[idx_m]], path)
                if sol is not None:
                    return -1, sol
                path.pop()
                if timed_out:
                    return 999, None
                if res < min_nxt:
                    min_nxt = res
            return min_nxt, None

        bound = max(cs_d[cp0][sp0], es_d[ep0][sp0])
        while bound <= max_p2 and not timed_out:
            nxt_b, sol = dfs(cp0, ep0, sp0, 0, bound, -1, [])
            if sol is not None:
                return sol
            bound = nxt_b
        return None

    def solve(self, state: tuple[int, ...]) -> tuple[int, ...] | None:
        p1_cands = self.solve_phase1(state, max_p1=12, max_cands=8)
        best_full = None
        for p1 in p1_cands:
            g1_vec = apply_turns_vec(state, p1)
            limit_p2 = 18 if best_full is None else (len(best_full) - len(p1) - 1)
            if limit_p2 < 0:
                continue
            p2 = self.solve_phase2(g1_vec, max_p2=limit_p2)
            if p2 is not None:
                full = p1 + p2
                if best_full is None or len(full) < len(best_full):
                    best_full = full
        return best_full

def main():
    solver = KociembaG1Solver()
    print(f"极速坐标表版 Kociemba G1 二阶段引擎就绪 (初始化耗时: {solver.init_ms:.1f} ms)\n", flush=True)

    random.seed(2026)
    for idx in range(1, 5):
        seq = []
        last_f = -1
        for _ in range(25):
            tid = random.randrange(18)
            f = (tid // 2) if tid < 12 else (tid - 12)
            while f == last_f:
                tid = random.randrange(18)
                f = (tid // 2) if tid < 12 else (tid - 12)
            seq.append(tid)
            last_f = f
        state = apply_turns_vec(SOLVED_VEC, tuple(seq))

        t0 = time.perf_counter()
        sol = solver.solve(state)
        dt = (time.perf_counter() - t0) * 1000

        print(f"=== 随机25步打乱 #{idx}: {format_turns(tuple(seq))} ===", flush=True)
        if sol is not None:
            assert apply_turns_vec(state, sol) == SOLVED_VEC, "求解状态校验失败！"
            print(f"  >>> G1 二阶段最优解 ({len(sol):2d} 步, 耗时 {dt:6.1f} ms): {format_turns(sol)}\n", flush=True)

if __name__ == "__main__":
    main()

