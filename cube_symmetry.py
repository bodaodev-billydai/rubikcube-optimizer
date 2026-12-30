#===cube_symmetry.py===
import numpy as np 
import os

from cube_core import (
    MAX_VEC_SENTINEL,
    MIRROR_X_TURNS,
    REVERSE_ROLL_IDS,
    REVERSE_TURNS,
    ROLL_TURNS,
    SOLVED_VEC,
    TURN_Q,
    UNTURN_TURN_IDS,
    apply_turns_vec,
    from_flat,
    mirror_x_vec,
    reverse_vec,
    roll_vec,
    to_flat,
    turn_vec,
    unturn_vec,
)
from cube_codec import (
    bind_turns,
    latest_known_level,
    open_storage,
    unbind_turns,
    unzip_vec,
    zip_vec,
    RECORD_STRIDE, 
    level_filename,
)

from cube_numpy_fast import(
    batch_canonical_keys_np,
)

def get_canonical_info_vec(vec: tuple[int, ...]) -> tuple[int, int, bool, bool]:
    eigen_vec = MAX_VEC_SENTINEL
    best_params = (0, False, False)
    for is_rev, rev_vec in ((False, vec), (True, reverse_vec(vec))):
        for is_mir, mir_vec in ((False, rev_vec), (True, mirror_x_vec(rev_vec))):
            for rid in range(24):
                rolled = roll_vec(mir_vec, rid)
                if rolled < eigen_vec:
                    eigen_vec = rolled
                    best_params = (rid, is_rev, is_mir)
    return (zip_vec(eigen_vec), *best_params)
def get_canonical_with_turns_vec(base_vec: tuple[int, ...], bound_turns: int) -> tuple[int, int]:
    t_first, t_last = unbind_turns(bound_turns)
    eigen_vec = MAX_VEC_SENTINEL
    eigen_turns = bound_turns
    cur_vec = base_vec
    for _ in range(2):
        f_turn, l_turn = t_first, t_last
        for _ in range(2):
            for rid in range(24):
                rolled = roll_vec(cur_vec, rid)
                if rolled < eigen_vec:
                    eigen_vec = rolled
                    eigen_turns = bind_turns(ROLL_TURNS[rid][f_turn], ROLL_TURNS[rid][l_turn])
            cur_vec = reverse_vec(cur_vec)
            f_turn, l_turn = REVERSE_TURNS[l_turn], REVERSE_TURNS[f_turn]
        cur_vec = mirror_x_vec(base_vec)
        t_first, t_last = MIRROR_X_TURNS[t_first], MIRROR_X_TURNS[t_last]
    return zip_vec(eigen_vec), eigen_turns
def get_canonical_with_turns(zipped: int, bound_turns: int) -> tuple[int, int]:
    return get_canonical_with_turns_vec(unzip_vec(zipped), bound_turns)
def recover_vec_from_canonical(eigen_vec: tuple[int, ...], rid: int, is_reverse: bool, is_mirror: bool) -> tuple[int, ...]:
    c = roll_vec(eigen_vec, REVERSE_ROLL_IDS[rid])
    if is_mirror:
        c = mirror_x_vec(c)
    if is_reverse:
        c = reverse_vec(c)
    return c
def get_canonical_info(cube: tuple) -> tuple[int, int, bool, bool]:
    return get_canonical_info_vec(to_flat(cube))
def recover_from_canonical(eigen_cube: tuple, rid: int, is_reverse: bool, is_mirror: bool) -> tuple:
    return from_flat(recover_vec_from_canonical(to_flat(eigen_cube), rid, is_reverse, is_mirror))
def iter_next_vecs(vec: tuple[int, ...], last_turn: int = -1):
    last_face = (last_turn // 2) if last_turn < 12 else (last_turn - 12)
    for tid in range(len(TURN_Q)):
        if last_turn >= 0:
            cur_face = (tid // 2) if tid < 12 else (tid - 12)
            if cur_face == last_face:
                continue
        yield turn_vec(vec, tid), tid

class KnownCubeDB:
    def __init__(self, prefix: str = "fin_", max_depth: int | None = None):
        self.prefix = prefix
        avail = latest_known_level(prefix)
        self.depth = avail if max_depth is None else min(avail, max_depth)
        self.mmaps: list[np.ndarray] = []
        self.level_bounds: list[np.ndarray] = []
        self._load()
    def _load(self):
        rec_dtype = np.dtype([("low", "<u8"), ("high", "u1"), ("turn", "<u2"), ("pad", "u1", 2)])
        for lvl in range(self.depth):
            fn = level_filename(lvl, self.prefix)
            idx_fn = f"{self.prefix}cube_{lvl + 1}.idx"
            if lvl == 0 and os.path.getsize(fn) == 0:
                self.mmaps.append(np.zeros(1, dtype=rec_dtype))
                bounds = np.ones(257, dtype=np.int64)
                bounds[0] = 0
                self.level_bounds.append(bounds)
            else:
                mm = np.memmap(fn, dtype=rec_dtype, mode="r")
                if os.path.exists(idx_fn):
                    bounds = np.fromfile(idx_fn, dtype=np.int64)
                else:
                    bounds = np.searchsorted(mm["high"], np.arange(257, dtype=np.uint16)).astype(np.int64)
                    bounds.tofile(idx_fn)
                self.mmaps.append(mm)
                self.level_bounds.append(bounds)
    def _contains_in_level(self, lvl: int, kz: int) -> bool:
        hi = (kz >> 64) & 0xFF
        lo = np.uint64(kz & 0xFFFFFFFFFFFFFFFF)
        bounds = self.level_bounds[lvl]
        s, e = int(bounds[hi]), int(bounds[hi + 1])
        if s >= e:
            return False
        sub = self.mmaps[lvl]["low"][s:e]
        idx = int(np.searchsorted(sub, lo))
        return idx < len(sub) and sub[idx] == lo

    def _contains_any_level(self, kz: int) -> bool:
        for lvl in range(self.depth):
            if self._contains_in_level(lvl, kz):
                return True
        return False
    def lookup_distance_vec(self, vec: tuple[int, ...]) -> int:
        kz, _, _, _ = get_canonical_info_vec(vec)
        for lvl in range(self.depth):
            if self._contains_in_level(lvl, kz):
                return lvl
        return -1

    def solve_known_vec(self, vec: tuple[int, ...]) -> tuple[int, ...] | None:
        if vec == SOLVED_VEC:
            return ()
        dist = self.lookup_distance_vec(vec)
        if dist < 0:
            return None
        if dist == 1:
            for nxt, tid in iter_next_vecs(vec):
                if nxt == SOLVED_VEC:
                    return (tid,)
            raise RuntimeError(f"State {vec} claimed dist=1 but no single turn reaches SOLVED_VEC")
        # 1. 批量矩阵计算所有单步后继的 96 倍代表元 Key（一次性算完，告别纯Python逐条循环）
        neighbors = list(iter_next_vecs(vec))
        if neighbors:
            n_keys = batch_canonical_keys_np([item[0] for item in neighbors])
            for (nxt, tid), kz in zip(neighbors, n_keys):
                if self._contains_in_level(dist - 1, kz):
                    sub = self.solve_known_vec(nxt)
                    if sub is not None:
                        return (tid,) + sub
        # 2. 若尾部受对称逆元折叠，批量计算头部剥离后继
        rev_cur = reverse_vec(vec)
        rev_neighbors = [(reverse_vec(nr), tid) for nr, tid in iter_next_vecs(rev_cur)]
        if rev_neighbors:
            rn_keys = batch_canonical_keys_np([item[0] for item in rev_neighbors])
            for (nxt, tid), kz in zip(rev_neighbors, rn_keys):
                if self._contains_in_level(dist - 1, kz):
                    sub = self.solve_known_vec(nxt)
                    if sub is not None:
                        for step in (tid, UNTURN_TURN_IDS[tid]):
                            for cand in ((step,) + sub, sub + (step,)):
                                if apply_turns_vec(vec, cand) == SOLVED_VEC:
                                    return cand
        raise RuntimeError(f"Backtrack failed at remaining distance {dist}")

    def optimize_path_suffix(self, turns: tuple[int, ...]) -> tuple[int, ...]:
        if not turns:
            return turns
        states_from_solved = [SOLVED_VEC]
        cur = SOLVED_VEC
        for tid in reversed(turns):
            cur = unturn_vec(cur, tid)
            states_from_solved.append(cur)
        best_split = 0
        best_suffix = ()
        for k in range(1, len(states_from_solved)):
            opt = self.solve_known_vec(states_from_solved[k])
            if opt is not None:
                best_split = k
                best_suffix = opt
            elif k > self.depth:
                break
        prefix = turns[: len(turns) - best_split]
        return prefix + best_suffix
    def optimize_window_pass(self, turns: tuple[int, ...]) -> tuple[int, ...]:
        cur_turns = list(turns)
        changed = True
        max_win = (self.depth - 1) * 2
        while changed:
            changed = False
            n = len(cur_turns)
            for i in range(n):
                state = SOLVED_VEC
                limit = min(n, i + max_win)
                for j in range(i, limit):
                    state = turn_vec(state, cur_turns[j])
                    sub_len = j - i + 1
                    if sub_len <= 1:
                        continue
                    solve_opt = self.solve_known_vec(state)
                    if solve_opt is not None and len(solve_opt) < sub_len:
                        forward_opt = [UNTURN_TURN_IDS[t] for t in reversed(solve_opt)]
                        cur_turns[i : j + 1] = forward_opt
                        changed = True
                        break
                if changed:
                    break
        return tuple(cur_turns)
    def optimize_full_path(self, turns: tuple[int, ...]) -> tuple[int, ...]:
        pass1 = self.optimize_window_pass(turns)
        return self.optimize_path_suffix(pass1)
    def solve_meet_in_middle(self, vec: tuple[int, ...], max_extra_steps: int = 6) -> tuple[int, ...] | None:
        direct = self.solve_known_vec(vec)
        if direct is not None:
            return direct
        for extra_depth in range(1, max_extra_steps + 1):
            frontier = [(vec, (), -1)]
            for step in range(extra_depth):
                next_frontier = []
                for cur_v, path_so_far, last_t in frontier:
                    for nxt_v, tid in iter_next_vecs(cur_v, last_t):
                        next_frontier.append((nxt_v, path_so_far + (tid,), tid))
                frontier = next_frontier
                if not frontier:
                    break
                if step == extra_depth - 1:
                    for b_start in range(0, len(frontier), 4096):
                        chunk = frontier[b_start : b_start + 4096]
                        keys = batch_canonical_keys_np([item[0] for item in chunk])
                        for (mid_v, prefix_path, _), kz in zip(chunk, keys):
                            if self._contains_any_level(kz):
                                suffix_path = self.solve_known_vec(mid_v)
                                if suffix_path is not None:
                                    full_path = prefix_path + suffix_path
                                    if apply_turns_vec(vec, full_path) == SOLVED_VEC:
                                        return full_path
        return None
    def optimize_full_path_mitm(self, turns: tuple[int, ...], max_extra_steps: int = 4) -> tuple[int, ...]:
        pass1 = self.optimize_window_pass(turns)
        if not pass1:
            return pass1
        states_from_solved = [SOLVED_VEC]
        cur = SOLVED_VEC
        for tid in reversed(pass1):
            cur = unturn_vec(cur, tid)
            states_from_solved.append(cur)
        max_known = self.depth - 1
        best_split = 0
        best_suffix = ()
        for k in range(1, min(len(states_from_solved), max_known + 1)):
            opt = self.solve_known_vec(states_from_solved[k])
            if opt is not None:
                best_split = k
                best_suffix = opt
        upper = min(len(states_from_solved) - 1, max_known + max_extra_steps)
        for k in range(upper, max_known, -1):
            if k - best_split <= len(best_suffix):
                break
            opt = self.solve_meet_in_middle(states_from_solved[k], max_extra_steps=max_extra_steps)
            if opt is not None and len(opt) < k:
                best_split = k
                best_suffix = opt
                break
        prefix = pass1[: len(pass1) - best_split]
        return prefix + best_suffix
