#===cube_symmetry.py===
"""
cube_symmetry.py
96倍群对称归约（全扁平 20 维向量查表加速版）、逆向还原及全路径滑动窗口优化引擎。
"""

from cube_core import (
    MAX_VEC_SENTINEL,
    MIRROR_X_TURNS,
    REVERSE_ROLL_IDS,
    REVERSE_TURNS,
    ROLL_TURNS,
    SOLVED_VEC,
    TURN_Q,
    UNTURN_TURN_IDS,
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


#def get_canonical_with_turns(zipped: int, bound_turns: int) -> tuple[int, int]:
#    base_vec = unzip_vec(zipped)
#    t_first, t_last = unbind_turns(bound_turns)
#    eigen_vec = MAX_VEC_SENTINEL
#    eigen_turns = bound_turns
#
#    cur_vec = base_vec
#    for _ in range(2):
#        f_turn, l_turn = t_first, t_last
#        for _ in range(2):
#            for rid in range(24):
#                rolled = roll_vec(cur_vec, rid)
#                if rolled < eigen_vec:
#                    eigen_vec = rolled
#                    eigen_turns = bind_turns(ROLL_TURNS[rid][f_turn], ROLL_TURNS[rid][l_turn])
#            cur_vec = reverse_vec(cur_vec)
#            f_turn, l_turn = REVERSE_TURNS[l_turn], REVERSE_TURNS[f_turn]
#
#        cur_vec = mirror_x_vec(base_vec)
#        t_first, t_last = MIRROR_X_TURNS[t_first], MIRROR_X_TURNS[t_last]
#
#    return zip_vec(eigen_vec), eigen_turns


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
            # 同一面连续转动在 18 操作 HTM 下直接剪枝（如 U 接 U、U 接 u、U 接 U2 全部冗余）
            if cur_face == last_face:
                continue
        yield turn_vec(vec, tid), tid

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



class KnownCubeDB:
    """加载已生成的各层代表元库，用于最短距离查询、滑动窗口优化及后缀最优压缩。"""

    def __init__(self, prefix: str = "fin_", max_depth: int | None = None):
        self.prefix = prefix
        avail = latest_known_level(prefix)
        self.depth = avail if max_depth is None else min(avail, max_depth)
        self.tables: list[dict[int, int]] = []
        self._load()

    def _load(self):
        with open_storage(self.prefix, "rb") as store:
            for lvl in range(self.depth):
                self.tables.append(dict(store.iter_all(lvl)))
        if self.tables:
            self.tables[0][zip_vec(SOLVED_VEC)] = 0

    def lookup_distance_vec(self, vec: tuple[int, ...]) -> int:
        kz, _, _, _ = get_canonical_info_vec(vec)
        for lvl, table in enumerate(self.tables):
            if kz in table:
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
#
#    def solve_known_vec(self, vec: tuple[int, ...]) -> tuple[int, ...] | None:
#        dist = self.lookup_distance_vec(vec)
#        if dist < 0:
#            return None
#        if dist == 0:
#            return ()
#        # 1. 尝试尾部走一步 (cur * tid -> nxt 距离为 dist - 1)
#        for nxt, tid in iter_next_vecs(vec):
#            kz, _, _, _ = get_canonical_info_vec(nxt)
#            if kz in self.tables[dist - 1]:
#                sub = self.solve_known_vec(nxt)
#                if sub is not None:
#                    return (tid,) + sub
#        # 2. 若尾部受对称逆元影响，尝试头部剥离一步 (rev(rev(cur) * tid) -> nxt 距离为 dist - 1)
#        # 此时 nxt = tid^{-1} * cur => cur = tid * nxt => 从 cur 走到 nxt 需在最前面执行 UNTURN_TURN_IDS[tid]
#        rev_cur = reverse_vec(vec)
#        for nxt_rev, tid in iter_next_vecs(rev_cur):
#            nxt = reverse_vec(nxt_rev)
#            kz, _, _, _ = get_canonical_info_vec(nxt)
#            if kz in self.tables[dist - 1]:
#                sub = self.solve_known_vec(nxt)
#                if sub is not None:
#                    for step in (tid, UNTURN_TURN_IDS[tid]):
#                        for cand in ((step,) + sub, sub + (step,)):
#                            if apply_turns_vec(vec, cand) == SOLVED_VEC:
#                                return cand
#        raise RuntimeError(f"Backtrack failed at remaining distance {dist}")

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