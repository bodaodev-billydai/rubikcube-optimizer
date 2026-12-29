#===cube_symmetry.py===
"""
cube_symmetry.py
96倍群对称归约（24整体旋转 × 2镜像 × 2路径逆转）、精确逆向还原，以及基于已知深度库的查表优化引擎。
"""

from cube_core import (
    MAX_CUBE_SENTINEL,
    MIRROR_X_TURNS,
    REVERSE_ROLL_IDS,
    REVERSE_TURNS,
    ROLL_TURNS,
    SOLVED_CUBE,
    TURN_Q,
    TURNED1_Q,
    apply_turns,
    joint,
    mirror_x,
    normalize_pair,
    reverse_cube,
    roll_cube,
    turn_cube,
    unturn_cube,
)
from cube_codec import (
    bind_turns,
    latest_known_level,
    open_storage,
    unbind_turns,
    unzip_cube,
    zip_cube,
)


def get_canonical_info(cube: tuple) -> tuple[int, int, bool, bool]:
    """
    计算魔方状态在 96 个等价态中的字典序最小代表元。
    返回: (zipped_eigen_cube, roll_id, is_reverse, is_mirror)
    """
    eigen_cube = MAX_CUBE_SENTINEL
    best_params = (0, False, False)

    for is_rev, rev_cube in ((False, cube), (True, reverse_cube(cube))):
        for is_mir, mir_cube in ((False, rev_cube), (True, mirror_x(rev_cube))):
            for rid in range(24):
                rolled = roll_cube(mir_cube, rid)
                if rolled < eigen_cube:
                    eigen_cube = rolled
                    best_params = (rid, is_rev, is_mir)

    return (zip_cube(eigen_cube), *best_params)


def get_canonical_with_turns(zipped: int, bound_turns: int) -> tuple[int, int]:
    """同时对压缩状态及其首尾操作做 96 倍等价归约。"""
    base_cube = unzip_cube(zipped)
    t_first, t_last = unbind_turns(bound_turns)
    eigen_cube = MAX_CUBE_SENTINEL
    eigen_turns = bound_turns

    cur_cube = base_cube
    for is_mir in range(2):
        f_turn, l_turn = t_first, t_last
        for is_rev in range(2):
            for rid in range(24):
                rolled = roll_cube(cur_cube, rid)
                if rolled < eigen_cube:
                    eigen_cube = rolled
                    eigen_turns = bind_turns(ROLL_TURNS[rid][f_turn], ROLL_TURNS[rid][l_turn])
            cur_cube = reverse_cube(cur_cube)
            f_turn, l_turn = REVERSE_TURNS[l_turn], REVERSE_TURNS[f_turn]

        cur_cube = mirror_x(base_cube)
        t_first, t_last = MIRROR_X_TURNS[t_first], MIRROR_X_TURNS[t_last]

    return zip_cube(eigen_cube), eigen_turns


def recover_from_canonical(eigen_cube: tuple, rid: int, is_reverse: bool, is_mirror: bool) -> tuple:
    """将标准代表元按逆变换参数还原回原始状态（与 sample21 严格一致）。"""
    c = roll_cube(eigen_cube, REVERSE_ROLL_IDS[rid])
    if is_mirror:
        c = mirror_x(c)
    if is_reverse:
        c = reverse_cube(c)
    return c


def map_turns_to_canonical(turns: tuple[int, ...], rid: int, is_reverse: bool, is_mirror: bool) -> tuple[int, ...]:
    """将原始操作序列映射为代表元坐标系下的操作序列。"""
    seq = list(turns)
    if is_reverse:
        seq = [t ^ 1 for t in reversed(seq)]
    if is_mirror:
        seq = [MIRROR_X_TURNS[t] for t in seq]
    seq = [ROLL_TURNS[rid][t] for t in seq]
    return tuple(seq)


def unmap_turns_from_canonical(canon_turns: tuple[int, ...], rid: int, is_reverse: bool, is_mirror: bool) -> tuple[int, ...]:
    """将代表元坐标系下的最优解序列还原回原始魔方坐标系。"""
    inv_rid = REVERSE_ROLL_IDS[rid]
    seq = [ROLL_TURNS[inv_rid][t] for t in canon_turns]
    if is_mirror:
        seq = [MIRROR_X_TURNS[t] for t in seq]
    if is_reverse:
        seq = [t ^ 1 for t in reversed(seq)]
    return tuple(seq)


def iter_next_cubes(cube: tuple, last_turn: int = -1):
    """遍历所有单步后继状态（自动跳过与上一步直接抵消的逆操作）。"""
    for tid in range(len(TURN_Q)):
        if last_turn >= 0 and (tid ^ 1) == last_turn:
            continue
        yield turn_cube(cube, tid), tid


class KnownCubeDB:
    """加载已生成的各层代表元库，用于最短距离查询与局部路径后缀优化。"""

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

    def lookup_distance(self, cube: tuple) -> int:
        """查询状态到复原态的最短步数；若超出已知库深度则返回 -1。"""
        kz, _, _, _ = get_canonical_info(cube)
        for lvl, table in enumerate(self.tables):
            if kz in table:
                return lvl
        return -1

    def solve_known(self, cube: tuple) -> tuple[int, ...] | None:
        """
        若状态在已知深度库内，利用层级递减回溯出绝对最短路径（无需依赖复杂首尾指针歧义）。
        """
        dist = self.lookup_distance(cube)
        if dist < 0:
            return None

        cur = cube
        path = []
        for rem in range(dist, 0, -1):
            found = False
            for nxt, tid in iter_next_cubes(cur):
                kz, _, _, _ = get_canonical_info(nxt)
                if kz in self.tables[rem - 1]:
                    path.append(tid)
                    cur = nxt
                    found = True
                    break
            if not found:
                raise RuntimeError(f"Backtrack failed at remaining distance {rem}")
        return tuple(path)

    def optimize_path_suffix(self, turns: tuple[int, ...]) -> tuple[int, ...]:
        """
        利用“固定端点为复原态的最优子结构性质”优化任意长路径的尾部：
        从复原态向前回溯，找到仍在已知深度库内的最远节点，用其绝对最短路径替换整段后缀。
        """
        if not turns:
            return turns

        # 逆向模拟，记录每一步对应的距离复原态状态
        states_from_solved = [SOLVED_CUBE]
        cur = SOLVED_CUBE
        for tid in reversed(turns):
            cur = unturn_cube(cur, tid)
            states_from_solved.append(cur)

        # 找到最后一个落在已知库内的状态（离起点最近的可优化点）
        best_split = 0
        best_suffix = ()
        for k in range(1, len(states_from_solved)):
            opt = self.solve_known(states_from_solved[k])
            if opt is not None:
                best_split = k
                best_suffix = opt
            elif k > self.depth:
                # 距离复原态超过已知深度后不可能再命中
                break

        prefix = turns[: len(turns) - best_split]
        return prefix + best_suffix

    def optimize_pair_path(self, state_a: tuple, state_b: tuple, path_a_to_b: tuple[int, ...]) -> tuple[int, ...]:
        """优化任意两状态 A -> B 之间的路径（通过左平移归一到复原态后优化）。"""
        # 验证路径合法性后直接对其后缀做复原态对齐优化
        assert apply_turns(state_a, path_a_to_b) == state_b, "Invalid path between state_a and state_b"
        return self.optimize_path_suffix(path_a_to_b)
