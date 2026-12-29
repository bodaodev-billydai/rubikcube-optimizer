#===cube_core.py===
"""
cube_core.py
魔方群论核心变换模块（扁平 20 维向量 + 预计算查表 LUT 加速版，12 操作 QTM 模式）。
"""

SOLVED_VEC = (
    0, 1, 2, 3, 4, 5, 6, 7,
    0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22,
)

SOLVED_CUBE = (SOLVED_VEC[:8], SOLVED_VEC[8:])
MAX_VEC_SENTINEL = (24,) * 20
MAX_CUBE_SENTINEL = ((24,) * 8, (24,) * 12)


def to_flat(cube: tuple) -> tuple[int, ...]:
    return cube[0] + cube[1]


def from_flat(vec: tuple[int, ...]) -> tuple:
    return (vec[:8], vec[8:])


_TURN_TOP1 = (((0, 1, 2, 3), (1, 2, 3, 0), (0, 0, 0, 0)), ((0, 1, 2, 3), (1, 2, 3, 0), (0, 0, 0, 0)), ((0,), (0,), (0,)))
_TURN_TOP3 = (((0, 1, 2, 3), (3, 0, 1, 2), (0, 0, 0, 0)), ((0, 1, 2, 3), (3, 0, 1, 2), (0, 0, 0, 0)), ((0,), (0,), (0,)))
_TURN_LEFT1 = (((0, 3, 4, 7), (3, 4, 7, 0), (1, 2, 1, 2)), ((3, 11, 7, 8), (11, 7, 8, 3), (1, 1, 1, 1)), ((1,), (1,), (0,)))
_TURN_LEFT3 = (((0, 3, 4, 7), (7, 0, 3, 4), (1, 2, 1, 2)), ((3, 11, 7, 8), (8, 3, 11, 7), (1, 1, 1, 1)), ((1,), (1,), (0,)))
_TURN_REAR1 = (((0, 7, 6, 1), (7, 6, 1, 0), (2, 1, 2, 1)), ((0, 8, 6, 9), (8, 6, 9, 0), (0, 0, 0, 0)), ((2,), (2,), (0,)))
_TURN_REAR3 = (((0, 7, 6, 1), (1, 0, 7, 6), (2, 1, 2, 1)), ((0, 8, 6, 9), (9, 0, 8, 6), (0, 0, 0, 0)), ((2,), (2,), (0,)))
_TURN_RIGHT1 = (((1, 6, 5, 2), (6, 5, 2, 1), (2, 1, 2, 1)), ((1, 9, 5, 10), (9, 5, 10, 1), (1, 1, 1, 1)), ((3,), (3,), (0,)))
_TURN_RIGHT3 = (((1, 6, 5, 2), (2, 1, 6, 5), (2, 1, 2, 1)), ((1, 9, 5, 10), (10, 1, 9, 5), (1, 1, 1, 1)), ((3,), (3,), (0,)))
_TURN_FRONT1 = (((2, 5, 4, 3), (5, 4, 3, 2), (2, 1, 2, 1)), ((2, 10, 4, 11), (10, 4, 11, 2), (0, 0, 0, 0)), ((4,), (4,), (0,)))
_TURN_FRONT3 = (((2, 5, 4, 3), (3, 2, 5, 4), (2, 1, 2, 1)), ((2, 10, 4, 11), (11, 2, 10, 4), (0, 0, 0, 0)), ((4,), (4,), (0,)))
_TURN_BOTTOM1 = (((4, 5, 6, 7), (5, 6, 7, 4), (0, 0, 0, 0)), ((4, 5, 6, 7), (5, 6, 7, 4), (0, 0, 0, 0)), ((5,), (5,), (0,)))
_TURN_BOTTOM3 = (((4, 5, 6, 7), (7, 4, 5, 6), (0, 0, 0, 0)), ((4, 5, 6, 7), (7, 4, 5, 6), (0, 0, 0, 0)), ((5,), (5,), (0,)))

_TURN_TOP2 = (((0, 1, 2, 3), (2, 3, 0, 1), (0, 0, 0, 0)), ((0, 1, 2, 3), (2, 3, 0, 1), (0, 0, 0, 0)), ((0,), (0,), (0,)))
_TURN_LEFT2 = (((0, 3, 4, 7), (4, 7, 0, 3), (0, 0, 0, 0)), ((3, 11, 7, 8), (7, 8, 3, 11), (0, 0, 0, 0)), ((1,), (1,), (0,)))
_TURN_REAR2 = (((0, 7, 6, 1), (6, 1, 0, 7), (0, 0, 0, 0)), ((0, 8, 6, 9), (6, 9, 0, 8), (0, 0, 0, 0)), ((2,), (2,), (0,)))
_TURN_RIGHT2 = (((1, 6, 5, 2), (5, 2, 1, 6), (0, 0, 0, 0)), ((1, 9, 5, 10), (5, 10, 1, 9), (0, 0, 0, 0)), ((3,), (3,), (0,)))
_TURN_FRONT2 = (((2, 5, 4, 3), (4, 3, 2, 5), (0, 0, 0, 0)), ((2, 10, 4, 11), (4, 11, 2, 10), (0, 0, 0, 0)), ((4,), (4,), (0,)))
_TURN_BOTTOM2 = (((4, 5, 6, 7), (6, 7, 4, 5), (0, 0, 0, 0)), ((4, 5, 6, 7), (6, 7, 4, 5), (0, 0, 0, 0)), ((5,), (5,), (0,)))


TURN_Q = (
    _TURN_TOP1, _TURN_TOP3, _TURN_LEFT1, _TURN_LEFT3, _TURN_REAR1, _TURN_REAR3,
    _TURN_RIGHT1, _TURN_RIGHT3, _TURN_FRONT1, _TURN_FRONT3, _TURN_BOTTOM1, _TURN_BOTTOM3,
    _TURN_TOP2, _TURN_LEFT2, _TURN_REAR2, _TURN_RIGHT2, _TURN_FRONT2, _TURN_BOTTOM2,
)
UNTURN_TURN_IDS = (1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 12, 13, 14, 15, 16, 17)
UNTURN_Q = (
    _TURN_TOP3, _TURN_TOP1, _TURN_LEFT3, _TURN_LEFT1, _TURN_REAR3, _TURN_REAR1,
    _TURN_RIGHT3, _TURN_RIGHT1, _TURN_FRONT3, _TURN_FRONT1, _TURN_BOTTOM3, _TURN_BOTTOM1,
)

TURN_SHORT_NAMES = ("U", "u", "L", "l", "B", "b", "R", "r", "F", "f", "D", "d")
TURN_FULL_NAMES = ("up", "up'", "left", "left'", "back", "back'", "right", "right'", "front", "front'", "down", "down'")

_NAME_TO_TURN_ID = {}
for _idx, (_sn, _fn) in enumerate(zip(TURN_SHORT_NAMES, TURN_FULL_NAMES)):
    _NAME_TO_TURN_ID[_sn] = _idx
    _NAME_TO_TURN_ID[_fn] = _idx


def format_turns(turn_ids: tuple[int, ...]) -> str:
    return "".join(TURN_SHORT_NAMES[tid] for tid in turn_ids)

def _build_turn_tables():
    sparse_tables = []
    for move in TURN_Q:
        tcs, tes, _ = move
        ops = []
        for src, dst, twist in zip(*tcs):
            vmap = tuple((v + twist * 8) % 24 for v in range(24))
            ops.append((dst, src, vmap))
        for src, dst, flip in zip(*tes):
            vmap = tuple(v ^ flip for v in range(24))
            ops.append((dst + 8, src + 8, vmap))
        sparse_tables.append(tuple(ops))
    return tuple(sparse_tables)


TURN_SPARSE_LUT = _build_turn_tables()


def turn_vec(vec: tuple[int, ...], turn_id: int) -> tuple[int, ...]:
    lst = list(vec)
    for dst, src, vmap in TURN_SPARSE_LUT[turn_id]:
        lst[dst] = vmap[vec[src]]
    return tuple(lst)


def unturn_vec(vec: tuple[int, ...], turn_id: int) -> tuple[int, ...]:
    return turn_vec(vec, turn_id ^ 1)


def apply_turns_vec(vec: tuple[int, ...], turn_ids) -> tuple[int, ...]:
    for tid in turn_ids:
        vec = turn_vec(vec, tid)
    return vec


def joint_vec(vec1: tuple[int, ...], *vecs: tuple[int, ...]) -> tuple[int, ...]:
    res = vec1
    for v in vecs:
        c_part = tuple((res[val & 7] + (val >> 3) * 8) % 24 for val in v[:8])
        e_part = tuple((res[8 + (val >> 1)] ^ (val & 1)) % 24 for val in v[8:])
        res = c_part + e_part
    return res


def reverse_vec(vec: tuple[int, ...]) -> tuple[int, ...]:
    out = [0] * 20
    for i in range(8):
        ori, pos = divmod(vec[i], 8)
        out[pos] = (i + 24 - 8 * ori) % 24
    for i in range(12):
        pos, ori = divmod(vec[8 + i], 2)
        out[8 + pos] = (i * 2) ^ ori
    return tuple(out)


def normalize_pair_vec(vec_a: tuple[int, ...], vec_b: tuple[int, ...]) -> tuple[int, ...]:
    """
    将任意两点 (vec_a -> vec_b) 归一化为等价的单端状态 target，
    满足: 从 vec_a 走到 vec_b 的任意路径 P，与从 SOLVED_VEC 走到 target 的路径 P 完全相同！
    """
    # 数学本质: B = P(A) => P = B * A^{-1}
    return joint_vec(vec_b, reverse_vec(vec_a))


MIRROR_X_TURNS = (1, 0, 7, 6, 5, 4, 3, 2, 9, 8, 11, 10)
REVERSE_TURNS = (1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10)
REVERSE_ROLL_IDS = (0, 3, 2, 1, 12, 23, 6, 17, 8, 9, 10, 11, 4, 19, 14, 21, 20, 7, 18, 13, 16, 15, 22, 5)

_MIRROR_X_MAPPING = (
    (1, 0, 3, 2, 5, 4, 7, 6),
    (0, 3, 2, 1, 4, 7, 6, 5, 9, 8, 11, 10),
)

ROLL_MAPPINGS = (
    (((0, 1, 2, 3, 4, 5, 6, 7), (0, 0, 0, 0, 0, 0, 0, 0)), ((0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11), (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)), ((0, 1, 2, 3, 4, 5), (0, 0, 0, 0, 0, 0))),
    (((3, 2, 5, 4, 7, 6, 1, 0), (1, 2, 1, 2, 1, 2, 1, 2)), ((2, 10, 4, 11, 6, 9, 0, 8, 3, 1, 5, 7), (1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1)), ((4, 1, 0, 3, 5, 2), (0, 0, 0, 0, 0, 0))),
    (((4, 5, 6, 7, 0, 1, 2, 3), (0, 0, 0, 0, 0, 0, 0, 0)), ((4, 5, 6, 7, 0, 1, 2, 3, 11, 10, 9, 8), (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)), ((5, 1, 4, 3, 2, 0), (0, 0, 0, 0, 0, 0))),
    (((7, 6, 1, 0, 3, 2, 5, 4), (1, 2, 1, 2, 1, 2, 1, 2)), ((6, 9, 0, 8, 2, 10, 4, 11, 7, 5, 1, 3), (1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1)), ((2, 1, 5, 3, 0, 4), (0, 0, 0, 0, 0, 0))),
    (((1, 6, 5, 2, 3, 4, 7, 0), (2, 1, 2, 1, 2, 1, 2, 1)), ((9, 5, 10, 1, 11, 7, 8, 3, 0, 6, 4, 2), (0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0)), ((3, 0, 2, 5, 4, 1), (0, 0, 0, 0, 0, 0))),
    (((2, 1, 6, 5, 4, 7, 0, 3), (2, 1, 2, 1, 2, 1, 2, 1)), ((1, 9, 5, 10, 7, 8, 3, 11, 2, 0, 6, 4), (0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1)), ((3, 4, 0, 2, 5, 1), (0, 0, 0, 0, 0, 0))),
    (((5, 2, 1, 6, 7, 0, 3, 4), (2, 1, 2, 1, 2, 1, 2, 1)), ((10, 1, 9, 5, 8, 3, 11, 7, 4, 2, 0, 6), (0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0)), ((3, 5, 4, 0, 2, 1), (0, 0, 0, 0, 0, 0))),
    (((6, 5, 2, 1, 0, 3, 4, 7), (2, 1, 2, 1, 2, 1, 2, 1)), ((5, 10, 1, 9, 3, 11, 7, 8, 6, 4, 2, 0), (0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1)), ((3, 2, 5, 4, 0, 1), (0, 0, 0, 0, 0, 0))),
    (((6, 7, 4, 5, 2, 3, 0, 1), (0, 0, 0, 0, 0, 0, 0, 0)), ((6, 7, 4, 5, 2, 3, 0, 1, 9, 8, 11, 10), (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)), ((5, 3, 2, 1, 4, 0), (0, 0, 0, 0, 0, 0))),
    (((1, 0, 7, 6, 5, 4, 3, 2), (1, 2, 1, 2, 1, 2, 1, 2)), ((0, 8, 6, 9, 4, 11, 2, 10, 1, 3, 7, 5), (1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1)), ((2, 3, 0, 1, 5, 4), (0, 0, 0, 0, 0, 0))),
    (((2, 3, 0, 1, 6, 7, 4, 5), (0, 0, 0, 0, 0, 0, 0, 0)), ((2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9), (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)), ((0, 3, 4, 1, 2, 5), (0, 0, 0, 0, 0, 0))),
    (((5, 4, 3, 2, 1, 0, 7, 6), (1, 2, 1, 2, 1, 2, 1, 2)), ((4, 11, 2, 10, 0, 8, 6, 9, 5, 7, 3, 1), (1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1)), ((4, 3, 5, 1, 0, 2), (0, 0, 0, 0, 0, 0))),
    (((7, 0, 3, 4, 5, 2, 1, 6), (2, 1, 2, 1, 2, 1, 2, 1)), ((8, 3, 11, 7, 10, 1, 9, 5, 6, 0, 2, 4), (0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0)), ((1, 5, 2, 0, 4, 3), (0, 0, 0, 0, 0, 0))),
    (((0, 3, 4, 7, 6, 5, 2, 1), (2, 1, 2, 1, 2, 1, 2, 1)), ((3, 11, 7, 8, 5, 10, 1, 9, 0, 2, 4, 6), (0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1)), ((1, 2, 0, 4, 5, 3), (0, 0, 0, 0, 0, 0))),
    (((3, 4, 7, 0, 1, 6, 5, 2), (2, 1, 2, 1, 2, 1, 2, 1)), ((11, 7, 8, 3, 9, 5, 10, 1, 2, 4, 6, 0), (0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0)), ((1, 0, 4, 5, 2, 3), (0, 0, 0, 0, 0, 0))),
    (((4, 7, 0, 3, 2, 1, 6, 5), (2, 1, 2, 1, 2, 1, 2, 1)), ((7, 8, 3, 11, 1, 9, 5, 10, 4, 6, 0, 2), (0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1)), ((1, 4, 5, 2, 0, 3), (0, 0, 0, 0, 0, 0))),
    (((3, 0, 1, 2, 5, 6, 7, 4), (0, 0, 0, 0, 0, 0, 0, 0)), ((3, 0, 1, 2, 5, 6, 7, 4, 11, 8, 9, 10), (0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1)), ((0, 4, 1, 2, 3, 5), (0, 0, 0, 0, 0, 0))),
    (((4, 3, 2, 5, 6, 1, 0, 7), (1, 2, 1, 2, 1, 2, 1, 2)), ((11, 2, 10, 4, 9, 0, 8, 6, 7, 3, 1, 5), (1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1)), ((4, 5, 1, 0, 3, 2), (0, 0, 0, 0, 0, 0))),
    (((7, 4, 5, 6, 1, 2, 3, 0), (0, 0, 0, 0, 0, 0, 0, 0)), ((7, 4, 5, 6, 1, 2, 3, 0, 8, 11, 10, 9), (0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1)), ((5, 2, 1, 4, 3, 0), (0, 0, 0, 0, 0, 0))),
    (((0, 7, 6, 1, 2, 5, 4, 3), (1, 2, 1, 2, 1, 2, 1, 2)), ((8, 6, 9, 0, 10, 4, 11, 2, 3, 7, 5, 1), (1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1)), ((2, 0, 1, 5, 3, 4), (0, 0, 0, 0, 0, 0))),
    (((1, 2, 3, 0, 7, 4, 5, 6), (0, 0, 0, 0, 0, 0, 0, 0)), ((1, 2, 3, 0, 7, 4, 5, 6, 9, 10, 11, 8), (0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1)), ((0, 2, 3, 4, 1, 5), (0, 0, 0, 0, 0, 0))),
    (((2, 5, 4, 3, 0, 7, 6, 1), (1, 2, 1, 2, 1, 2, 1, 2)), ((10, 4, 11, 2, 8, 6, 9, 0, 1, 5, 7, 3), (1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1)), ((4, 0, 3, 5, 1, 2), (0, 0, 0, 0, 0, 0))),
    (((5, 6, 7, 4, 3, 0, 1, 2), (0, 0, 0, 0, 0, 0, 0, 0)), ((5, 6, 7, 4, 3, 0, 1, 2, 10, 9, 8, 11), (0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1)), ((5, 4, 3, 2, 1, 0), (0, 0, 0, 0, 0, 0))),
    (((6, 1, 0, 7, 4, 3, 2, 5), (1, 2, 1, 2, 1, 2, 1, 2)), ((9, 0, 8, 6, 11, 2, 10, 4, 5, 1, 3, 7), (1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1)), ((2, 5, 3, 0, 1, 4), (0, 0, 0, 0, 0, 0))),
)

ROLL_TURNS = tuple(
    tuple(c * 2 + offset for c in mapping[2][0] for offset in (0, 1))
    for mapping in ROLL_MAPPINGS
)


def _build_symmetry_luts():
    roll_luts = []
    for (c_to, c_ori), (e_to, e_ori), _ in ROLL_MAPPINGS:
        src_idx = [0] * 20
        val_maps = [None] * 20

        for i in range(8):
            di = c_to[i]
            src_idx[di] = i
            vmap = [0] * 24
            for pv in range(24):
                ori, pos = divmod(pv, 8)

TURN_SHORT_NAMES = ("U", "u", "L", "l", "B", "b", "R", "r", "F", "f", "D", "d", "U2", "L2", "B2", "R2", "F2", "D2")
TURN_FULL_NAMES = (
    "up", "up'", "left", "left'", "back", "back'", "right", "right'", "front", "front'", "down", "down'",
    "up2", "left2", "back2", "right2", "front2", "down2",
)

_NAME_TO_TURN_ID = {}

for _idx, (_sn, _fn) in enumerate(zip(TURN_SHORT_NAMES, TURN_FULL_NAMES)):
    _NAME_TO_TURN_ID[_sn] = _idx
    _NAME_TO_TURN_ID[_fn] = _idx

def parse_path_str(path_str: str) -> tuple[int, ...]:
    res = []
    i = 0
    while i < len(path_str):
        if i + 1 < len(path_str) and path_str[i + 1] == "2":
            res.append(_NAME_TO_TURN_ID[path_str[i : i + 2]])
            i += 2
        else:
            res.append(_NAME_TO_TURN_ID[path_str[i]])
            i += 1
    return tuple(res)

# --- 预编译 18 种单步转动的纯查表矩阵: TURN_LUT[turn_id][slot_idx][val] -> new_val ---
# 同时记录紧凑受影响槽位: TURN_SPARSE[turn_id] = tuple((dst_slot, src_slot, val_map_tuple), ...)
def _build_turn_tables():
    sparse_tables = []
    for move in TURN_Q:
        tcs, tes, _ = move
        ops = []
        for src, dst, twist in zip(*tcs):
            vmap = tuple((v + twist * 8) % 24 for v in range(24))
            ops.append((dst, src, vmap))
        for src, dst, flip in zip(*tes):
            vmap = tuple(v ^ flip for v in range(24))
            ops.append((dst + 8, src + 8, vmap))
        sparse_tables.append(tuple(ops))
    return tuple(sparse_tables)


TURN_SPARSE_LUT = _build_turn_tables()


def turn_vec(vec: tuple[int, ...], turn_id: int) -> tuple[int, ...]:
    """对 20 维扁平向量执行单步转动（仅更新受影响的 8 个槽位，纯查表无算术运算）。"""
    lst = list(vec)
    for dst, src, vmap in TURN_SPARSE_LUT[turn_id]:
        lst[dst] = vmap[vec[src]]
    return tuple(lst)

def unturn_vec(vec: tuple[int, ...], turn_id: int) -> tuple[int, ...]:
    return turn_vec(vec, UNTURN_TURN_IDS[turn_id])

def apply_turns_vec(vec: tuple[int, ...], turn_ids) -> tuple[int, ...]:
    for tid in turn_ids:
        vec = turn_vec(vec, tid)
    return vec


def joint_vec(vec1: tuple[int, ...], *vecs: tuple[int, ...]) -> tuple[int, ...]:
    """20 维扁平向量的群乘法复合。"""
    res = vec1
    for v in vecs:
        c_part = tuple((res[val & 7] + (val >> 3) * 8) % 24 for val in v[:8])
        e_part = tuple((res[8 + (val >> 1)] ^ (val & 1)) % 24 for val in v[8:])
        res = c_part + e_part
    return res


def reverse_vec(vec: tuple[int, ...]) -> tuple[int, ...]:
    """20 维扁平向量的群逆元。"""
    out = [0] * 20
    for i in range(8):
        ori, pos = divmod(vec[i], 8)
        out[pos] = (i + 24 - 8 * ori) % 24
    for i in range(12):
        pos, ori = divmod(vec[8 + i], 2)
        out[8 + pos] = (i * 2) ^ ori
    return tuple(out)


def normalize_pair_vec(vec_a: tuple[int, ...], vec_b: tuple[int, ...]) -> tuple[int, ...]:
    """将任意两点 (vec_a -> vec_b) 归一化为 (SOLVED_VEC -> target_vec)。"""
    return joint_vec(reverse_vec(vec_a), vec_b)


# --- 对称变换映射与 48 对称查表矩阵 (24旋转 × 2镜像) ---
MIRROR_X_TURNS = (1, 0, 7, 6, 5, 4, 3, 2, 9, 8, 11, 10, 12, 15, 14, 13, 16, 17)
REVERSE_TURNS = (1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 12, 13, 14, 15, 16, 17)
REVERSE_ROLL_IDS = (0, 3, 2, 1, 12, 23, 6, 17, 8, 9, 10, 11, 4, 19, 14, 21, 20, 7, 18, 13, 16, 15, 22, 5)


_MIRROR_X_MAPPING = (
    (1, 0, 3, 2, 5, 4, 7, 6),
    (0, 3, 2, 1, 4, 7, 6, 5, 9, 8, 11, 10),
)

ROLL_MAPPINGS = (
    (((0, 1, 2, 3, 4, 5, 6, 7), (0, 0, 0, 0, 0, 0, 0, 0)), ((0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11), (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)), ((0, 1, 2, 3, 4, 5), (0, 0, 0, 0, 0, 0))),
    (((3, 2, 5, 4, 7, 6, 1, 0), (1, 2, 1, 2, 1, 2, 1, 2)), ((2, 10, 4, 11, 6, 9, 0, 8, 3, 1, 5, 7), (1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1)), ((4, 1, 0, 3, 5, 2), (0, 0, 0, 0, 0, 0))),
    (((4, 5, 6, 7, 0, 1, 2, 3), (0, 0, 0, 0, 0, 0, 0, 0)), ((4, 5, 6, 7, 0, 1, 2, 3, 11, 10, 9, 8), (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)), ((5, 1, 4, 3, 2, 0), (0, 0, 0, 0, 0, 0))),
    (((7, 6, 1, 0, 3, 2, 5, 4), (1, 2, 1, 2, 1, 2, 1, 2)), ((6, 9, 0, 8, 2, 10, 4, 11, 7, 5, 1, 3), (1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1)), ((2, 1, 5, 3, 0, 4), (0, 0, 0, 0, 0, 0))),
    (((1, 6, 5, 2, 3, 4, 7, 0), (2, 1, 2, 1, 2, 1, 2, 1)), ((9, 5, 10, 1, 11, 7, 8, 3, 0, 6, 4, 2), (0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0)), ((3, 0, 2, 5, 4, 1), (0, 0, 0, 0, 0, 0))),
    (((2, 1, 6, 5, 4, 7, 0, 3), (2, 1, 2, 1, 2, 1, 2, 1)), ((1, 9, 5, 10, 7, 8, 3, 11, 2, 0, 6, 4), (0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1)), ((3, 4, 0, 2, 5, 1), (0, 0, 0, 0, 0, 0))),
    (((5, 2, 1, 6, 7, 0, 3, 4), (2, 1, 2, 1, 2, 1, 2, 1)), ((10, 1, 9, 5, 8, 3, 11, 7, 4, 2, 0, 6), (0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0)), ((3, 5, 4, 0, 2, 1), (0, 0, 0, 0, 0, 0))),
    (((6, 5, 2, 1, 0, 3, 4, 7), (2, 1, 2, 1, 2, 1, 2, 1)), ((5, 10, 1, 9, 3, 11, 7, 8, 6, 4, 2, 0), (0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1)), ((3, 2, 5, 4, 0, 1), (0, 0, 0, 0, 0, 0))),
    (((6, 7, 4, 5, 2, 3, 0, 1), (0, 0, 0, 0, 0, 0, 0, 0)), ((6, 7, 4, 5, 2, 3, 0, 1, 9, 8, 11, 10), (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)), ((5, 3, 2, 1, 4, 0), (0, 0, 0, 0, 0, 0))),
    (((1, 0, 7, 6, 5, 4, 3, 2), (1, 2, 1, 2, 1, 2, 1, 2)), ((0, 8, 6, 9, 4, 11, 2, 10, 1, 3, 7, 5), (1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1)), ((2, 3, 0, 1, 5, 4), (0, 0, 0, 0, 0, 0))),
    (((2, 3, 0, 1, 6, 7, 4, 5), (0, 0, 0, 0, 0, 0, 0, 0)), ((2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9), (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)), ((0, 3, 4, 1, 2, 5), (0, 0, 0, 0, 0, 0))),
    (((5, 4, 3, 2, 1, 0, 7, 6), (1, 2, 1, 2, 1, 2, 1, 2)), ((4, 11, 2, 10, 0, 8, 6, 9, 5, 7, 3, 1), (1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1)), ((4, 3, 5, 1, 0, 2), (0, 0, 0, 0, 0, 0))),
    (((7, 0, 3, 4, 5, 2, 1, 6), (2, 1, 2, 1, 2, 1, 2, 1)), ((8, 3, 11, 7, 10, 1, 9, 5, 6, 0, 2, 4), (0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0)), ((1, 5, 2, 0, 4, 3), (0, 0, 0, 0, 0, 0))),
    (((0, 3, 4, 7, 6, 5, 2, 1), (2, 1, 2, 1, 2, 1, 2, 1)), ((3, 11, 7, 8, 5, 10, 1, 9, 0, 2, 4, 6), (0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1)), ((1, 2, 0, 4, 5, 3), (0, 0, 0, 0, 0, 0))),
    (((3, 4, 7, 0, 1, 6, 5, 2), (2, 1, 2, 1, 2, 1, 2, 1)), ((11, 7, 8, 3, 9, 5, 10, 1, 2, 4, 6, 0), (0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0)), ((1, 0, 4, 5, 2, 3), (0, 0, 0, 0, 0, 0))),
    (((4, 7, 0, 3, 2, 1, 6, 5), (2, 1, 2, 1, 2, 1, 2, 1)), ((7, 8, 3, 11, 1, 9, 5, 10, 4, 6, 0, 2), (0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1)), ((1, 4, 5, 2, 0, 3), (0, 0, 0, 0, 0, 0))),
    (((3, 0, 1, 2, 5, 6, 7, 4), (0, 0, 0, 0, 0, 0, 0, 0)), ((3, 0, 1, 2, 5, 6, 7, 4, 11, 8, 9, 10), (0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1)), ((0, 4, 1, 2, 3, 5), (0, 0, 0, 0, 0, 0))),
    (((4, 3, 2, 5, 6, 1, 0, 7), (1, 2, 1, 2, 1, 2, 1, 2)), ((11, 2, 10, 4, 9, 0, 8, 6, 7, 3, 1, 5), (1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1)), ((4, 5, 1, 0, 3, 2), (0, 0, 0, 0, 0, 0))),
    (((7, 4, 5, 6, 1, 2, 3, 0), (0, 0, 0, 0, 0, 0, 0, 0)), ((7, 4, 5, 6, 1, 2, 3, 0, 8, 11, 10, 9), (0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1)), ((5, 2, 1, 4, 3, 0), (0, 0, 0, 0, 0, 0))),
    (((0, 7, 6, 1, 2, 5, 4, 3), (1, 2, 1, 2, 1, 2, 1, 2)), ((8, 6, 9, 0, 10, 4, 11, 2, 3, 7, 5, 1), (1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1)), ((2, 0, 1, 5, 3, 4), (0, 0, 0, 0, 0, 0))),
    (((1, 2, 3, 0, 7, 4, 5, 6), (0, 0, 0, 0, 0, 0, 0, 0)), ((1, 2, 3, 0, 7, 4, 5, 6, 9, 10, 11, 8), (0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1)), ((0, 2, 3, 4, 1, 5), (0, 0, 0, 0, 0, 0))),
    (((2, 5, 4, 3, 0, 7, 6, 1), (1, 2, 1, 2, 1, 2, 1, 2)), ((10, 4, 11, 2, 8, 6, 9, 0, 1, 5, 7, 3), (1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1)), ((4, 0, 3, 5, 1, 2), (0, 0, 0, 0, 0, 0))),
    (((5, 6, 7, 4, 3, 0, 1, 2), (0, 0, 0, 0, 0, 0, 0, 0)), ((5, 6, 7, 4, 3, 0, 1, 2, 10, 9, 8, 11), (0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1)), ((5, 4, 3, 2, 1, 0), (0, 0, 0, 0, 0, 0))),
    (((6, 1, 0, 7, 4, 3, 2, 5), (1, 2, 1, 2, 1, 2, 1, 2)), ((9, 0, 8, 6, 11, 2, 10, 4, 5, 1, 3, 7), (1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1)), ((2, 5, 3, 0, 1, 4), (0, 0, 0, 0, 0, 0))),
    )

ROLL_TURNS = tuple(
    tuple(c * 2 + offset for c in mapping[2][0] for offset in (0, 1))
    + tuple(12 + c for c in mapping[2][0])
    for mapping in ROLL_MAPPINGS
)


def _build_symmetry_luts():
    """
    预计算 24 种整体旋转与镜像的 20 维纯下标查表矩阵:
    - ROLL_LUT[rid] = (src_indices_tuple, val_maps_tuple)
      即 new_vec[dst] = val_maps[dst][old_vec[src_indices[dst]]]
    - MIRROR_X_LUT = (src_indices_tuple, val_maps_tuple)
    """
    roll_luts = []
    for (c_to, c_ori), (e_to, e_ori), _ in ROLL_MAPPINGS:
        src_idx = [0] * 20
        val_maps = [None] * 20

        for i in range(8):
            di = c_to[i]
            src_idx[di] = i
            vmap = [0] * 24
            for pv in range(24):
                ori, pos = divmod(pv, 8)
                dpos = c_to[pos]
                dori = ori + c_ori[dpos] - c_ori[di]
                vmap[pv] = (dori * 8 + dpos) % 24
            val_maps[di] = tuple(vmap)

        for i in range(12):
            di = e_to[i]
            src_idx[8 + di] = 8 + i
            vmap = [0] * 24
            for pv in range(24):
                pos, ori = divmod(pv, 2)
                dpos = e_to[pos]
                dori = (ori + e_ori[dpos] - e_ori[di]) & 1
                vmap[pv] = (dpos << 1) ^ dori
            val_maps[8 + di] = tuple(vmap)

        roll_luts.append((tuple(src_idx), tuple(val_maps)))

    c_pair, e_pair = _MIRROR_X_MAPPING
    m_src = [0] * 20
    m_vmaps = [None] * 20

    for i in range(8):
        m_src[i] = c_pair[i]
        vmap = [0] * 24
        for pv in range(24):
            ori, pos = divmod(pv, 8)
            vmap[pv] = ((3 - ori) * 8 + c_pair[pos]) % 24 if ori else c_pair[pos]
        m_vmaps[i] = tuple(vmap)

    for i in range(12):
        m_src[8 + i] = 8 + e_pair[i]
        vmap = [0] * 24
        for pv in range(24):
            pos, ori = divmod(pv, 2)
            vmap[pv] = (e_pair[pos] << 1) ^ ori
        m_vmaps[8 + i] = tuple(vmap)

    return tuple(roll_luts), (tuple(m_src), tuple(m_vmaps))


ROLL_LUT, MIRROR_X_LUT = _build_symmetry_luts()


def roll_vec(vec: tuple[int, ...], roll_id: int) -> tuple[int, ...]:
    """纯查表整体旋转（零 divmod / 取模运算）。"""
    src_idx, val_maps = ROLL_LUT[roll_id]
    return tuple(val_maps[d][vec[src_idx[d]]] for d in range(20))


def mirror_x_vec(vec: tuple[int, ...]) -> tuple[int, ...]:
    """纯查表 X 轴镜像（零 divmod / 取模运算）。"""
    src_idx, val_maps = MIRROR_X_LUT
    return tuple(val_maps[d][vec[src_idx[d]]] for d in range(20))


# --- 保持与旧双元组 API 完全兼容的包装函数 ---
def turn_cube(cube: tuple, move) -> tuple:
    tid = move if isinstance(move, int) else TURN_Q.index(move)
    return from_flat(turn_vec(to_flat(cube), tid))


def unturn_cube(cube: tuple, turn_id: int) -> tuple:
    return from_flat(unturn_vec(to_flat(cube), turn_id))


def apply_turns(cube: tuple, turn_ids) -> tuple:
    return from_flat(apply_turns_vec(to_flat(cube), turn_ids))


def joint(cube1: tuple, *cubes: tuple) -> tuple:
    return from_flat(joint_vec(to_flat(cube1), *(to_flat(c) for c in cubes)))


def reverse_cube(cube: tuple) -> tuple:
    return from_flat(reverse_vec(to_flat(cube)))


def normalize_pair(state_a: tuple, state_b: tuple) -> tuple:
    return from_flat(normalize_pair_vec(to_flat(state_a), to_flat(state_b)))


def mirror_x(cube: tuple) -> tuple:
    return from_flat(mirror_x_vec(to_flat(cube)))


def roll_cube(cube: tuple, roll_id: int) -> tuple:
    return from_flat(roll_vec(to_flat(cube), roll_id))


TURNED1_Q = tuple(turn_cube(SOLVED_CUBE, t) for t in range(12))