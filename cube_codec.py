#===cube_codec.py===
"""
cube_codec.py
二进制压缩编码与定长记录文件读写模块。
完全兼容历史生成的 raw_cube_*.dat / fin_cube_*.dat 文件格式（每条记录固定 13 字节槽位）。
"""

import os
from contextlib import contextmanager

# 9: 变基阶乘压缩 (9字节状态 + 1字节操作 = 10字节有效数据, 存入13字节槽位)
# 12: 24进制压缩 (12字节状态 + 1字节操作 = 13字节)
ZIP_MODE = 9
RECORD_STRIDE = 13  # 文件中每条记录固定步长，保持与历史文件兼容


def zip_cube(cube: tuple) -> int:
    """将内存状态元组压缩为紧凑整数。"""
    cr, ed = cube
    if ZIP_MODE == 9:
        val = 0
        t = 8
        cr_avail = list(range(8))
        for c in cr:
            pos = c & 7
            val = val * 3 + (c >> 3)
            val = val * t + cr_avail[pos]
            t -= 1
            for j in range(pos + 1, 8):
                cr_avail[j] -= 1

        t = 12
        ed_avail = list(range(12))
        for e in ed:
            pos = e >> 1
            val = val * t + ed_avail[pos]
            val = val * 2 + (e & 1)
            t -= 1
            for j in range(pos + 1, 12):
                ed_avail[j] -= 1
        return val

    elif ZIP_MODE == 12:
        val = 0
        for c in cr:
            val = val * 24 + c
        for e in ed:
            val = val * 24 + e
        return val

    raise ValueError(f"Unsupported ZIP_MODE: {ZIP_MODE}")


def unzip_cube(zipped: int) -> tuple:
    """将压缩整数还原为内存状态元组 ((8角块), (12棱块))。"""
    num = zipped
    if ZIP_MODE == 9:
        c_idx, e_ori = [], []
        t = 1
        for _ in range(12):
            ori = num & 1
            num >>= 1
            num, idx = divmod(num, t)
            c_idx.append(idx)
            e_ori.append(ori)
            t += 1

        ed_avail = list(range(12))
        edges = []
        for idx, ori in zip(reversed(c_idx), reversed(e_ori)):
            edges.append(ed_avail.pop(idx) * 2 + ori)

        c_idx, c_ori = [], []
        t = 1
        for _ in range(8):
            num, idx = divmod(num, t)
            num, ori = divmod(num, 3)
            c_idx.append(idx)
            c_ori.append(ori)
            t += 1

        cr_avail = list(range(8))
        corners = []
        for idx, ori in zip(reversed(c_idx), reversed(c_ori)):
            corners.append(cr_avail.pop(idx) + ori * 8)

        return (tuple(corners), tuple(edges))

    elif ZIP_MODE == 12:
        c = [0] * 20
        for i in reversed(range(20)):
            num, c[i] = divmod(num, 24)
        return (tuple(c[:8]), tuple(c[8:20]))

    raise ValueError(f"Unsupported ZIP_MODE: {ZIP_MODE}")


def bind_turns(first_turn: int, last_turn: int) -> int:
    """将首尾两步操作打包进单字节 (高4位首步, 低4位尾步)。"""
    return (first_turn << 4) | (last_turn & 0x0F)


def unbind_turns(bound: int) -> tuple[int, int]:
    """解包首尾两步操作 ID。"""
    return divmod(bound, 16)


def level_filename(level: int, prefix: str = "fin_") -> str:
    return f"{prefix}cube_{level + 1}.dat"


def latest_known_level(prefix: str = "fin_") -> int:
    """检测磁盘上已存在的最高层级文件。"""
    for lvl in reversed(range(26)):
        fn = level_filename(lvl, prefix)
        if os.path.exists(fn):
            size = os.path.getsize(fn)
            assert size % RECORD_STRIDE == 0, f"Corrupted level file size: {fn}"
            return lvl + 1
    return 0


class LevelStorage:
    """按层级管理定长二进制记录文件。"""

    def __init__(self, prefix: str = "fin_", mode: str = "rb"):
        self.prefix = prefix
        self.mode = mode
        self.files = {}

    def _get_file(self, level: int):
        if level not in self.files:
            fn = level_filename(level, self.prefix)
            self.files[level] = open(fn, self.mode)
        return self.files[level]

    def close_level(self, level: int):
        if level in self.files:
            self.files[level].flush()
            self.files[level].close()
            del self.files[level]

    def close_all(self):
        for lvl in list(self.files.keys()):
            self.close_level(lvl)

    def count(self, level: int) -> int:
        fn = level_filename(level, self.prefix)
        if not os.path.exists(fn):
            return 0
        return os.path.getsize(fn) // RECORD_STRIDE

    def get(self, level: int, index: int) -> tuple[int, int]:
        f = self._get_file(level)
        f.seek(index * RECORD_STRIDE, 0)
        zipped = int.from_bytes(f.read(ZIP_MODE), "little")
        turn_byte = int.from_bytes(f.read(1), "little")
        return zipped, turn_byte

    def iter_all(self, level: int):
        f = self._get_file(level)
        f.seek(0, 0)
        while True:
            raw_state = f.read(ZIP_MODE)
            if not raw_state or len(raw_state) < ZIP_MODE:
                break
            zipped = int.from_bytes(raw_state, "little")
            if zipped == 0 and level > 0:
                break
            turn_byte = int.from_bytes(f.read(1), "little")
            # 跳过填充字节以对齐 RECORD_STRIDE (13字节)
            pad = RECORD_STRIDE - ZIP_MODE - 1
            if pad > 0:
                f.read(pad)
            yield zipped, turn_byte

    def set(self, level: int, index: int, zipped: int, turn_byte: int):
        f = self._get_file(level)
        f.seek(index * RECORD_STRIDE, 0)
        f.write(zipped.to_bytes(ZIP_MODE, "little"))
        f.write(turn_byte.to_bytes(1, "little"))
        pad = RECORD_STRIDE - ZIP_MODE - 1
        if pad > 0:
            f.write(b"\x00" * pad)


@contextmanager
def open_storage(prefix: str = "fin_", mode: str = "rb"):
    store = LevelStorage(prefix=prefix, mode=mode)
    try:
        yield store
    finally:
        store.close_all()