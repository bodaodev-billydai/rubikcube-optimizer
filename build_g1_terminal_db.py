#===build_g1_terminal_db.py===
import os
import time
import numpy as np
from kociemba_g1_solver import G1_MOVES, encode_p2_coords
from cube_core import format_turns

# G1 10个生成元的逆操作映射表: G1_MOVES = (0:U, 1:u, 10:D, 11:d, 12:U2, 13:L2, 14:B2, 15:R2, 16:F2, 17:D2)
INV_G1_IDX = (1, 0, 3, 2, 4, 5, 6, 7, 8, 9)

def build_g1_terminal_db(
    kociemba_npz: str = "subspace_db/kociemba_tables.npz",
    out_path: str = "subspace_db/g1_terminal_10.npz",
    max_depth: int = 10,
):
    t0 = time.perf_counter()
    print(f"=== 开始极速构建 G1 子群 0~{max_depth} 层纯内存终端库 ===", flush=True)
    kdata = np.load(kociemba_npz)
    cp_move = kdata["cp_move"]   # (40320, 10)
    ep8_move = kdata["ep8_move"] # (40320, 10)
    sp_move = kdata["sp_move"]   # (24, 10)

    # 紧凑 64-bit 键编码: key = (cp * 40320 + ep8) * 24 + sp (最大值 < 3.9e10 < 2^36)
    visited_keys = [np.array([0], dtype=np.uint64)]
    visited_last_m = [np.array([255], dtype=np.uint8)]
    seen = {0}

    curr_cp = np.array([0], dtype=np.int32)
    curr_ep = np.array([0], dtype=np.int32)
    curr_sp = np.array([0], dtype=np.int32)

    for lvl in range(1, max_depth + 1):
        t_lvl = time.perf_counter()
        n = len(curr_cp)
        # 向量化展开 10 个 G1 操作: shape (N, 10)
        ncp = cp_move[curr_cp]
        nep = ep8_move[curr_ep]
        nsp = sp_move[curr_sp]

        keys_mat = (ncp.astype(np.uint64) * np.uint64(40320) + nep.astype(np.uint64)) * np.uint64(24) + nsp.astype(np.uint64)
        moves_mat = np.broadcast_to(np.arange(10, dtype=np.uint8), (n, 10))

        flat_keys = keys_mat.ravel()
        flat_moves = moves_mat.ravel()

        # 批内去重
        u_keys, first_pos = np.unique(flat_keys, return_index=True)
        u_moves = flat_moves[first_pos]

        # 过滤历史已访问状态
        new_mask = np.fromiter((int(k) not in seen for k in u_keys.tolist()), dtype=bool, count=len(u_keys))
        f_keys = u_keys[new_mask]
        f_moves = u_moves[new_mask]

        seen.update(f_keys.tolist())
        visited_keys.append(f_keys)
        visited_last_m.append(f_moves)

        rem_sp = f_keys % np.uint64(24)
        q_ep_cp = f_keys // np.uint64(24)
        curr_sp = rem_sp.astype(np.int32)
        curr_ep = (q_ep_cp % np.uint64(40320)).astype(np.int32)
        curr_cp = (q_ep_cp // np.uint64(40320)).astype(np.int32)

        print(f"  G1 Level {lvl:2d}: 新增 {len(f_keys):9,d} 态 | 累计 {len(seen):9,d} 态 | 耗时 {time.perf_counter()-t_lvl:.2f}s", flush=True)

    # 合并排序以便 np.searchsorted 或直接加载为字典
    all_keys = np.concatenate(visited_keys)
    all_moves = np.concatenate(visited_last_m)
    all_dists = np.concatenate([np.full(len(k), d, dtype=np.uint8) for d, k in enumerate(visited_keys)])

    order = np.argsort(all_keys)
    np.savez(
        out_path,
        keys=all_keys[order],
        last_m=all_moves[order],
        dists=all_dists[order],
        max_depth=np.array([max_depth], dtype=np.uint8),
    )
    size_mb = os.path.getsize(out_path) / 1048576
    print(f"构建完成! 共 {len(all_keys):,d} 条 G1 测地线状态已保存至 {out_path} ({size_mb:.1f} MB, 总耗时: {time.perf_counter()-t0:.2f}s)", flush=True)

if __name__ == "__main__":
    build_g1_terminal_db(max_depth=10)
