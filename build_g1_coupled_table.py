#===build_g1_coupled_table===
import os
import time
import numpy as np
from cube_core import MIRROR_X_LUT, ROLL_LUT, SOLVED_VEC, mirror_x_vec, roll_vec
from kociemba_g1_solver import decode_perm8, encode_perm8

def _get_16_g1_symmetries():
    """提取所有 16 个保持 U/D 轴封闭的群同构共轭对称变换 (8旋转 × 2水平镜像)"""
    syms = []
    # 测试哪些 roll_vec(rid) 保持 U/D 面集合不变 (即顶面0的像为0或5)
    valid_rids = []
    for rid in range(24):
        src_idx, _ = ROLL_LUT[rid]
        # 检查中层4棱(16..19)在旋转后是否仍留在16..19
        if set(src_idx[16:20]) == {16, 17, 18, 19}:
            valid_rids.append(rid)
    assert len(valid_rids) == 8, f"预期8个保G1旋转，实际找到 {len(valid_rids)}"

    for rid in valid_rids:
        syms.append((rid, False))
        syms.append((rid, True))
    return syms

def build_g1_coupled_table(
    kociemba_npz: str = "subspace_db/kociemba_tables.npz",
    out_path: str = "subspace_db/g1_cp_ep_table.npz",
):
    t0 = time.perf_counter()
    print("=== 开始构建 G1 全耦合位置剪枝表 (16x对称角代表元 × 40320上下棱, 约 106MB) ===", flush=True)
    kdata = np.load(kociemba_npz)
    cp_move = kdata["cp_move"]   # (40320, 10)
    ep8_move = kdata["ep8_move"] # (40320, 10)

    syms = _get_16_g1_symmetries()

    # 1. 预计算 16 种对称对 40320 个 cp 和 40320 个 ep8 的映射表
    cp_sym_map = np.zeros((16, 40320), dtype=np.int32)
    ep_sym_map = np.zeros((16, 40320), dtype=np.int32)

    for s_idx, (rid, do_mir) in enumerate(syms):
        for i in range(40320):
            p = decode_perm8(i)
            v = tuple(p + [x * 2 for x in p] + list(SOLVED_VEC[16:]))
            sv = roll_vec(v, rid)
            if do_mir:
                sv = mirror_x_vec(sv)
            cp_sym_map[s_idx, i] = encode_perm8([sv[k] & 7 for k in range(8)])
            ep_sym_map[s_idx, i] = encode_perm8([sv[8 + k] >> 1 for k in range(8)])

    # 2. 将 40320 个角块位置归约为 2768 个代表元
    cp_to_rep = np.full(40320, -1, dtype=np.int32)
    cp_to_sym = np.zeros(40320, dtype=np.int8)
    rep_to_cp = []

    for cp in range(40320):
        if cp_to_rep[cp] != -1:
            continue
        rep_id = len(rep_to_cp)
        rep_to_cp.append(cp)
        for s_idx in range(16):
            mapped_cp = int(cp_sym_map[s_idx, cp])
            if cp_to_rep[mapped_cp] == -1:
                cp_to_rep[mapped_cp] = rep_id
                # 逆对称索引: 找到哪个 sym 能把 mapped_cp 映射回 cp
                for inv_s in range(16):
                    if int(cp_sym_map[inv_s, mapped_cp]) == cp:
                        cp_to_sym[mapped_cp] = inv_s
                        break

    num_reps = len(rep_to_cp)
    rep_to_cp_arr = np.array(rep_to_cp, dtype=np.int32)
    print(f"角位置 16 倍对称归约完成: 40,320 -> {num_reps} 个代表元 (表规模: {num_reps * 40320 / 1048576:.1f} MB)", flush=True)

    # 3. 向量化分层 BFS 构建 (num_reps, 40320) 精确距离表
    dist_tbl = np.full((num_reps, 40320), 255, dtype=np.uint8)
    dist_tbl[0, 0] = 0
    curr_reps = np.array([0], dtype=np.int32)
    curr_eps = np.array([0], dtype=np.int32)

    for lvl in range(1, 20):
        t_lvl = time.perf_counter()
        if len(curr_reps) == 0:
            break
        curr_cps = rep_to_cp_arr[curr_reps]
        next_reps_list, next_eps_list = [], []

        for m in range(10):
            nxt_cp = cp_move[curr_cps, m]   # (N,)
            nxt_ep = ep8_move[curr_eps, m]  # (N,)

            n_rep = cp_to_rep[nxt_cp]
            n_sym = cp_to_sym[nxt_cp]
            n_ep_canon = ep_sym_map[n_sym, nxt_ep]

            unvisited = (dist_tbl[n_rep, n_ep_canon] == 255)
            if np.any(unvisited):
                u_r = n_rep[unvisited]
                u_e = n_ep_canon[unvisited]
                # 线性下标批内去重
                lin = u_r.astype(np.int64) * 40320 + u_e.astype(np.int64)
                u_lin = np.unique(lin)
                f_r = (u_lin // 40320).astype(np.int32)
                f_e = (u_lin % 40320).astype(np.int32)
                dist_tbl[f_r, f_e] = lvl
                next_reps_list.append(f_r)
                next_eps_list.append(f_e)

        if not next_reps_list:
            break
        curr_reps = np.concatenate(next_reps_list)
        curr_eps = np.concatenate(next_eps_list)
        print(f"  Level {lvl:2d}: 新增 {len(curr_reps):9,d} 态 | 耗时 {time.perf_counter() - t_lvl:.2f}s", flush=True)

    np.savez(
        out_path,
        cp_to_rep=cp_to_rep,
        cp_to_sym=cp_to_sym,
        ep_sym_map=ep_sym_map,
        cp_ep_dist=dist_tbl,
    )
    print(f"构建完成! 已持久化至 {out_path} (总耗时: {time.perf_counter() - t0:.2f}s)", flush=True)

if __name__ == "__main__":
    build_g1_coupled_table()
