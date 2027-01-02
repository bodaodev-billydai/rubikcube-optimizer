#===test_htm_g1_11_power.py===
import time
import numpy as np
from cube_codec import unzip_vec
from cube_core import SOLVED_VEC, apply_turns_vec, format_turns, roll_vec
from cube_numpy_fast import batch_canonical_keys_np
from eval_standard_datasets import parse_standard_line
from kociemba_g1_solver import KociembaG1Solver

class HtmG1Lookup11:
    """178.67MB 0~11步完备 HTM-G1 代表元零展开批量二分检索引擎"""
    def __init__(self, npz_path: str = "subspace_db/htm_g1_0to11_canon.npz"):
        t0 = time.perf_counter()
        data = np.load(npz_path)
        self.low = data["low"]    # uint64, sorted by (high, low)
        self.high = data["high"]  # uint8
        self.dist = data["dist"]  # uint8
        self.n = len(self.low)
        self.init_ms = (time.perf_counter() - t0) * 1000

    def query_vecs_batch(self, vecs: list[tuple[int, ...]]) -> list[int | None]:
        """批量查询一批 20 维状态的全球 18-HTM 最短距离 (0~11)，未命中返回 None"""
        if not vecs:
            return []
        keys = batch_canonical_keys_np(vecs)
        q_hi = np.array([(k >> 64) & 0xFF for k in keys], dtype=np.uint8)
        q_lo = np.array([k & 0xFFFFFFFFFFFFFFFF for k in keys], dtype=np.uint64)

        # 先按 high 定位区间，再按 low 精确定位
        left_idx = np.searchsorted(self.high, q_hi, side="left")
        right_idx = np.searchsorted(self.high, q_hi, side="right")

        res: list[int | None] = []
        for i in range(len(keys)):
            l, r = int(left_idx[i]), int(right_idx[i])
            if l >= r:
                res.append(None)
                continue
            pos = l + int(np.searchsorted(self.low[l:r], q_lo[i], side="left"))
            if pos < r and self.low[pos] == q_lo[i]:
                res.append(int(self.dist[pos]))
            else:
                res.append(None)
        return res

def analyze_cross_coset_shortcuts(lookup: HtmG1Lookup11, sample_size: int = 100):
    """实证分析 Level 10 (完备) 与 Level 11 (纯真子集) 中的跨界测地线红利"""
    g1_solver = KociembaG1Solver()
    for target_d in (10, 11):
        idxs = np.nonzero(lookup.dist == target_d)[0]
        step = max(1, len(idxs) // sample_size)
        chosen = idxs[::step][:sample_size]

        saved_list = []
        for pos in chosen:
            k = (int(lookup.high[pos]) << 64) | int(lookup.low[pos])
            raw_v = unzip_vec(k)
            g1_v = None
            for rid in (0, 4, 1):
                rv = raw_v if rid == 0 else roll_vec(raw_v, rid)
                if all((rv[i] >> 3) == 0 for i in range(8)) and all((rv[8 + i] & 1) == 0 for i in range(12)) and all((rv[16 + i] >> 1) >= 8 for i in range(4)):
                    g1_v = rv
                    break
            if g1_v is not None:
                p2 = g1_solver.solve_phase2(g1_v, max_p2=16)
                if p2 is not None and len(p2) > target_d:
                    saved_list.append(len(p2) - target_d)

        hit_cnt = len(saved_list)
        max_save = max(saved_list) if saved_list else 0
        avg_save = (sum(saved_list) / hit_cnt) if hit_cnt else 0.0
        print(
            f"  [HTM-G1 Level {target_d:2d} 跨界统计] 抽样 {len(chosen)} 态 -> "
            f"借道全群比纯G1更短占比: {hit_cnt}/{len(chosen)} ({hit_cnt*100/len(chosen):.1f}%) | "
            f"平均省 {avg_save:.2f} 步, 最多省 {max_save} 步",
            flush=True,
        )

if __name__ == "__main__":
    lk = HtmG1Lookup11()
    print(f"178.67MB 0~11步 HTM-G1 零展开检索引擎就绪 (加载耗时: {lk.init_ms:.1f} ms, 总代表元: {lk.n:,d})\n", flush=True)
    analyze_cross_coset_shortcuts(lk, sample_size=80)
