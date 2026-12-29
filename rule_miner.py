#===rule_miner.py===
import json
import os
import time
from datetime import datetime
from cube_core import (
    MIRROR_X_TURNS,
    ROLL_TURNS,
    SOLVED_VEC,
    UNTURN_TURN_IDS,
    apply_turns_vec,
    format_turns,
    parse_path_str,
    turn_vec,
)
from cube_codec import unzip_vec, zip_vec
from cube_symmetry import KnownCubeDB, iter_next_vecs

RULES_FILE = "minimal_rules.json"

def canonicalize_rule_pair(bad_path: tuple[int, ...], good_path: tuple[int, ...]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    candidates = []
    rev_bad = tuple(UNTURN_TURN_IDS[t] for t in reversed(bad_path))
    rev_good = tuple(UNTURN_TURN_IDS[t] for t in reversed(good_path))
    for b_seq, g_seq in ((bad_path, good_path), (rev_bad, rev_good)):
        mir_b = tuple(MIRROR_X_TURNS[t] for t in b_seq)
        mir_g = tuple(MIRROR_X_TURNS[t] for t in g_seq)
        for mb, mg in ((b_seq, g_seq), (mir_b, mir_g)):
            for rid in range(24):
                rt = ROLL_TURNS[rid]
                rb = tuple(rt[t] for t in mb)
                rg = tuple(rt[t] for t in mg)
                candidates.append((rb, rg))
    return min(candidates)

def expand_all_symmetries_pair(bad_path: tuple[int, ...], good_path: tuple[int, ...]) -> dict[tuple[int, ...], tuple[int, ...]]:
    variants = {}
    rev_bad = tuple(UNTURN_TURN_IDS[t] for t in reversed(bad_path))
    rev_good = tuple(UNTURN_TURN_IDS[t] for t in reversed(good_path))
    for b_seq, g_seq in ((bad_path, good_path), (rev_bad, rev_good)):
        mir_b = tuple(MIRROR_X_TURNS[t] for t in b_seq)
        mir_g = tuple(MIRROR_X_TURNS[t] for t in g_seq)
        for mb, mg in ((b_seq, g_seq), (mir_b, mir_g)):
            for rid in range(24):
                rt = ROLL_TURNS[rid]
                rb = tuple(rt[t] for t in mb)
                rg = tuple(rt[t] for t in mg)
                if rb not in variants or len(rg) < len(variants[rb]):
                    variants[rb] = rg
    return variants

def contains_known_rule(path: tuple[int, ...], known_bad_set: set[tuple[int, ...]]) -> bool:
    n = len(path)
    for length in range(2, n):
        for start in range(n - length + 1):
            if path[start : start + length] in known_bad_set:
                return True
    return False

def save_rules_to_disk(minimal_by_len: dict[int, list[tuple[tuple[int, ...], tuple[int, ...]]]], filepath: str = RULES_FILE):
    canonical_dict = {}
    expanded_dict = {}
    for r_len in sorted(minimal_by_len.keys()):
        len_key = str(r_len)
        canonical_dict[len_key] = {}
        for bad_p, good_p in minimal_by_len[r_len]:
            b_str = format_turns(bad_p)
            g_str = format_turns(good_p)
            canonical_dict[len_key][b_str] = g_str
            for vb, vg in expand_all_symmetries_pair(bad_p, good_p).items():
                expanded_dict[format_turns(vb)] = format_turns(vg)
    payload = {
        "max_rule_length": max(minimal_by_len.keys()) if minimal_by_len else 0,
        "total_canonical_rules": sum(len(v) for v in canonical_dict.values()),
        "total_expanded_variants": len(expanded_dict),
        "canonical_rules_by_length": canonical_dict,
        "expanded_lookup_table": expanded_dict,
    }
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"  [已保存] 规则库写入 {filepath} (独立规则 {payload['total_canonical_rules']} 条 -> 对称展开变体 {payload['total_expanded_variants']} 条)")

def mine_minimal_rules(db: KnownCubeDB, max_rule_len: int = 6, filepath: str = RULES_FILE):
    print(f"开始挖掘长度 2 ~ {max_rule_len} 的极小重写规则 (自动保存至 {filepath})...\n")
    solved_b = bytes(SOLVED_VEC)
    prev_level_states: set[bytes] = set()
    curr_level_states: set[bytes] = {solved_b}
    all_bad_variants: set[tuple[int, ...]] = set()
    # 1. 启动时优先从磁盘加载已有的规则进度
    minimal_rules_by_len = load_existing_rules(filepath)
    if not minimal_rules_by_len:
        base_len2 = [((0, 1), ()), ((0, 0), (12,)), ((12, 0), (1,))]
        minimal_rules_by_len[2] = base_len2
    for r_len, r_list in minimal_rules_by_len.items():
        for b, g in r_list:
            all_bad_variants.update(expand_all_symmetries_pair(b, g).keys())
    if minimal_rules_by_len:
        print(f"  [断点恢复] 已加载长度 {sorted(minimal_rules_by_len.keys())} 的历史规则，屏蔽变体 {len(all_bad_variants)} 条")
    frontier: dict[bytes, tuple[tuple[int, ...], tuple[int, ...]]] = {solved_b: (SOLVED_VEC, ())}
    for step_len in range(1, max_rule_len + 1):
        t0 = time.perf_counter()
        total_f = len(frontier)
        already_mined = (step_len >= 2 and step_len in minimal_rules_by_len)
        next_frontier: dict[bytes, tuple[tuple[int, ...], tuple[int, ...]]] = {}
        found_rules: dict[tuple[int, ...], tuple[int, ...]] = {}
        for idx, (cur_vec, cur_path) in enumerate(frontier.values(), 1):
            last_t = cur_path[-1] if cur_path else -1
            for nxt_vec, tid in iter_next_vecs(cur_vec, last_t):
                cand_path = cur_path + (tid,)
                if step_len >= 3 and contains_known_rule(cand_path, all_bad_variants):
                    continue
                b_nxt = bytes(nxt_vec)
                # 只需比对上一层(L-1)和本层(L)，大幅节省内存
                if b_nxt in curr_level_states or b_nxt in prev_level_states:
                    if not already_mined and step_len >= 2:
                        good_path = db.solve_known_vec(nxt_vec)
                        if good_path is not None:
                            forward_good = tuple(UNTURN_TURN_IDS[t] for t in reversed(good_path))
                            if len(forward_good) < len(cand_path):
                                canon_bad, canon_good = canonicalize_rule_pair(cand_path, forward_good)
                                if canon_bad not in found_rules:
                                    found_rules[canon_bad] = canon_good
                elif b_nxt not in next_frontier:
                    next_frontier[b_nxt] = (nxt_vec, cand_path)
            if total_f >= 100000 and idx % 100000 == 0:
                now_s = datetime.now().strftime("%H:%M:%S")
                el = time.perf_counter() - t0
                print(f"  [{now_s}] 长度 {step_len} 进度: {idx}/{total_f} ({idx * 100 // total_f}%) | 已耗时 {el:.1f}s")
        if step_len >= 2 and not already_mined:
            rules_list = sorted(found_rules.items())
            minimal_rules_by_len[step_len] = rules_list
            for b, g in rules_list:
                all_bad_variants.update(expand_all_symmetries_pair(b, g).keys())
        prev_level_states = curr_level_states
        curr_level_states = set(next_frontier.keys())
        frontier = next_frontier
        dt = (time.perf_counter() - t0) * 1000
        cnt = len(minimal_rules_by_len.get(step_len, []))
        tag = "[跳过重挖]" if already_mined else "[新挖掘]"
        print(f"长度 {step_len} {tag} 完成: 测地线节点 {len(frontier):7d} 个 | 独立规则 {cnt:4d} 条 | 耗时 {dt:6.1f} ms")
        if step_len >= 3 and not already_mined:
            save_rules_to_disk(minimal_rules_by_len, filepath)

if __name__ == "__main__":
    db = KnownCubeDB(prefix="fin_")
    mine_minimal_rules(db, max_rule_len=6)
