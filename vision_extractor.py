#===vision_extractor.py===
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

TOP, LEFT, REAR, RIGHT, FRONT, BOTTOM = 0, 1, 2, 3, 4, 5
FACE_NAMES = ["TOP(U)", "LEFT(L)", "REAR(B)", "RIGHT(R)", "FRONT(F)", "BOTTOM(D)"]
SHORT_FACE = ["U", "L", "B", "R", "F", "D"]

CORNER_SLOT_NAMES = [
    "UBL(上后左)", "URB(上右后)", "UFR(上前右)", "ULF(上左前)",
    "DFL(下前左)", "DRF(下右前)", "DBR(下后右)", "DLB(下左后)",
]

EDGE_SLOT_NAMES = [
    "UB(上后)", "UR(上右)", "UF(上前)", "UL(上左)",
    "DF(下前)", "DR(下右)", "DB(下后)", "DL(下左)",
    "LB(左后)", "RB(右后)", "RF(右前)", "LF(左前)",
]

RENDER_CORNER_STICKER_IDX = [
    (0, 20, 9),   # 0: UBL = U1-B3-L1
    (2, 29, 18),  # 1: URB = U3-R3-B1
    (8, 38, 27),  # 2: UFR = U9-F3-R1
    (6, 11, 36),  # 3: ULF = U7-L3-F1
    (45, 42, 17), # 4: DFL = D1-F7-L9
    (47, 33, 44), # 5: DRF = D3-R7-F9
    (53, 26, 35), # 6: DBR = D9-B7-R9
    (51, 15, 24), # 7: DLB = D7-L7-B9
]

RENDER_CORNER_FACES = [
    (TOP, REAR, LEFT), (TOP, RIGHT, REAR), (TOP, FRONT, RIGHT), (TOP, LEFT, FRONT),
    (BOTTOM, FRONT, LEFT), (BOTTOM, RIGHT, FRONT), (BOTTOM, REAR, RIGHT), (BOTTOM, LEFT, REAR),
]

RENDER_EDGE_STICKER_IDX = [
    (1, 19), (5, 28), (7, 37), (3, 10),
    (46, 43), (50, 34), (52, 25), (48, 16),
    (12, 23), (32, 21), (30, 41), (14, 39),
]

RENDER_EDGE_FACES = [
    (TOP, REAR), (TOP, RIGHT), (TOP, FRONT), (TOP, LEFT),
    (BOTTOM, FRONT), (BOTTOM, RIGHT), (BOTTOM, REAR), (BOTTOM, LEFT),
    (LEFT, REAR), (RIGHT, REAR), (RIGHT, FRONT), (LEFT, FRONT),
]

def sticker_code(s_idx: int) -> str:
    f, pos = divmod(s_idx, 9)
    return f"{SHORT_FACE[f]}{pos + 1}"

def lab_to_bgr(lab_color: np.ndarray) -> tuple[int, int, int]:
    lab_pixel = np.uint8([[np.clip(lab_color, 0, 255)]])
    bgr = cv2.cvtColor(lab_pixel, cv2.COLOR_LAB2BGR)[0, 0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])

def lab_to_hex(lab_color: np.ndarray) -> str:
    b, g, r = lab_to_bgr(lab_color)
    return f"#{r:02X}{g:02X}{b:02X}"

def rot_grid(grid: np.ndarray, k: int) -> np.ndarray:
    c = grid.shape[-1]
    return np.rot90(grid.reshape(3, 3, c), k=k).reshape(9, c)

def order_hexagon_vertices(pts: np.ndarray) -> np.ndarray:
    center = np.mean(pts, axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    order = np.argsort(angles)
    ordered = pts[order]
    sorted_angles = angles[order]
    angle_diff = np.abs(np.arctan2(np.sin(sorted_angles - (-np.pi / 2)), np.cos(sorted_angles - (-np.pi / 2))))
    top_idx = int(np.argmin(angle_diff))
    return np.roll(ordered, -top_idx, axis=0)

def simplify_to_6_vertices(hull: np.ndarray) -> np.ndarray:
    peri = cv2.arcLength(hull, True)
    best_poly = None
    for eps in np.linspace(0.005, 0.12, 60):
        approx = cv2.approxPolyDP(hull, eps * peri, True).reshape(-1, 2).astype(np.float32)
        if len(approx) == 6:
            return approx
        if len(approx) > 6:
            best_poly = approx

    pts = best_poly if best_poly is not None else hull.reshape(-1, 2).astype(np.float32)
    while len(pts) > 6:
        n = len(pts)
        min_turn = float("inf")
        drop_idx = 0
        for i in range(n):
            v1 = pts[i] - pts[(i - 1) % n]
            v2 = pts[(i + 1) % n] - pts[i]
            norm = (np.linalg.norm(v1) * np.linalg.norm(v2)) + 1e-6
            turn_cost = abs(float(v1[0] * v2[1] - v1[1] * v2[0])) / norm
            if turn_cost < min_turn:
                min_turn = turn_cost
                drop_idx = i
        pts = np.delete(pts, drop_idx, axis=0)
    return pts

def detect_initial_control_points(img: np.ndarray) -> np.ndarray:
    """
    自动初始化 7 个控制点 (shape (7, 2))：
    pts[0..5] 为外六边形 6 个角点（12点钟顺时针），pts[6] 为内部 Y 型交点。
    支持后续在界面上用鼠标直接拖拽任意控制点精修边框。
    """
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 35, 110)
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        hull = cv2.convexHull(max(contours, key=cv2.contourArea))
        hex_pts = simplify_to_6_vertices(hull)
        if len(hex_pts) == 6:
            v = order_hexagon_vertices(hex_pts)
            center_v = ((v[5] + v[1] - v[0]) + (v[5] + v[3] - v[4]) + (v[1] + v[3] - v[2])) / 3.0
            return np.vstack([v, center_v[None, :]]).astype(np.float32)

    # 兜底默认正六边形框，方便用户直接拖拽
    cx, cy = w * 0.5, h * 0.5
    r = min(w, h) * 0.35
    angles = np.deg2rad([-90, -30, 30, 90, 150, 210])
    v = np.stack([cx + r * np.cos(angles), cy + r * np.sin(angles)], axis=1)
    return np.vstack([v, [[cx, cy]]]).astype(np.float32)
def sample_faces_from_control_points(
    img: np.ndarray,
    ctrl_pts: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, list[tuple[int, int]]], dict[str, np.ndarray]]:
    """
    根据用户当前拖拽调整后的 7 个控制点 (6外角 + 1中心)，实时透视展平并提取
    TOP / LEFT / RIGHT 三个面的 (9, 3) LAB 样本、中心像素坐标及九宫格网格线。
    """
    v = ctrl_pts[:6]
    center_v = ctrl_pts[6]
    quads = {
        "TOP":   np.array([v[0], v[1], center_v, v[5]], dtype=np.float32),
        "LEFT":  np.array([v[5], center_v, v[3], v[4]], dtype=np.float32),
        "RIGHT": np.array([center_v, v[1], v[2], v[3]], dtype=np.float32),
    }

    size = 300
    dst = np.array([[0, 0], [size, 0], [size, size], [0, size]], dtype=np.float32)
    face_samples: dict[str, np.ndarray] = {}
    face_centers_px: dict[str, list[tuple[int, int]]] = {}
    grid_lines_orig: dict[str, np.ndarray] = {}

    for name, src_quad in quads.items():
        M = cv2.getPerspectiveTransform(src_quad, dst)
        M_inv = cv2.getPerspectiveTransform(dst, src_quad)
        warped = cv2.warpPerspective(img, M, (size, size))
        lab = cv2.cvtColor(warped, cv2.COLOR_BGR2LAB).astype(np.float32)

        samples = []
        centers_px = []
        cell = size // 3
        for r in range(3):
            for c in range(3):
                # 回归最稳健的中心 40% 纯净区域中位数采样
                x0, x1 = int((c + 0.30) * cell), int((c + 0.70) * cell)
                y0, y1 = int((r + 0.30) * cell), int((r + 0.70) * cell)
                patch = lab[y0:y1, x0:x1]
                med_lab = np.median(patch.reshape(-1, 3), axis=0)
                samples.append(med_lab)

                box_warped = np.array([[[(c + 0.5) * cell, (r + 0.5) * cell]]], dtype=np.float32)
                pt_orig = cv2.perspectiveTransform(box_warped, M_inv)[0, 0]
                centers_px.append((int(pt_orig[0]), int(pt_orig[1])))

        # 计算该面内部 4 条九宫格分割线的原图端点，方便在图上直观画出网格
        lines_w = np.array([
            [[cell, 0], [cell, size]],
            [[2 * cell, 0], [2 * cell, size]],
            [[0, cell], [size, cell]],
            [[0, 2 * cell], [size, 2 * cell]],
        ], dtype=np.float32)
        grid_lines_orig[name] = cv2.perspectiveTransform(lines_w, M_inv)

        face_samples[name] = np.array(samples, dtype=np.float32)
        face_centers_px[name] = centers_px

    return face_samples, face_centers_px, grid_lines_orig

def adaptive_capacity_clustering(stk: np.ndarray):
    center_idxs = [4, 13, 22, 31, 40, 49]
    centroids = np.array([stk[i] for i in center_idxs], dtype=np.float32)

    ab_span = np.mean(np.ptp(centroids[:, 1:], axis=0)) + 1e-5
    l_span = float(np.ptp(centroids[:, 0])) + 1e-5
    l_scale = float(np.clip(ab_span / (l_span * 1.8), 0.25, 0.75))
    weights = np.array([l_scale, 1.0, 1.0], dtype=np.float32)

    assigned_labels = np.zeros(54, dtype=int)
    non_center_idxs = [i for i in range(54) if i not in center_idxs]

    for _ in range(12):
        diff = (stk[:, None, :] - centroids[None, :, :]) * weights[None, None, :]
        dist_mat = np.linalg.norm(diff, axis=-1)

        sub_dist = dist_mat[non_center_idxs, :]
        expanded_cost = np.repeat(sub_dist, 8, axis=1)
        row_ind, col_ind = linear_sum_assignment(expanded_cost)

        for idx_in_sub, expanded_c in zip(row_ind, col_ind):
            assigned_labels[non_center_idxs[idx_in_sub]] = expanded_c // 8
        for face_id, c_idx in enumerate(center_idxs):
            assigned_labels[c_idx] = face_id

        new_centroids = np.zeros_like(centroids)
        for f in range(6):
            members = stk[assigned_labels == f]
            new_centroids[f] = np.median(members, axis=0)

        if np.allclose(centroids, new_centroids, atol=0.3):
            centroids = new_centroids
            break
        centroids = new_centroids

    final_diff = (stk[:, None, :] - centroids[None, :, :]) * weights[None, None, :]
    final_dist_mat = np.linalg.norm(final_diff, axis=-1)

    suspects = []
    for i in non_center_idxs:
        sorted_d = np.sort(final_dist_mat[i])
        margin = float(sorted_d[1] - sorted_d[0])
        best_f = int(np.argmin(final_dist_mat[i]))
        second_f = int(np.argsort(final_dist_mat[i])[1])
        suspects.append({
            "sticker_idx": i,
            "face": FACE_NAMES[i // 9],
            "grid_rc": divmod(i % 9, 3),
            "assigned": FACE_NAMES[best_f],
            "runner_up": FACE_NAMES[second_f],
            "margin": margin,
        })
    suspects.sort(key=lambda x: x["margin"])
    return centroids, final_dist_mat, assigned_labels, suspects

def stickers_54_to_vec(labels_54: np.ndarray) -> tuple[tuple[int, ...] | None, str]:
    counts = [int(np.sum(labels_54 == f)) for f in range(6)]
    if any(c != 9 for c in counts):
        detail = ", ".join(f"{SHORT_FACE[f]}:{counts[f]}" for f in range(6))
        return None, f"颜色数量需各9块 (当前 -> {detail})"

    corner_vec = [0] * 8
    seen_corners: dict[int, int] = {}
    co_sum = 0
    for slot_idx, idxs in enumerate(RENDER_CORNER_STICKER_IDX):
        obs_faces = tuple(int(labels_54[i]) for i in idxs)
        matched = False
        for piece_idx, base_faces in enumerate(RENDER_CORNER_FACES):
            for o in range(3):
                if obs_faces == (base_faces[o:] + base_faces[:o]):
                    if piece_idx in seen_corners:
                        prev_s = seen_corners[piece_idx]
                        return None, f"角块重复: {CORNER_SLOT_NAMES[slot_idx]} 与 {CORNER_SLOT_NAMES[prev_s]} 同色"
                    seen_corners[piece_idx] = slot_idx
                    corner_vec[slot_idx] = o * 8 + piece_idx
                    co_sum += o
                    matched = True
                    break
            if matched:
                break
        if not matched:
            codes = "-".join(sticker_code(i) for i in idxs)
            cols = "-".join(SHORT_FACE[f] for f in obs_faces)
            return None, f"非法角块 {CORNER_SLOT_NAMES[slot_idx]}: 贴纸({codes}) 判为 ({cols})"

    if co_sum % 3 != 0:
        return None, f"角块色向不守恒 (扭转和 mod 3 = {co_sum % 3} != 0)"

    edge_vec = [0] * 12
    seen_edges: dict[int, int] = {}
    eo_sum = 0
    for slot_idx, idxs in enumerate(RENDER_EDGE_STICKER_IDX):
        obs_faces = tuple(int(labels_54[i]) for i in idxs)
        matched = False
        for piece_idx, base_faces in enumerate(RENDER_EDGE_FACES):
            for o in range(2):
                if obs_faces == (base_faces[::-1] if o else base_faces):
                    if piece_idx in seen_edges:
                        prev_s = seen_edges[piece_idx]
                        return None, f"棱块重复: {EDGE_SLOT_NAMES[slot_idx]} 与 {EDGE_SLOT_NAMES[prev_s]} 同色"
                    seen_edges[piece_idx] = slot_idx
                    edge_vec[slot_idx] = piece_idx * 2 + o
                    eo_sum += o
                    matched = True
                    break
            if matched:
                break
        if not matched:
            codes = "-".join(sticker_code(i) for i in idxs)
            cols = "-".join(SHORT_FACE[f] for f in obs_faces)
            return None, f"非法棱块 {EDGE_SLOT_NAMES[slot_idx]}: 贴纸({codes}) 判为 ({cols})"

    if eo_sum % 2 != 0:
        return None, f"棱块色向不守恒 (翻转和 mod 2 = {eo_sum % 2} != 0)"

    return tuple(corner_vec + edge_vec), "合法状态 (可直接求解)"
