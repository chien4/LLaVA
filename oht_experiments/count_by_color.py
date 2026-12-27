import os
import cv2
import numpy as np
from typing import Dict, Tuple, List, Any
import json

# =========================
# Config
# =========================
IMAGE_PATH = "oht_experiments/images/frame_0006.png"
DEBUG_DIR = "oht_experiments/debug_queue_0006"

# bay bounding boxes: (x1, y1, x2, y2)
BAYS: Dict[int, Tuple[int, int, int, int]] = {
    1: (60, 30, 260, 300),
    2: (330, 30, 530, 300),
    3: (600, 30, 800, 300),
    4: (60, 370, 260, 645),
    5: (330, 370, 530, 645),
    6: (600, 370, 800, 645),
}

# Track color mask in OpenCV HSV
TRACK_HSV_LOWER = np.array([10, 20, 60])
TRACK_HSV_UPPER = np.array([20, 255, 255])

# Track ROI expansion (keep modest; too wide will add noise)
ROI_DILATE_KERNEL = (7, 7)
ROI_DILATE_ITER = 2

# Queue extraction params (tune once; then keep fixed)
CENTER_BAND = 6         # distance-to-ROI constraint (px). Try 4~8
DIFF_TH = 11            # abs(gray - blur) threshold. Try 10~18
ROW_OCC_RATIO = 0.06    # occupied row threshold. Try 0.04~0.10
COL_OCC_RATIO = 0.06

# Congestion decision thresholds (start here; tune with your dataset)
QUEUE_RATIO_TH = 0.08   # longest-run / height
OCC_RATIO_TH = 0.14     # fraction of occupied rows

# =========================
# Helpers
# =========================
def ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)

def crop(img: np.ndarray, box: Tuple[int, int, int, int]) -> np.ndarray:
    x1, y1, x2, y2 = box
    return img[y1:y2, x1:x2].copy()

def longest_run(binary_array: np.ndarray) -> int:
    max_run = 0
    cur = 0
    for v in binary_array:
        if v:
            cur += 1
            max_run = max(max_run, cur)
        else:
            cur = 0
    return max_run

# =========================
# Track ROI
# =========================
def get_track_roi_mask(bgr_img: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns:
      track_mask: 0/255 mask for pixels matching track color
      track_roi:  dilated ROI mask around track
    """
    hsv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)
    track_mask = cv2.inRange(hsv, TRACK_HSV_LOWER, TRACK_HSV_UPPER)

    k = np.ones(ROI_DILATE_KERNEL, np.uint8)
    track_roi = cv2.dilate(track_mask, k, iterations=ROI_DILATE_ITER)
    return track_mask, track_roi

# =========================
# Queue score per bay
# =========================
def compute_queue_metrics_in_roi(
    bgr_crop: np.ndarray,
    roi_crop: np.ndarray,
    save_prefix: str | None = None
) -> Dict[str, Any]:
    """
    Build a 'vehicle-like occupancy' mask in a thin band around the track,
    project along vertical axis, and compute queue metrics.

    Returns dict:
      - queue_ratio (0..1): longest occupied run / height
      - occ_ratio (0..1): fraction of occupied rows
      - is_congested (bool)
    """
    roi_bool = roi_crop > 0
    if int(roi_bool.sum()) == 0:
        return {"queue_ratio": 0.0, "occ_ratio": 0.0, "is_congested": False}

    gray = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2GRAY)

    # local difference suppresses smooth track lines and keeps icons/vehicles
    blur = cv2.GaussianBlur(gray, (9, 9), 0)
    diff = cv2.absdiff(gray, blur)

    # centerline-near constraint to suppress track edges
    dist = cv2.distanceTransform(roi_bool.astype(np.uint8), cv2.DIST_L2, 3)
    center_mask = dist <= CENTER_BAND

    valid = roi_bool & center_mask

    # occupancy mask
    occ = np.zeros_like(diff, dtype=np.uint8)
    occ[valid] = (diff[valid] > DIFF_TH).astype(np.uint8) * 255

    # light cleanup
    k = np.ones((3, 3), np.uint8)
    occ = cv2.morphologyEx(occ, cv2.MORPH_OPEN, k, iterations=1)
    occ = cv2.morphologyEx(occ, cv2.MORPH_CLOSE, k, iterations=1)

    # 1D projection along vertical axis
    occ_bin = (occ > 0)

    # --- vertical (y) ---
    row_sum = occ_bin.sum(axis=1)
    proj_y = row_sum > (ROW_OCC_RATIO * occ.shape[1])
    run_y = longest_run(proj_y)
    queue_ratio_y = float(run_y) / float(occ.shape[0])
    occ_ratio_y = float(proj_y.mean())

    # --- horizontal (x) ---
    col_sum = occ_bin.sum(axis=0)
    proj_x = col_sum > (COL_OCC_RATIO * occ.shape[0])
    run_x = longest_run(proj_x)
    queue_ratio_x = float(run_x) / float(occ.shape[1])
    occ_ratio_x = float(proj_x.mean())

    # Combine (Bay2 has both vertical+horizontal queues)
    queue_ratio = max(queue_ratio_y, queue_ratio_x)
    occ_ratio = max(occ_ratio_y, occ_ratio_x)

    # Optional: count segments in both directions (captures "many short queues")
    def segment_count(proj_1d: np.ndarray) -> int:
        if proj_1d.size == 0:
            return 0
        return int(np.sum((proj_1d[1:] == True) & (proj_1d[:-1] == False)) + (1 if proj_1d[0] else 0))

    seg_y = segment_count(proj_y)
    seg_x = segment_count(proj_x)
    seg = max(seg_y, seg_x)

    is_congested = (queue_ratio > QUEUE_RATIO_TH) or (occ_ratio > OCC_RATIO_TH)

    severity = 0.80 * occ_ratio + 0.15 * queue_ratio + 0.05 * min(1.0, seg / 5.0)

    if save_prefix:
        cv2.imwrite(save_prefix + "_roi.png", roi_crop)
        cv2.imwrite(save_prefix + "_diff.png", diff)
        cv2.imwrite(save_prefix + "_occ.png", occ)

        # save projection visualizations
        proj_y_img = np.zeros((occ.shape[0], 40), dtype=np.uint8)
        proj_y_img[proj_y, :] = 255
        cv2.imwrite(save_prefix + "_proj_y.png", proj_y_img)

        proj_x_img = np.zeros((40, occ.shape[1]), dtype=np.uint8)
        proj_x_img[:, proj_x] = 255
        cv2.imwrite(save_prefix + "_proj_x.png", proj_x_img)


    return {
        "queue_ratio": queue_ratio,
        "occ_ratio": occ_ratio,
        "severity": float(severity),
        "is_congested": bool(is_congested),
    }

# =========================
# Main
# =========================
def main():
    ensure_dir(DEBUG_DIR)
    img = cv2.imread(IMAGE_PATH)
    if img is None:
        raise FileNotFoundError(IMAGE_PATH)

    h, w = img.shape[:2]
    print(f"Loaded image: {IMAGE_PATH} size={w}x{h}")

    track_mask, track_roi = get_track_roi_mask(img)
    cv2.imwrite(os.path.join(DEBUG_DIR, "track_mask_raw.png"), track_mask)
    cv2.imwrite(os.path.join(DEBUG_DIR, "track_roi_dilated.png"), track_roi)

    bay_metrics: Dict[int, Dict[str, Any]] = {}
    for bay_id, box in BAYS.items():
        bay_crop = crop(img, box)
        roi_crop = crop(track_roi, box)

        cv2.imwrite(os.path.join(DEBUG_DIR, f"bay{bay_id}_crop.png"), bay_crop)
        cv2.imwrite(os.path.join(DEBUG_DIR, f"bay{bay_id}_roi.png"), roi_crop)

        m = compute_queue_metrics_in_roi(
            bay_crop,
            roi_crop,
            save_prefix=os.path.join(DEBUG_DIR, f"bay{bay_id}"),
        )
        bay_metrics[bay_id] = m

        print(f"Bay {bay_id} roi_pixels={int(np.count_nonzero(roi_crop))} "
              f"queue_ratio={m['queue_ratio']:.3f} occ_ratio={m['occ_ratio']:.3f} "
              f"congested={m['is_congested']}")

    # Decide overall congestion
    congested_bays = [b for b, m in bay_metrics.items() if m["is_congested"]]
    congestion = len(congested_bays) > 0

    # Rank bays by queue_ratio (strongest first)
    ranked = sorted(bay_metrics.items(), key=lambda kv: kv[1]["severity"], reverse=True)

    print("\n===== Summary =====")
    print("Congestion:", "Yes" if congestion else "No")
    print("Congested bays:", congested_bays)
    print("Ranked bays (by severity):",
      [(b, round(m["severity"], 3), round(m["queue_ratio"], 3), round(m["occ_ratio"], 3)) for b, m in ranked])


    # ranked currently is list of tuples: [(bay_id, metrics_dict), ...]
    ranked_bay_ids = [b for b, _ in ranked]
    congested_bays = [b for b, m in bay_metrics.items() if m["is_congested"]]
    congestion = "Yes" if len(congested_bays) > 0 else "No"
    most_severe_bay = ranked_bay_ids[0] if congestion == "Yes" else None

    output = {
        "congestion": congestion,
        "congested_bays": congested_bays,
        "ranked_bays": ranked_bay_ids,
        "most_severe_bay": most_severe_bay,
        "metrics": {
            str(b): {
                "queue_ratio": float(m["queue_ratio"]),
                "occ_ratio": float(m["occ_ratio"]),
                "severity": float(m["severity"]),
            }
            for b, m in bay_metrics.items()
        },
        "thresholds": {
            "QUEUE_RATIO_TH": float(QUEUE_RATIO_TH),
            "OCC_RATIO_TH": float(OCC_RATIO_TH),
        },
        "params": {
            "CENTER_BAND": int(CENTER_BAND),
            "DIFF_TH": int(DIFF_TH),
            "ROW_OCC_RATIO": float(ROW_OCC_RATIO),
            "COL_OCC_RATIO": float(COL_OCC_RATIO),
            "TRACK_HSV_LOWER": [int(x) for x in TRACK_HSV_LOWER.tolist()],
            "TRACK_HSV_UPPER": [int(x) for x in TRACK_HSV_UPPER.tolist()],
            "ROI_DILATE_KERNEL": [int(ROI_DILATE_KERNEL[0]), int(ROI_DILATE_KERNEL[1])],
            "ROI_DILATE_ITER": int(ROI_DILATE_ITER),
        },
    }

    print("\n===== Detector Output (JSON) =====")
    print(json.dumps(output, ensure_ascii=False, indent=2))

    # Optional: write to file for LLaVA to read
    out_path = os.path.join("oht_experiments", "detector_output_0006.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print("Saved:", out_path)

if __name__ == "__main__":
    main()
