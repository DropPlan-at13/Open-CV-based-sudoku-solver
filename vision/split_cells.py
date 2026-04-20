import cv2
import numpy as np


def split_cells(binary_grid: np.ndarray):
    """Split binary 450x450 grid into 81 cells."""
    h, w = binary_grid.shape
    cell_h = h // 9
    cell_w = w // 9

    cells = []
    boxes = []
    for r in range(9):
        row = []
        row_boxes = []
        for c in range(9):
            y1 = r * cell_h
            y2 = (r + 1) * cell_h
            x1 = c * cell_w
            x2 = (c + 1) * cell_w
            row.append(binary_grid[y1:y2, x1:x2])
            row_boxes.append((x1, y1, x2, y2))
        cells.append(row)
        boxes.append(row_boxes)
    return cells, boxes


def extract_digit(cell_bin: np.ndarray):
    """Extract, center, and normalize the largest connected digit component from a Sudoku cell."""
    if cell_bin is None or cell_bin.size == 0:
        return None

    h, w = cell_bin.shape
    margin = int(min(h, w) * 0.08)
    if h <= 2 * margin or w <= 2 * margin:
        return None

    cell = cell_bin[margin : h - margin, margin : w - margin]
    cell = cv2.medianBlur(cell, 3)

    # Ensure binary 0/255 image.
    cell = (cell > 0).astype(np.uint8) * 255

    # Build multiple morphological variants to recover broken strokes and closed loops.
    kernel2 = np.ones((2, 2), np.uint8)
    kernel3 = np.ones((3, 3), np.uint8)
    base = cv2.morphologyEx(cell, cv2.MORPH_CLOSE, kernel2, iterations=1)
    base_thick = cv2.morphologyEx(base, cv2.MORPH_CLOSE, kernel3, iterations=1)

    def _remove_tiny_components(img: np.ndarray, min_area: int = 8) -> np.ndarray:
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(img, connectivity=8)
        out = np.zeros_like(img)
        for label in range(1, num_labels):
            area = int(stats[label, cv2.CC_STAT_AREA])
            if area < min_area:
                continue
            out[labels == label] = 255
        return out

    def _clear_border_components(img: np.ndarray) -> np.ndarray:
        num_labels, labels, _stats, _centroids = cv2.connectedComponentsWithStats(img, connectivity=8)
        out = np.zeros_like(img)
        ih, iw = img.shape
        for label in range(1, num_labels):
            ys, xs = np.where(labels == label)
            if ys.size == 0:
                continue
            if np.any(ys <= 1) or np.any(ys >= ih - 2) or np.any(xs <= 1) or np.any(xs >= iw - 2):
                continue
            out[labels == label] = 255
        return out

    base_clean = _remove_tiny_components(base, min_area=8)
    thick_clean = _remove_tiny_components(base_thick, min_area=10)

    candidates = [base, base_clean, base_thick, thick_clean]
    candidates.append(_clear_border_components(base_clean))
    candidates.append(_clear_border_components(thick_clean))

    # Early blank check from base occupancy.
    foreground = int(np.count_nonzero(base))
    if foreground < 24:
        return None

    ch, cw = base.shape
    cx, cy = (cw - 1) * 0.5, (ch - 1) * 0.5

    best = None
    best_score = -1.0
    for cand in candidates:
        contours, _ = cv2.findContours(cand, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if len(contours) == 0:
            continue

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 14:
                continue

            x, y, bw, bh = cv2.boundingRect(cnt)
            if bw < 2 or bh < 2:
                continue
            if bw > cand.shape[1] * 0.98 or bh > cand.shape[0] * 0.98:
                continue

            percent_filled = area / float(cand.shape[0] * cand.shape[1])
            if percent_filled < 0.010:
                continue

            # Reject obvious grid-line fragments (very thin and long components).
            aspect = float(max(bw, bh) / max(1.0, min(bw, bh)))
            if aspect > 8.0 and (bw <= 3 or bh <= 3):
                continue

            # Penalize components hugging borders to avoid residual cell lines.
            touch_border = int(x <= 0 or y <= 0 or (x + bw) >= (cand.shape[1] - 1) or (y + bh) >= (cand.shape[0] - 1))

            # Prefer components closer to cell center.
            ccx = x + 0.5 * bw
            ccy = y + 0.5 * bh
            dist = float(np.hypot(ccx - cx, ccy - cy) / max(ch, cw))

            # Encourage moderately tall digit-like regions, but avoid over-biasing.
            tallness = float(bh / max(1.0, bw))

            # Reward compact support in bounding box.
            roi = cand[y : y + bh, x : x + bw]
            bbox_fill = float(np.count_nonzero(roi)) / float(max(1, roi.size))

            score = float(area) + (170.0 * percent_filled) + (22.0 * bbox_fill)
            score += (0.35 * bh) + (12.0 * min(tallness, 2.3))
            score -= (35.0 * dist)
            score -= (24.0 * touch_border)

            if score > best_score:
                best_score = score
                best = (cand, x, y, bw, bh)

    if best is None:
        return None

    cand, x, y, bw, bh = best
    digit = cand[y : y + bh, x : x + bw]
    if digit.size == 0:
        return None

    size = 28
    canvas = np.zeros((size, size), dtype=np.uint8)

    # Preserve aspect ratio while fitting into a 20x20 box (MNIST-style normalization).
    box_target = 20
    dh, dw = digit.shape
    scale = float(box_target / max(dh, dw))
    new_w = max(1, int(round(dw * scale)))
    new_h = max(1, int(round(dh * scale)))
    digit = cv2.resize(digit, (new_w, new_h), interpolation=cv2.INTER_AREA)

    x_offset = (size - new_w) // 2
    y_offset = (size - new_h) // 2
    canvas[y_offset : y_offset + new_h, x_offset : x_offset + new_w] = digit

    normalized = canvas.astype(np.float32) / 255.0
    normalized = normalized.reshape(1, -1)
    return canvas, normalized
