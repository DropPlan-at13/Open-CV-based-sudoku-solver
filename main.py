import copy
import time
from collections import Counter, deque

import cv2
import numpy as np

from ml.predict import DigitClassifier
from solver.sudoku_solver import is_consistent_grid, solve_sudoku
from utils.image_utils import four_point_transform
from vision.capture import WebcamCapture
from vision.detect_screen import find_largest_quadrilateral
from vision.grid_extract import find_sudoku_grid
from vision.preprocess import preprocess_warped_grid
from vision.split_cells import extract_digit, split_cells


CONF_THRESHOLD = 0.54
TOP2_MARGIN_THRESHOLD = 0.10
THRESH_OCCUPANCY_EMPTY = 0.007
THRESH_OCCUPANCY_STRONG = 0.022


def classify_grid(binary_grid: np.ndarray, classifier: DigitClassifier, threshold_grid: np.ndarray | None = None):
    cells, boxes = split_cells(binary_grid)
    threshold_cells = None
    if threshold_grid is not None:
        threshold_cells, _ = split_cells(threshold_grid)

    grid = [[0 for _ in range(9)] for _ in range(9)]
    given_mask = [[False for _ in range(9)] for _ in range(9)]
    debug_digits = []
    debug_labels = []
    debug_confidences = []
    confidence_grid = [[0.0 for _ in range(9)] for _ in range(9)]
    for r in range(9):
        for c in range(9):
            cell = cells[r][c]
            thresh_cell = threshold_cells[r][c] if threshold_cells is not None else None

            occupancy = 0.0
            if thresh_cell is not None:
                h, w = thresh_cell.shape
                pad = max(2, int(min(h, w) * 0.1))
                inner = thresh_cell[pad : h - pad, pad : w - pad]
                if inner.size > 0:
                    occupancy = float(np.count_nonzero(inner)) / float(inner.size)

            source_cell = cell
            if thresh_cell is not None and occupancy >= THRESH_OCCUPANCY_EMPTY:
                source_cell = thresh_cell
            elif np.sum(source_cell) < 500 and thresh_cell is not None:
                source_cell = thresh_cell

            # Hard blank gate from threshold occupancy when threshold cell exists.
            if thresh_cell is not None and occupancy < 0.004:
                debug_digits.append(np.zeros((28, 28), dtype=np.uint8))
                debug_labels.append(0)
                debug_confidences.append(0.0)
                continue

            if np.sum(source_cell) < 500:
                debug_digits.append(np.zeros((28, 28), dtype=np.uint8))
                debug_labels.append(0)
                debug_confidences.append(0.0)
                continue

            # Build multiple extraction candidates from both processed and threshold cells.
            cell_variants = [source_cell]
            if thresh_cell is not None:
                cell_variants.append(thresh_cell)

            kernel = np.ones((2, 2), np.uint8)
            if np.sum(source_cell) >= 500:
                cell_variants.append(cv2.morphologyEx(source_cell, cv2.MORPH_CLOSE, kernel))
            if thresh_cell is not None and np.sum(thresh_cell) >= 500:
                cell_variants.append(cv2.morphologyEx(thresh_cell, cv2.MORPH_CLOSE, kernel))

            candidate_imgs = []
            seen = set()
            for variant in cell_variants:
                digit_result = extract_digit(variant)
                if digit_result is None:
                    continue
                img28, _normalized = digit_result
                key = img28.tobytes()
                if key in seen:
                    continue
                seen.add(key)
                candidate_imgs.append(img28)

            if not candidate_imgs:
                debug_digits.append(np.zeros((28, 28), dtype=np.uint8))
                debug_labels.append(0)
                debug_confidences.append(0.0)
                continue

            best_any = None
            best_any_score = -1.0
            best_ok = None
            best_ok_score = -1.0
            pred_support = Counter()

            for img28 in candidate_imgs:
                pred, confidence, probs, top2_margin = classifier.predict_digit_with_confidence(img28)
                score = float(confidence + 0.35 * top2_margin)
                if 1 <= pred <= 9:
                    pred_support[int(pred)] += 1

                one_seven_gap = 1.0
                if probs is not None and hasattr(classifier.model, "classes_"):
                    classes = getattr(classifier.model, "classes_")
                    p1 = 0.0
                    p7 = 0.0
                    for idx, cls in enumerate(classes):
                        d = int(cls)
                        if d == 1:
                            p1 = float(probs[idx])
                        elif d == 7:
                            p7 = float(probs[idx])
                    one_seven_gap = abs(p1 - p7)

                if score > best_any_score:
                    best_any = (img28, pred, confidence, top2_margin)
                    best_any_score = score

                # For strongly occupied threshold cells, allow slightly lower confidence/margin.
                min_conf = CONF_THRESHOLD
                min_margin = TOP2_MARGIN_THRESHOLD
                if occupancy >= THRESH_OCCUPANCY_STRONG:
                    min_conf = max(0.46, CONF_THRESHOLD - 0.08)
                    min_margin = max(0.03, TOP2_MARGIN_THRESHOLD - 0.05)

                # If occupancy is weak, be stricter to suppress tiny-noise false positives.
                if thresh_cell is not None and occupancy < 0.012:
                    min_conf = max(min_conf, 0.62)
                    min_margin = max(min_margin, 0.14)

                accepted = confidence >= min_conf and top2_margin >= min_margin and 1 <= pred <= 9

                # Extra guard for ambiguous 1/7 decisions.
                if accepted and pred in (1, 7):
                    if not (one_seven_gap >= 0.10 or confidence >= 0.78):
                        accepted = False

                # Loop digits are commonly under-confident; keep 7/9 if the cell is strongly occupied.
                if not accepted and occupancy >= THRESH_OCCUPANCY_STRONG and pred in (7, 9):
                    if pred == 7 and confidence >= 0.28 and top2_margin >= 0.01:
                        accepted = True
                    elif pred == 9 and confidence >= 0.26:
                        accepted = True
                    elif confidence >= 0.32 and top2_margin >= 0.02:
                        accepted = True

                if accepted and score > best_ok_score:
                    best_ok = (img28, pred, confidence)
                    best_ok_score = score

            if best_any is None:
                debug_digits.append(np.zeros((28, 28), dtype=np.uint8))
                debug_labels.append(0)
                debug_confidences.append(0.0)
                continue

            debug_img, debug_pred, debug_conf, _debug_margin = best_any
            debug_digits.append(debug_img)
            debug_labels.append(debug_pred if best_ok is not None else 0)
            debug_confidences.append(debug_conf)

            if best_ok is None:
                # If threshold strongly indicates a real digit, keep a conservative fallback.
                if occupancy >= THRESH_OCCUPANCY_STRONG and 1 <= debug_pred <= 9:
                    stable_support = pred_support.get(int(debug_pred), 0) >= 2
                    very_strong_cell = occupancy >= 0.040
                    if (
                        (debug_conf >= 0.43 and _debug_margin >= 0.05)
                        or (stable_support and debug_conf >= 0.34)
                        or (very_strong_cell and debug_conf >= 0.31)
                    ):
                        grid[r][c] = int(debug_pred)
                        confidence_grid[r][c] = float(max(debug_conf, 0.35))
                        given_mask[r][c] = True
                    elif debug_pred == 7 and debug_conf >= 0.20:
                        grid[r][c] = 7
                        confidence_grid[r][c] = float(max(debug_conf, 0.28))
                        given_mask[r][c] = True
                    elif debug_pred == 6 and (debug_conf >= 0.24 or (stable_support and debug_conf >= 0.20)):
                        grid[r][c] = 6
                        confidence_grid[r][c] = float(max(debug_conf, 0.28))
                        given_mask[r][c] = True
                continue

            _img_ok, pred_ok, conf_ok = best_ok
            grid[r][c] = int(pred_ok)
            confidence_grid[r][c] = float(conf_ok)
            given_mask[r][c] = True

    return grid, given_mask, boxes, debug_digits, debug_labels, debug_confidences, confidence_grid


def render_predicted_grid(grid):
    canvas = np.full((450, 450, 3), 255, dtype=np.uint8)
    cell = 50

    for i in range(10):
        thickness = 3 if i % 3 == 0 else 1
        cv2.line(canvas, (0, i * cell), (450, i * cell), (0, 0, 0), thickness)
        cv2.line(canvas, (i * cell, 0), (i * cell, 450), (0, 0, 0), thickness)

    for r in range(9):
        for c in range(9):
            val = grid[r][c]
            if val == 0:
                continue
            text = str(val)
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
            x = c * cell + (cell - tw) // 2
            y = r * cell + (cell + th) // 2
            cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (10, 30, 180), 2, cv2.LINE_AA)

    return canvas


def render_digit_debug_montage(digits, labels=None, confidences=None):
    montage = np.full((252, 252), 255, dtype=np.uint8)
    cell = 28
    for idx in range(81):
        row = idx // 9
        col = idx % 9
        digit = digits[idx] if idx < len(digits) else np.zeros((28, 28), dtype=np.uint8)
        if digit is None:
            digit = np.zeros((28, 28), dtype=np.uint8)
        y1 = row * cell
        x1 = col * cell
        montage[y1 : y1 + cell, x1 : x1 + cell] = digit

    montage = cv2.cvtColor(montage, cv2.COLOR_GRAY2BGR)
    for i in range(10):
        thickness = 2 if i % 3 == 0 else 1
        cv2.line(montage, (0, i * cell), (252, i * cell), (0, 0, 0), thickness)
        cv2.line(montage, (i * cell, 0), (i * cell, 252), (0, 0, 0), thickness)

    if labels is not None and confidences is not None:
        for idx in range(min(81, len(labels))):
            row = idx // 9
            col = idx % 9
            label = labels[idx]
            conf = confidences[idx]
            if label == 0:
                continue
            text = f"{label}:{conf:.2f}"
            cv2.putText(
                montage,
                text,
                (col * cell + 1, row * cell + 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.27,
                (0, 0, 255),
                1,
                cv2.LINE_AA,
            )

    return montage


def majority_vote_grids(grids):
    final_grid = [[0 for _ in range(9)] for _ in range(9)]
    for r in range(9):
        for c in range(9):
            values = [grid[r][c] for grid in grids if grid[r][c] != 0]
            if not values:
                continue
            final_grid[r][c] = Counter(values).most_common(1)[0][0]
    return final_grid


def confidence_weighted_vote_grids(grids, confidence_grids):
    """Consensus-first merge: prefer 2-of-3 agreement, then confidence fallback."""
    if not grids:
        return [[0 for _ in range(9)] for _ in range(9)], [[0.0 for _ in range(9)] for _ in range(9)], 0

    def conflict_cells_count(grid):
        return sum(1 for r in range(9) for c in range(9) if grid[r][c] != 0 and has_conflict(grid, r, c))

    # Pick the best base frame using a quality score that strongly penalizes conflicts.
    best_idx = 0
    best_score = float("-inf")
    for idx, (grid, conf_grid) in enumerate(zip(grids, confidence_grids)):
        digit_count = sum(1 for r in range(9) for c in range(9) if grid[r][c] != 0)
        conf_values = [conf_grid[r][c] for r in range(9) for c in range(9) if grid[r][c] != 0]
        avg_conf = float(sum(conf_values) / len(conf_values)) if conf_values else 0.0
        conflicts = conflict_cells_count(grid)
        score = (2.0 * digit_count) + avg_conf - (6.0 * conflicts)
        if score > best_score:
            best_score = score
            best_idx = idx

    final_grid = [[0 for _ in range(9)] for _ in range(9)]
    final_confidence = [[0.0 for _ in range(9)] for _ in range(9)]
    final_support = [[0 for _ in range(9)] for _ in range(9)]
    cell_vote_meta = [[None for _ in range(9)] for _ in range(9)]

    # Pass 1: per-cell majority (2+ frames agree on same non-zero digit).
    for r in range(9):
        for c in range(9):
            vote_count = {}
            best_conf_by_digit = {}
            conf_sum_by_digit = {}
            for idx, (grid, conf_grid) in enumerate(zip(grids, confidence_grids)):
                digit = grid[r][c]
                if digit == 0:
                    continue
                conf = max(conf_grid[r][c], 0.01)
                vote_count[digit] = vote_count.get(digit, 0) + 1
                best_conf_by_digit[digit] = max(best_conf_by_digit.get(digit, 0.0), conf)
                conf_sum_by_digit[digit] = conf_sum_by_digit.get(digit, 0.0) + conf

            if not vote_count:
                continue

            majority_digits = [d for d, cnt in vote_count.items() if cnt >= 2]
            if majority_digits:
                chosen = max(majority_digits, key=lambda d: best_conf_by_digit[d])

                # Special handling for 1/7 confusion: if 2-vs-1 exists and majority confidence is weak,
                # allow minority override when its confidence is clearly stronger.
                digits_set = set(vote_count.keys())
                if digits_set == {1, 7}:
                    majority_d = 1 if vote_count.get(1, 0) > vote_count.get(7, 0) else 7
                    minority_d = 7 if majority_d == 1 else 1
                    if vote_count.get(majority_d, 0) == 2 and vote_count.get(minority_d, 0) == 1:
                        maj_best = float(best_conf_by_digit.get(majority_d, 0.0))
                        min_best = float(best_conf_by_digit.get(minority_d, 0.0))
                        maj_sum = float(conf_sum_by_digit.get(majority_d, 0.0))
                        min_sum = float(conf_sum_by_digit.get(minority_d, 0.0))
                        if maj_best <= 0.72 and (min_best >= maj_best + 0.10 or min_sum >= 0.9 * maj_sum):
                            chosen = int(minority_d)

                final_grid[r][c] = int(chosen)
                final_confidence[r][c] = float(best_conf_by_digit[chosen])
                final_support[r][c] = int(vote_count[chosen])
                cell_vote_meta[r][c] = (dict(vote_count), dict(best_conf_by_digit))
                continue

            # Pass 2 fallback: no majority, prefer best base frame prediction.
            base_digit = grids[best_idx][r][c]
            if base_digit != 0:
                final_grid[r][c] = int(base_digit)
                final_confidence[r][c] = float(max(confidence_grids[best_idx][r][c], 0.01))
                final_support[r][c] = int(vote_count.get(int(base_digit), 1))
                continue

            # Pass 3 fallback: highest-confidence single prediction among all frames.
            best_digit = 0
            best_conf = 0.0
            for grid, conf_grid in zip(grids, confidence_grids):
                d = grid[r][c]
                if d == 0:
                    continue
                conf = float(max(conf_grid[r][c], 0.01))
                if conf > best_conf:
                    best_conf = conf
                    best_digit = int(d)

            if best_digit != 0:
                final_grid[r][c] = best_digit
                final_confidence[r][c] = best_conf
                final_support[r][c] = int(vote_count.get(int(best_digit), 1))
                cell_vote_meta[r][c] = (dict(vote_count), dict(best_conf_by_digit))

    # Final safety cleanup.
    final_grid, final_confidence = prune_conflicting_digits(final_grid, final_confidence, final_support)

    # Recover pruned cells with conflict-free alternate votes (helps when majority digit was wrong).
    for r in range(9):
        for c in range(9):
            if final_grid[r][c] != 0:
                continue
            meta = cell_vote_meta[r][c]
            if meta is None:
                continue
            vote_count, best_conf_by_digit = meta
            candidates = sorted(
                [
                    (int(d), int(vote_count.get(d, 0)), float(best_conf_by_digit.get(d, 0.0)))
                    for d in vote_count.keys()
                    if int(d) != 0
                ],
                key=lambda it: (it[1], it[2]),
                reverse=True,
            )
            for d, cnt, conf in candidates:
                if cnt <= 0:
                    continue
                if d in (6, 7) and cnt == 1 and conf < 0.26:
                    continue
                if cnt == 1 and conf < 0.45:
                    continue
                final_grid[r][c] = int(d)
                if has_conflict(final_grid, r, c):
                    if d in (6, 7):
                        conflict_positions = set()

                        for cc in range(9):
                            if cc != c and final_grid[r][cc] == d:
                                conflict_positions.add((r, cc))
                        for rr in range(9):
                            if rr != r and final_grid[rr][c] == d:
                                conflict_positions.add((rr, c))

                        box_r = (r // 3) * 3
                        box_c = (c // 3) * 3
                        for rr in range(box_r, box_r + 3):
                            for cc in range(box_c, box_c + 3):
                                if (rr, cc) == (r, c):
                                    continue
                                if final_grid[rr][cc] == d:
                                    conflict_positions.add((rr, cc))

                        if len(conflict_positions) == 1:
                            rr, cc = next(iter(conflict_positions))
                            other_support = int(final_support[rr][cc])
                            other_conf = float(final_confidence[rr][cc])
                            candidate_is_stronger = (
                                (cnt >= other_support + 1)
                                or (cnt >= other_support and conf >= other_conf + 0.08)
                                or (cnt >= 2 and other_support <= 1 and conf >= 0.22)
                            )

                            if candidate_is_stronger:
                                final_grid[rr][cc] = 0
                                final_confidence[rr][cc] = 0.0
                                final_support[rr][cc] = 0

                                if not has_conflict(final_grid, r, c):
                                    final_confidence[r][c] = conf
                                    final_support[r][c] = cnt
                                    break

                    final_grid[r][c] = 0
                    continue
                final_confidence[r][c] = conf
                final_support[r][c] = cnt
                break

    return final_grid, final_confidence, best_idx


def has_conflict(grid, row, col):
    val = grid[row][col]
    if val == 0:
        return False

    if sum(1 for c in range(9) if grid[row][c] == val) > 1:
        return True
    if sum(1 for r in range(9) if grid[r][col] == val) > 1:
        return True

    box_r = (row // 3) * 3
    box_c = (col // 3) * 3
    box_count = 0
    for r in range(box_r, box_r + 3):
        for c in range(box_c, box_c + 3):
            if grid[r][c] == val:
                box_count += 1
    return box_count > 1


def prune_conflicting_digits(grid, confidence_grid, support_grid):
    pruned = copy.deepcopy(grid)
    conf = copy.deepcopy(confidence_grid)
    support = copy.deepcopy(support_grid)

    def removal_key(item):
        sup, cf, rr, cc = item
        d = int(pruned[rr][cc])
        # Aggressive preservation for 6/7 with stable support.
        preserve = 0.0
        if d in (6, 7):
            if sup >= 2:
                preserve += 1.2
            if cf >= 0.30:
                preserve += 0.6
        return (sup + preserve, cf)

    while True:
        # Try to correct known confusion pairs before deleting conflicted cells.
        # This helps when OCR predicts a close wrong class that creates a Sudoku conflict.
        corrected_any = False
        for r in range(9):
            for c in range(9):
                d = int(pruned[r][c])
                if d == 0 or not has_conflict(pruned, r, c):
                    continue

                # Keep this narrow to the known hard pairs observed in this project.
                alt = 0
                if d == 1:
                    alt = 7
                elif d == 8:
                    alt = 6
                elif d == 3:
                    alt = 7

                if alt == 0:
                    continue

                # Only flip uncertain cells; avoid rewriting very strong predictions.
                if float(conf[r][c]) >= 0.86 and int(support[r][c]) >= 2:
                    continue

                old_d = pruned[r][c]
                pruned[r][c] = int(alt)
                if has_conflict(pruned, r, c):
                    pruned[r][c] = old_d
                    continue

                corrected_any = True

        if corrected_any:
            continue

        conflicts = []
        for r in range(9):
            for c in range(9):
                if pruned[r][c] == 0:
                    continue
                if has_conflict(pruned, r, c):
                    conflicts.append((int(support[r][c]), float(conf[r][c]), r, c))

        if not conflicts:
            break

        # Remove the least supported conflict first, then lower confidence.
        _, _, rr, cc = min(conflicts, key=removal_key)
        pruned[rr][cc] = 0
        conf[rr][cc] = 0.0
        support[rr][cc] = 0

    return pruned, conf


def build_support_grid_from_frames(voted_grid, frame_grids):
    support = [[0 for _ in range(9)] for _ in range(9)]
    for r in range(9):
        for c in range(9):
            d = int(voted_grid[r][c])
            if d == 0:
                continue
            count = 0
            for g in frame_grids:
                if int(g[r][c]) == d:
                    count += 1
            support[r][c] = count
    return support


def sanitize_conflicting_givens(grid, confidence_grid, support_grid):
    """Remove weakest conflicting givens until grid becomes Sudoku-consistent."""
    cleaned = copy.deepcopy(grid)
    removed = 0

    while not is_consistent_grid(cleaned):
        conflicts = []
        for r in range(9):
            for c in range(9):
                if cleaned[r][c] == 0:
                    continue
                if has_conflict(cleaned, r, c):
                    sup = int(support_grid[r][c]) if support_grid is not None else 1
                    cf = float(confidence_grid[r][c]) if confidence_grid is not None else 0.0
                    conflicts.append((sup, cf, r, c))

        if not conflicts:
            break

        # Drop least reliable conflicting given first.
        _, _, rr, cc = min(conflicts, key=lambda item: (item[0], item[1]))
        cleaned[rr][cc] = 0
        removed += 1

    return cleaned, removed


def solve_from_prediction_with_relaxation(voted_grid, confidence_grid, support_grid, max_extra_removals: int = 16):
    """
    Try to solve from OCR grid. If inconsistent/unsolved, progressively remove weakest givens.
    Returns: solved_grid_or_input, given_mask_used_for_solution, solved_flag, removed_count
    """
    base = copy.deepcopy(voted_grid)
    total_removed = 0

    # Step 1: ensure consistency first.
    if not is_consistent_grid(base):
        base, removed = sanitize_conflicting_givens(base, confidence_grid, support_grid)
        total_removed += int(removed)

    # Step 2: direct solve attempt.
    trial = copy.deepcopy(base)
    if solve_sudoku(trial):
        given_mask = [[base[r][c] != 0 for c in range(9)] for r in range(9)]
        return trial, given_mask, True, total_removed

    # Step 3: aggressive fallback - relax weakest givens one by one.
    working = copy.deepcopy(base)
    ranked = []
    for r in range(9):
        for c in range(9):
            if working[r][c] == 0:
                continue
            sup = int(support_grid[r][c]) if support_grid is not None else 1
            cf = float(confidence_grid[r][c]) if confidence_grid is not None else 0.0
            ranked.append((sup, cf, r, c))

    ranked.sort(key=lambda item: (item[0], item[1]))

    extra = 0
    for _, _, rr, cc in ranked:
        if extra >= max_extra_removals:
            break
        if working[rr][cc] == 0:
            continue

        working[rr][cc] = 0
        extra += 1

        # Keep working grid valid as we relax givens.
        if not is_consistent_grid(working):
            working, removed_now = sanitize_conflicting_givens(working, confidence_grid, support_grid)
            total_removed += int(removed_now)

        trial = copy.deepcopy(working)
        if solve_sudoku(trial):
            total_removed += extra
            given_mask = [[working[r][c] != 0 for c in range(9)] for r in range(9)]
            return trial, given_mask, True, total_removed

    return voted_grid, [[voted_grid[r][c] != 0 for c in range(9)] for r in range(9)], False, total_removed + extra


def merge_candidate_score_grids(candidate_score_grids, voted_grid, voted_confidence):
    merged = [[Counter() for _ in range(9)] for _ in range(9)]

    for frame_grid in candidate_score_grids:
        for r in range(9):
            for c in range(9):
                scores = frame_grid[r][c]
                if not scores:
                    continue
                for d, s in scores.items():
                    dd = int(d)
                    if 1 <= dd <= 9:
                        merged[r][c][dd] += float(s)

    for r in range(9):
        for c in range(9):
            d = int(voted_grid[r][c])
            if 1 <= d <= 9:
                merged[r][c][d] += float(max(0.2, voted_confidence[r][c]))

    out = [[{} for _ in range(9)] for _ in range(9)]
    for r in range(9):
        for c in range(9):
            out[r][c] = {int(d): float(s) for d, s in merged[r][c].items() if float(s) > 0.0}
    return out


def optimize_grid_with_weighted_consistency(voted_grid, voted_confidence, merged_scores):
    """Choose per-cell digits that maximize OCR confidence under Sudoku uniqueness constraints."""
    domains = {}
    for r in range(9):
        for c in range(9):
            score_map = dict(merged_scores[r][c]) if merged_scores[r][c] else {}
            current = int(voted_grid[r][c])
            if 1 <= current <= 9 and current not in score_map:
                score_map[current] = float(max(voted_confidence[r][c], 0.2))

            if not score_map:
                continue

            ranked = sorted(score_map.items(), key=lambda it: it[1], reverse=True)
            top_score = float(ranked[0][1]) if ranked else 0.0
            keep = []
            for d, s in ranked:
                if len(keep) >= 4:
                    break
                if s >= max(0.18, 0.42 * top_score):
                    keep.append((int(d), float(s)))

            if not keep:
                continue

            domain = {d: s for d, s in keep}
            # Always allow blanking conflicting OCR, but with a small penalty.
            blank_weight = 0.04 if top_score >= 0.70 else (0.10 if top_score >= 0.45 else 0.20)
            domain[0] = float(blank_weight)
            domains[(r, c)] = domain

    if not domains:
        return voted_grid

    assignment = [[0 for _ in range(9)] for _ in range(9)]
    row_used = [set() for _ in range(9)]
    col_used = [set() for _ in range(9)]
    box_used = [set() for _ in range(9)]

    def box_idx(rr, cc):
        return (rr // 3) * 3 + (cc // 3)

    variables = list(domains.keys())

    max_weight_by_var = {pos: max(domains[pos].values()) for pos in variables}
    sorted_max_weights = sorted(max_weight_by_var.values(), reverse=True)
    prefix_best = [0.0]
    for w in sorted_max_weights:
        prefix_best.append(prefix_best[-1] + float(w))

    best_score = float("-inf")
    best_assignment = None

    def choose_var(unassigned):
        best = None
        best_key = None
        for pos in unassigned:
            rr, cc = pos
            vals = [d for d in domains[pos].keys() if d == 0 or (d not in row_used[rr] and d not in col_used[cc] and d not in box_used[box_idx(rr, cc)])]
            key = (len(vals), -max(domains[pos].values()))
            if best_key is None or key < best_key:
                best_key = key
                best = pos
        return best

    def dfs(unassigned, score_so_far):
        nonlocal best_score, best_assignment

        if not unassigned:
            if score_so_far > best_score:
                best_score = score_so_far
                best_assignment = [row[:] for row in assignment]
            return

        optimistic = score_so_far + sum(max_weight_by_var[pos] for pos in unassigned)
        if optimistic <= best_score:
            return

        pos = choose_var(unassigned)
        if pos is None:
            return

        rr, cc = pos
        bidx = box_idx(rr, cc)
        options = sorted(domains[pos].items(), key=lambda it: it[1], reverse=True)

        next_unassigned = [p for p in unassigned if p != pos]
        for d, w in options:
            dd = int(d)
            if dd != 0 and (dd in row_used[rr] or dd in col_used[cc] or dd in box_used[bidx]):
                continue

            assignment[rr][cc] = dd
            if dd != 0:
                row_used[rr].add(dd)
                col_used[cc].add(dd)
                box_used[bidx].add(dd)

            dfs(next_unassigned, score_so_far + float(w))

            if dd != 0:
                row_used[rr].remove(dd)
                col_used[cc].remove(dd)
                box_used[bidx].remove(dd)
            assignment[rr][cc] = 0

    dfs(variables, 0.0)

    if best_assignment is None:
        return voted_grid

    optimized = [[0 for _ in range(9)] for _ in range(9)]
    for r in range(9):
        for c in range(9):
            if (r, c) in domains:
                optimized[r][c] = int(best_assignment[r][c])
            else:
                optimized[r][c] = int(voted_grid[r][c])

    # Final safeguard against any residual conflicts.
    if not is_consistent_grid(optimized):
        return voted_grid
    return optimized


def print_grid(grid, title: str = "Predicted grid"):
    print(title)
    for row in grid:
        print(" ".join(str(v) for v in row))


def draw_solution_on_frame(
    frame: np.ndarray,
    solved_grid,
    given_mask,
    cell_boxes,
    m_screen_to_board: np.ndarray,
    m_frame_to_screen: np.ndarray,
    screen_shape,
):
    overlay = frame.copy()

    # Build top-down solution canvas first.
    board_canvas = np.zeros((450, 450, 3), dtype=np.uint8)
    for r in range(9):
        for c in range(9):
            if given_mask[r][c]:
                continue
            x1, y1, x2, y2 = cell_boxes[r][c]
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)
            cv2.putText(
                board_canvas,
                str(solved_grid[r][c]),
                (cx - 10, cy + 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

    screen_h, screen_w = screen_shape[:2]
    board_to_screen = np.linalg.inv(m_screen_to_board)
    warped_to_screen = cv2.warpPerspective(board_canvas, board_to_screen, (screen_w, screen_h))

    frame_h, frame_w = frame.shape[:2]
    screen_to_frame = np.linalg.inv(m_frame_to_screen)
    warped_to_frame = cv2.warpPerspective(warped_to_screen, screen_to_frame, (frame_w, frame_h))

    mask = cv2.cvtColor(warped_to_frame, cv2.COLOR_BGR2GRAY)
    mask = (mask > 0).astype(np.uint8) * 255

    overlay[mask > 0] = cv2.addWeighted(frame, 0.3, warped_to_frame, 0.7, 0)[mask > 0]
    return overlay


def safe_destroy_window(name: str):
    try:
        cv2.destroyWindow(name)
    except cv2.error:
        pass


def main():
    # Training is strictly offline. Runtime only loads a persisted model.
    classifier = DigitClassifier("ml/knn_mnist.joblib")
    cam = WebcamCapture(index=0, width=640, height=480)

    fps_t0 = time.time()
    fps_frames = 0
    fps = 0.0
    mode = "LIVE"
    last_live_frame = None
    captured_frame = None
    run_captured_processing = False
    recent_frames = deque(maxlen=3)

    captured_display = None
    captured_edges = None
    captured_warp = None
    captured_binary = None
    captured_threshold = None
    captured_predicted = None
    captured_digit_debug = None

    print("Press 'y' to capture/freeze, 'r' to return to live, 'q' to quit.")

    while True:
        if mode == "LIVE":
            ok, frame = cam.read()
            if not ok:
                break

            frame = cv2.resize(frame, (640, 480), interpolation=cv2.INTER_LINEAR)
            last_live_frame = frame.copy()
            recent_frames.append(frame.copy())

            fps_frames += 1
            elapsed = time.time() - fps_t0
            if elapsed >= 1.0:
                fps = fps_frames / elapsed
                fps_t0 = time.time()
                fps_frames = 0

        if mode == "LIVE" and last_live_frame is not None:
            display = last_live_frame.copy()
            screen_quad, edge_map = find_largest_quadrilateral(last_live_frame)

            # Live mode: detection is only visual feedback, never a trigger.
            if screen_quad is not None:
                cv2.polylines(display, [screen_quad.astype(int)], True, (0, 255, 0), 2)

            cv2.putText(display, f"FPS: {fps:.1f}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)
            cv2.putText(display, "MODE: LIVE", (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.putText(display, "Press y to capture", (10, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

            cv2.imshow("sudoku_solver", display)
            cv2.imshow("edges", edge_map)

        elif mode == "CAPTURED" and captured_frame is not None:
            if run_captured_processing:
                processed_grids = []
                processed_given_masks = []
                processed_boxes = []
                processed_debug_digits = []
                processed_debug_labels = []
                processed_debug_confidences = []
                processed_confidence_grids = []
                display = None
                edge_map = None
                threshold = None

                frames_to_process = list(recent_frames)[-3:]
                if len(frames_to_process) < 3 and captured_frame is not None:
                    frames_to_process = [captured_frame] * 3

                for frame_index, processed_frame in enumerate(frames_to_process):
                    frame_display = processed_frame.copy()
                    frame_edges = np.zeros((frame_display.shape[0], frame_display.shape[1]), dtype=np.uint8)

                    screen_quad, frame_edges = find_largest_quadrilateral(processed_frame)
                    if screen_quad is None:
                        continue

                    cv2.polylines(frame_display, [screen_quad.astype(int)], True, (0, 255, 0), 2)

                    screen_warp, m_frame_to_screen = four_point_transform(processed_frame, screen_quad)
                    _, sudoku_data, _ = find_sudoku_grid(screen_warp)
                    if sudoku_data is None:
                        continue

                    warped_sudoku, m_screen_to_board = sudoku_data
                    warped_gray = cv2.cvtColor(warped_sudoku, cv2.COLOR_BGR2GRAY)
                    threshold = cv2.adaptiveThreshold(
                        warped_gray,
                        255,
                        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                        cv2.THRESH_BINARY_INV,
                        11,
                        2,
                    )
                    cv2.imshow("threshold", threshold)

                    binary = preprocess_warped_grid(warped_sudoku)
                    grid, given_mask, boxes, digit_debug, debug_labels, debug_confidences, confidence_grid = classify_grid(
                        binary,
                        classifier,
                        threshold,
                    )
                    print_grid(grid, title=f"Predicted grid before solve (frame {frame_index + 1})")

                    processed_grids.append(grid)
                    processed_given_masks.append(given_mask)
                    processed_boxes.append(boxes)
                    processed_debug_digits.append(digit_debug)
                    processed_debug_labels.append(debug_labels)
                    processed_debug_confidences.append(debug_confidences)
                    processed_confidence_grids.append(confidence_grid)

                    display = frame_display if display is None else display
                    edge_map = frame_edges if edge_map is None else edge_map
                    captured_warp = warped_sudoku
                    captured_binary = binary
                    captured_threshold = threshold

                if processed_grids:
                    final_grid, voted_confidence, best_idx = confidence_weighted_vote_grids(
                        processed_grids,
                        processed_confidence_grids,
                    )
                    final_boxes = processed_boxes[best_idx]
                    digit_montage = render_digit_debug_montage(
                        processed_debug_digits[best_idx],
                        processed_debug_labels[best_idx],
                        processed_debug_confidences[best_idx],
                    )
                    predicted_view = render_predicted_grid(final_grid)
                    candidate = copy.deepcopy(final_grid)
                    print_grid(candidate, title="Final voted grid")

                    # Build solve candidates from voted grid and each frame grid, then choose
                    # the one that needs the fewest relaxed givens to solve.
                    solve_candidates = [
                        ("voted", final_grid, voted_confidence),
                    ]
                    for frame_i, (fg, fc) in enumerate(zip(processed_grids, processed_confidence_grids), start=1):
                        solve_candidates.append((f"frame{frame_i}", fg, fc))

                    best_solution = None
                    best_rank = None
                    for label, grid_in, conf_in in solve_candidates:
                        support_in = build_support_grid_from_frames(grid_in, processed_grids)
                        solved_grid_i, given_mask_i, solved_i, removed_i = solve_from_prediction_with_relaxation(
                            copy.deepcopy(grid_in),
                            conf_in,
                            support_in,
                        )

                        # Visual givens remain the originally detected non-zero cells from this source.
                        visual_given_mask_i = [[int(grid_in[rr][cc]) != 0 for cc in range(9)] for rr in range(9)]

                        mismatch_count = 0
                        for rr in range(9):
                            for cc in range(9):
                                if visual_given_mask_i[rr][cc] and int(grid_in[rr][cc]) != int(solved_grid_i[rr][cc]):
                                    mismatch_count += 1

                        original_filled = sum(1 for rr in range(9) for cc in range(9) if int(grid_in[rr][cc]) != 0)
                        rank = (
                            0 if solved_i else 1,
                            int(mismatch_count),
                            int(removed_i),
                            -int(original_filled),
                        )

                        if best_rank is None or rank < best_rank:
                            best_rank = rank
                            best_solution = (
                                label,
                                solved_grid_i,
                                visual_given_mask_i,
                                solved_i,
                                removed_i,
                                original_filled,
                                mismatch_count,
                            )

                    if best_solution is None:
                        solved_grid, solve_given_mask, solved, removed_count = candidate, [[candidate[r][c] != 0 for c in range(9)] for r in range(9)], False, 0
                        chosen_label = "voted"
                        chosen_filled = sum(1 for rr in range(9) for cc in range(9) if int(candidate[rr][cc]) != 0)
                        chosen_mismatch = 0
                    else:
                        (
                            chosen_label,
                            solved_grid,
                            solve_given_mask,
                            solved,
                            removed_count,
                            chosen_filled,
                            chosen_mismatch,
                        ) = best_solution

                    print(
                        f"Solve source: {chosen_label} (givens={chosen_filled}, mismatches={chosen_mismatch}, relaxed={removed_count}, solved={solved})"
                    )

                    if solved and display is not None:
                        if removed_count > 0:
                            print(f"Solver relaxed {removed_count} uncertain givens before solving.")
                        display = draw_solution_on_frame(
                            display,
                            solved_grid,
                            solve_given_mask,
                            final_boxes,
                            m_screen_to_board,
                            m_frame_to_screen,
                            screen_warp.shape,
                        )
                    else:
                        print("Unable to solve from current prediction; keep board steady and capture again.")

                    captured_display = display
                    captured_edges = edge_map
                    captured_predicted = predicted_view
                    captured_digit_debug = digit_montage

                run_captured_processing = False

            if captured_display is not None:
                shown = captured_display.copy()
                cv2.imshow("sudoku_solver", shown)

            if captured_edges is not None:
                cv2.imshow("edges", captured_edges)
            if captured_warp is not None:
                cv2.imshow("sudoku_warp", captured_warp)
            if captured_binary is not None:
                cv2.imshow("binary_grid", captured_binary)
            if captured_threshold is not None:
                cv2.imshow("threshold", captured_threshold)
            if captured_predicted is not None:
                cv2.imshow("predicted_grid", captured_predicted)
            if captured_digit_debug is not None:
                cv2.imshow("digit_debug", captured_digit_debug)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("y") and mode == "LIVE" and last_live_frame is not None:
            captured_frame = last_live_frame.copy()
            mode = "CAPTURED"
            run_captured_processing = True
        elif key == ord("r") and mode == "CAPTURED":
            mode = "LIVE"
            captured_frame = None
            run_captured_processing = False
            captured_display = None
            captured_edges = None
            captured_warp = None
            captured_binary = None
            captured_threshold = None
            captured_predicted = None
            captured_digit_debug = None

            safe_destroy_window("sudoku_warp")
            safe_destroy_window("binary_grid")
            safe_destroy_window("threshold")
            safe_destroy_window("predicted_grid")
            safe_destroy_window("digit_debug")
        elif key == ord("q"):
            break

    cam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
