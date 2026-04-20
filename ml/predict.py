from pathlib import Path
from typing import Any, cast
import joblib
import numpy as np
import cv2
from skimage.feature import hog


CONF_THRESHOLD = 0.58
TOP2_MARGIN_THRESHOLD = 0.12


class DigitClassifier:
    def __init__(self, model_path: str = "ml/knn_mnist.joblib"):
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(
                f"Model file not found: {path}. Train it first with: python -m ml.train_model --dataset mnist_png"
            )
        self.artifact = joblib.load(path)
        self.model: Any

        if isinstance(self.artifact, dict) and self.artifact.get("kind") == "hog_svm":
            self.kind = "hog_svm"
            artifact_dict = cast(dict[str, Any], self.artifact)
            self.model = artifact_dict["model"]
        else:
            # Backward compatibility for previously saved flat-pixel models.
            self.kind = "legacy_flat"
            self.model = self.artifact

    @staticmethod
    def _hog_features(img_28x28: np.ndarray) -> np.ndarray:
        return hog(
            img_28x28,
            orientations=9,
            pixels_per_cell=(4, 4),
            cells_per_block=(2, 2),
            block_norm="L2-Hys",
            transform_sqrt=True,
            feature_vector=True,
        ).astype(np.float32)

    @staticmethod
    def _softmax(scores: np.ndarray) -> np.ndarray:
        scores = np.asarray(scores, dtype=np.float32)
        scores = scores - np.max(scores)
        exp_scores = np.exp(scores)
        denom = np.sum(exp_scores)
        if denom <= 0:
            return np.ones_like(exp_scores) / max(len(exp_scores), 1)
        return exp_scores / denom

    @staticmethod
    def _shape_stats(img_28x28: np.ndarray):
        bin_img = (img_28x28 > 50).astype(np.uint8) * 255
        total_fg = float(np.sum(bin_img > 0))
        if total_fg <= 1:
            return {
                "top_ratio": 0.0,
                "center_ratio": 0.0,
                "diag7_ratio": 0.0,
                "bottom_ratio": 0.0,
                "upper_ratio": 0.0,
                "lower_ratio": 0.0,
                "left_ratio": 0.0,
                "right_ratio": 0.0,
                "bbox_aspect": 0.0,
                "bbox_width_ratio": 0.0,
                "bbox_top_density": 0.0,
                "holes": 0,
                "hole_y": 0.5,
            }

        top_ratio = float(np.sum(bin_img[:8, :] > 0) / total_fg)
        center_ratio = float(np.sum(bin_img[:, 11:17] > 0) / total_fg)
        bottom_ratio = float(np.sum(bin_img[19:, :] > 0) / total_fg)
        upper_ratio = float(np.sum(bin_img[:14, :] > 0) / total_fg)
        lower_ratio = float(np.sum(bin_img[14:, :] > 0) / total_fg)
        left_ratio = float(np.sum(bin_img[:, :14] > 0) / total_fg)
        right_ratio = float(np.sum(bin_img[:, 14:] > 0) / total_fg)

        ys, xs = np.where(bin_img > 0)
        y1, y2 = int(np.min(ys)), int(np.max(ys))
        x1, x2 = int(np.min(xs)), int(np.max(xs))
        bw = max(1, x2 - x1 + 1)
        bh = max(1, y2 - y1 + 1)
        bbox_aspect = float(bw / float(bh))
        bbox_width_ratio = float(bw / 28.0)

        bbox = (bin_img[y1 : y2 + 1, x1 : x2 + 1] > 0).astype(np.uint8)
        top_band_h = max(1, int(round(0.20 * bbox.shape[0])))
        bbox_top_density = float(np.mean(bbox[:top_band_h, :]))

        # Energy around the descending diagonal band (top-right to bottom-left), useful for digit 7.
        yy, xx = np.indices(bin_img.shape)
        diag_mask = np.abs((xx + yy) - 27) <= 3
        diag7_ratio = float(np.sum((bin_img > 0) & diag_mask) / total_fg)

        contours, hierarchy = cv2.findContours(bin_img, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        holes = 0
        hole_y_values = []
        if hierarchy is not None and len(contours) > 0:
            h = hierarchy[0]
            for i, cnt in enumerate(contours):
                parent = h[i][3]
                if parent != -1:
                    area = cv2.contourArea(cnt)
                    if area < 6:
                        continue
                    m = cv2.moments(np.asarray(cnt, dtype=np.int32))
                    if abs(m["m00"]) < 1e-6:
                        continue
                    cy = m["m01"] / m["m00"]
                    holes += 1
                    hole_y_values.append(float(cy / 28.0))

        hole_y = float(np.mean(hole_y_values)) if hole_y_values else 0.5
        return {
            "top_ratio": top_ratio,
            "center_ratio": center_ratio,
            "diag7_ratio": diag7_ratio,
            "bottom_ratio": bottom_ratio,
            "upper_ratio": upper_ratio,
            "lower_ratio": lower_ratio,
            "left_ratio": left_ratio,
            "right_ratio": right_ratio,
            "bbox_aspect": bbox_aspect,
            "bbox_width_ratio": bbox_width_ratio,
            "bbox_top_density": bbox_top_density,
            "holes": holes,
            "hole_y": hole_y,
        }

    @staticmethod
    def _normalize_probs(probs: np.ndarray) -> np.ndarray:
        p = np.asarray(probs, dtype=np.float32)
        p = np.clip(p, 1e-9, None)
        s = float(np.sum(p))
        if s <= 0:
            return np.ones_like(p) / float(len(p))
        return p / s

    @staticmethod
    def _one_seven_profile(img_28x28: np.ndarray) -> dict[str, float]:
        """Extract lightweight stroke-profile cues that separate 1 from 7."""
        bin_img = (img_28x28 > 50).astype(np.uint8)
        h, w = bin_img.shape

        top_end = max(1, int(round(0.32 * h)))
        top_rows = bin_img[:top_end, :]
        top_bar_strength = float(np.max(np.mean(top_rows, axis=1))) if top_rows.size > 0 else 0.0

        y0, y1 = int(round(0.20 * h)), int(round(0.90 * h))
        x0, x1 = int(round(0.35 * w)), int(round(0.65 * w))
        center_band = bin_img[y0:y1, x0:x1]
        center_stem_strength = float(np.max(np.mean(center_band, axis=0))) if center_band.size > 0 else 0.0

        ys, xs = np.where(bin_img > 0)
        if xs.size == 0:
            leftward_slope = 0.0
        else:
            top_mask = ys <= int(round(0.40 * h))
            bot_mask = ys >= int(round(0.60 * h))
            top_cx = float(np.mean(xs[top_mask])) if np.any(top_mask) else float(np.mean(xs))
            bot_cx = float(np.mean(xs[bot_mask])) if np.any(bot_mask) else float(np.mean(xs))
            # Positive when strokes drift from top-right toward lower-left (common in 7).
            leftward_slope = float((top_cx - bot_cx) / float(w))

        return {
            "top_bar_strength": top_bar_strength,
            "center_stem_strength": center_stem_strength,
            "leftward_slope": leftward_slope,
        }

    @staticmethod
    def _six_eight_profile(img_28x28: np.ndarray) -> dict[str, float]:
        """Extract loop-balance cues that separate 6 from 8."""
        bin_img = (img_28x28 > 50).astype(np.uint8)
        h, w = bin_img.shape

        upper_half = bin_img[: h // 2, :]
        lower_half = bin_img[h // 2 :, :]
        upper_fill = float(np.mean(upper_half)) if upper_half.size > 0 else 0.0
        lower_fill = float(np.mean(lower_half)) if lower_half.size > 0 else 0.0

        left_fill = float(np.mean(bin_img[:, : w // 2])) if w // 2 > 0 else 0.0
        right_fill = float(np.mean(bin_img[:, w // 2 :])) if w // 2 > 0 else 0.0

        # Two-loop support: count hole-like contours and their balance between upper/lower halves.
        contours, hierarchy = cv2.findContours((bin_img * 255).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        hole_count = 0
        upper_holes = 0
        lower_holes = 0
        if hierarchy is not None and len(contours) > 0:
            hinfo = hierarchy[0]
            for i, cnt in enumerate(contours):
                parent = hinfo[i][3]
                if parent == -1:
                    continue
                area = cv2.contourArea(cnt)
                if area < 6:
                    continue
                m = cv2.moments(np.asarray(cnt, dtype=np.int32))
                if abs(m["m00"]) < 1e-6:
                    continue
                cy = m["m01"] / m["m00"]
                hole_count += 1
                if cy < (h * 0.5):
                    upper_holes += 1
                else:
                    lower_holes += 1

        return {
            "upper_fill": upper_fill,
            "lower_fill": lower_fill,
            "left_fill": left_fill,
            "right_fill": right_fill,
            "hole_count": float(hole_count),
            "upper_holes": float(upper_holes),
            "lower_holes": float(lower_holes),
        }

    @staticmethod
    def _loop_digit_profile(img_28x28: np.ndarray) -> dict[str, float]:
        """Extract cues for 6/7/9 style digits that should not be dropped."""
        bin_img = (img_28x28 > 50).astype(np.uint8)
        h, w = bin_img.shape

        top = float(np.mean(bin_img[: max(1, h // 3), :]))
        mid = float(np.mean(bin_img[h // 3 : (2 * h) // 3, :]))
        bot = float(np.mean(bin_img[(2 * h) // 3 :, :]))
        left = float(np.mean(bin_img[:, : w // 2]))
        right = float(np.mean(bin_img[:, w // 2 :]))

        contours, hierarchy = cv2.findContours((bin_img * 255).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        holes = 0
        upper_holes = 0
        lower_holes = 0
        if hierarchy is not None and len(contours) > 0:
            hinfo = hierarchy[0]
            for i, cnt in enumerate(contours):
                if hinfo[i][3] == -1:
                    continue
                area = cv2.contourArea(cnt)
                if area < 5:
                    continue
                m = cv2.moments(np.asarray(cnt, dtype=np.int32))
                if abs(m["m00"]) < 1e-6:
                    continue
                cy = m["m01"] / m["m00"]
                holes += 1
                if cy < h * 0.5:
                    upper_holes += 1
                else:
                    lower_holes += 1

        # Top-right to bottom-left diagonal density helps 7.
        yy, xx = np.indices(bin_img.shape)
        diag_mask = np.abs((xx + yy) - 27) <= 3
        diag = float(np.mean((bin_img > 0) & diag_mask))

        return {
            "top": top,
            "mid": mid,
            "bot": bot,
            "left": left,
            "right": right,
            "holes": float(holes),
            "upper_holes": float(upper_holes),
            "lower_holes": float(lower_holes),
            "diag": diag,
        }

    def _aggressive_confusion_boost(self, probs: np.ndarray, img_28x28: np.ndarray) -> np.ndarray:
        """Aggressively separate 1/7/5/6/9 using shape priors."""
        pmap = self._digit_probs_map(probs)
        stats = self._shape_stats(img_28x28)
        p17 = self._one_seven_profile(img_28x28)
        ploop = self._loop_digit_profile(img_28x28)

        # 1 vs 7
        if (
            stats["diag7_ratio"] >= 0.18
            and stats["top_ratio"] >= 0.20
            and stats["bbox_top_density"] >= 0.42
        ):
            pmap[7] *= 1.28
            pmap[1] *= 0.90
        if (
            stats["center_ratio"] >= 0.33
            and stats["diag7_ratio"] <= 0.16
            and stats["bbox_width_ratio"] <= 0.44
            and stats["bbox_top_density"] <= 0.50
        ):
            pmap[1] *= 1.30
            pmap[7] *= 0.90

        # Extra profile-level nudge for close 1/7 cases.
        if p17["top_bar_strength"] >= 0.44 and p17["leftward_slope"] >= 0.06:
            pmap[7] *= 1.16
            pmap[1] *= 0.93
        if p17["center_stem_strength"] >= 0.52 and p17["top_bar_strength"] <= 0.50:
            pmap[1] *= 1.16
            pmap[7] *= 0.93

        # 5 vs 6 vs 9
        if stats["holes"] >= 1:
            # Upper loop tends to 9, lower loop tends to 6.
            if stats["hole_y"] < 0.50:
                pmap[9] *= 1.42
                pmap[6] *= 0.90
                pmap[5] *= 0.92
            else:
                pmap[6] *= 1.42
                pmap[9] *= 0.90
                pmap[5] *= 0.92
        else:
            # No loop present biases toward 5 rather than 6/9.
            if stats["top_ratio"] >= 0.17 and stats["left_ratio"] >= 0.46:
                pmap[5] *= 1.25
                pmap[6] *= 0.88
                pmap[9] *= 0.90

        # Extra separation for strong lower mass (often 6) and right-heavy upper mass (often 9)
        if stats["lower_ratio"] >= 0.56 and stats["holes"] >= 1:
            pmap[6] *= 1.15
        if stats["upper_ratio"] >= 0.56 and stats["right_ratio"] >= 0.52 and stats["holes"] >= 1:
            pmap[9] *= 1.15

        # 6 vs 8: 8 typically exhibits two enclosed regions or a more balanced top/bottom fill.
        p68 = self._six_eight_profile(img_28x28)
        if stats["holes"] >= 2:
            pmap[8] *= 1.28
            pmap[6] *= 0.90
        elif stats["holes"] == 1:
            if stats["hole_y"] >= 0.48 and stats["lower_ratio"] >= 0.52:
                pmap[6] *= 1.14
                pmap[8] *= 0.92
            elif abs(stats["upper_ratio"] - stats["lower_ratio"]) <= 0.08 and stats["center_ratio"] >= 0.24:
                pmap[8] *= 1.10
                pmap[6] *= 0.95

        # Strong symmetry/dual-loop cues favor 8.
        if p68["hole_count"] >= 2:
            pmap[8] *= 1.22
            pmap[6] *= 0.90
        if p68["upper_fill"] >= 0.22 and p68["lower_fill"] >= 0.22 and abs(p68["upper_fill"] - p68["lower_fill"]) <= 0.08:
            pmap[8] *= 1.12
            pmap[6] *= 0.94
        if p68["lower_fill"] >= p68["upper_fill"] + 0.08:
            pmap[6] *= 1.15
            pmap[8] *= 0.92

        # 6/7/9 loop-digit recovery: these should be less likely to fall below the decision line.
        if ploop["holes"] >= 1:
            if ploop["upper_holes"] >= 1 and ploop["bot"] >= 0.10:
                pmap[9] *= 1.18
                pmap[6] *= 0.94
            if ploop["lower_holes"] >= 1 and ploop["bot"] >= 0.16:
                pmap[6] *= 1.18
                pmap[9] *= 0.94
            if ploop["diag"] >= 0.10 and ploop["top"] >= 0.20:
                pmap[7] *= 1.18
                pmap[1] *= 0.94

        # Targeted hard pairs still seen in this pipeline: 3->7 and 8->6/7.
        seven_like = (
            stats["diag7_ratio"] >= 0.14
            and ploop["diag"] >= 0.082
            and ploop["top"] >= 0.18
            and stats["top_ratio"] >= 0.18
        )
        if seven_like:
            pmap[7] *= 1.32
            pmap[3] *= 0.82
            pmap[8] *= 0.92

        # Strong 7 signature: top bar + descending diagonal trend.
        if seven_like and p17["top_bar_strength"] >= 0.40 and p17["leftward_slope"] >= 0.03:
            pmap[7] *= 1.42
            pmap[3] *= 0.64
            pmap[8] *= 0.84

        six_like = (
            (stats["holes"] >= 1 and stats["hole_y"] >= 0.46 and stats["lower_ratio"] >= 0.50)
            or (ploop["lower_holes"] >= 1 and ploop["bot"] >= 0.13)
            or (stats["lower_ratio"] >= 0.56 and stats["center_ratio"] <= 0.30)
        )
        if six_like:
            pmap[6] *= 1.24
            pmap[8] *= 0.86

        # Strong 6 signature: lower-heavy loop mass with weak upper balance.
        if six_like and (stats["lower_ratio"] >= stats["upper_ratio"] + 0.08 or ploop["bot"] >= 0.16):
            pmap[6] *= 1.34
            pmap[8] *= 0.74

        # Convert back to dense probability vector aligned with model classes order.
        classes = getattr(self.model, "classes_", None)
        if classes is None:
            classes = np.arange(len(probs))
        out = np.zeros_like(np.asarray(probs, dtype=np.float32))
        for idx, cls in enumerate(classes):
            d = int(cls)
            out[idx] = float(pmap.get(d, float(probs[idx])))

        return self._normalize_probs(out)

    def _digit_probs_map(self, probs: np.ndarray) -> dict[int, float]:
        probs_map = {d: 0.0 for d in range(10)}
        classes = getattr(self.model, "classes_", None)
        if classes is None:
            classes = np.arange(len(probs))
        for idx, cls in enumerate(classes):
            d = int(cls)
            if 0 <= d <= 9:
                probs_map[d] = float(probs[idx])
        return probs_map

    def _top_digits(self, probs: np.ndarray, k: int = 3) -> list[int]:
        p = self._digit_probs_map(probs)
        ranked = sorted(p.items(), key=lambda it: it[1], reverse=True)
        return [int(d) for d, _ in ranked[: max(1, k)]]

    def _disambiguate_digit(self, pred: int, confidence: float, probs: np.ndarray | None, top2_margin: float, img_28x28: np.ndarray) -> int:
        if probs is None:
            return pred

        # Keep strong predictions untouched, except known stubborn paths we still want to correct.
        if confidence >= 0.82 and top2_margin >= 0.20 and pred not in (3, 8):
            return pred

        p = self._digit_probs_map(probs)
        top_digits = self._top_digits(probs, k=3)
        top2_set = set(top_digits[:2])
        stats = self._shape_stats(img_28x28)
        ploop = self._loop_digit_profile(img_28x28)
        p17_all = self._one_seven_profile(img_28x28)

        # Only intervene if the current prediction itself is one side of the pair
        # and the opposite class is also among top-2 predictions.

        # 1 vs 7: 7 usually has strong top bar + descending diagonal; 1 has strong center column.
        if pred in (1, 7) and {1, 7}.issubset(set(top_digits)) and abs(p[1] - p[7]) <= 0.28:
            p17 = p17_all

            is_7_shape = (
                stats["top_ratio"] >= 0.22
                and stats["diag7_ratio"] >= 0.18
                and stats["bbox_top_density"] >= 0.40
                and stats["bbox_width_ratio"] >= 0.40
            )
            is_1_shape = (
                stats["center_ratio"] >= 0.30
                and stats["diag7_ratio"] <= 0.17
                and stats["bbox_width_ratio"] <= 0.44
            )

            # Profile scoring: 7 favors top bar + descending diagonal/lean;
            # 1 favors central vertical stem and narrow width.
            s7 = (
                1.30 * stats["diag7_ratio"]
                + 1.10 * p17["top_bar_strength"]
                + 0.65 * stats["bbox_width_ratio"]
                + 0.90 * max(0.0, p17["leftward_slope"])
                - 0.85 * p17["center_stem_strength"]
            )
            s1 = (
                1.45 * p17["center_stem_strength"]
                + 1.00 * stats["center_ratio"]
                + 0.75 * (1.0 - stats["bbox_width_ratio"])
                - 0.95 * stats["diag7_ratio"]
                - 0.60 * p17["top_bar_strength"]
            )

            if is_7_shape and not is_1_shape:
                return 7
            if is_1_shape and not is_7_shape:
                return 1

            if s7 - s1 >= 0.06:
                return 7
            if s1 - s7 >= 0.06:
                return 1

            # Extra aggressive tie-break at low confidence.
            if confidence <= 0.72:
                if p17["top_bar_strength"] >= 0.46 and p17["leftward_slope"] >= 0.05:
                    return 7
                if p17["center_stem_strength"] >= 0.56 and p17["top_bar_strength"] <= 0.50:
                    return 1
            return pred

        # 6 vs 8: treat as a dedicated confusion pair when close.
        if pred in (6, 8) and {6, 8}.issubset(set(top_digits)) and abs(p[6] - p[8]) <= 0.24:
            p68 = self._six_eight_profile(img_28x28)
            if stats["holes"] >= 2 or p68["hole_count"] >= 2:
                return 8
            if (stats["holes"] == 1 or p68["hole_count"] == 1) and (stats["hole_y"] >= 0.48 or p68["lower_fill"] >= p68["upper_fill"] + 0.06):
                return 6
            if (
                abs(stats["upper_ratio"] - stats["lower_ratio"]) <= 0.07
                and stats["center_ratio"] >= 0.24
            ) or (
                p68["upper_fill"] >= 0.22
                and p68["lower_fill"] >= 0.22
                and abs(p68["upper_fill"] - p68["lower_fill"]) <= 0.08
            ):
                return 8
            return pred

        # Recover 6 when model outputs 8 but loop/weight cues indicate 6.
        if pred == 8 and confidence <= 0.97:
            six_like = (
                (stats["holes"] >= 1 and stats["hole_y"] >= 0.46 and stats["lower_ratio"] >= 0.50)
                or (ploop["lower_holes"] >= 1 and ploop["bot"] >= 0.13)
                or (stats["lower_ratio"] >= 0.56 and stats["center_ratio"] <= 0.30)
            )
            if six_like and p[6] >= max(0.04, 0.30 * p[8]):
                return 6

        # Recover 7 when model outputs 8 but shape is clearly diagonal/top-bar heavy.
        if pred == 8 and confidence <= 0.97:
            seven_like = (
                stats["diag7_ratio"] >= 0.15
                and ploop["diag"] >= 0.082
                and ploop["top"] >= 0.18
                and stats["holes"] == 0
            )
            if seven_like and p17_all["top_bar_strength"] >= 0.40 and p17_all["leftward_slope"] >= 0.02 and p[7] >= max(0.04, 0.26 * p[8]):
                return 7

        # 6/7/9 should not disappear when loop evidence is present.
        if pred in (6, 7, 9) and confidence <= 0.78 and ploop["holes"] >= 1:
            if pred == 9 and ploop["upper_holes"] >= 1 and ploop["bot"] >= 0.10:
                return 9
            if pred == 6 and ploop["lower_holes"] >= 1 and ploop["bot"] >= 0.14:
                return 6
            if pred == 7 and ploop["diag"] >= 0.10 and ploop["top"] >= 0.20:
                return 7

        if pred == 7 and confidence <= 0.76:
            if ploop["diag"] >= 0.085 and ploop["top"] >= 0.18 and p[7] >= p[1] * 0.92:
                return 7

        # Recover 7 when model outputs 3 but stroke direction strongly matches 7.
        if pred == 3 and confidence <= 0.97:
            seven_like = (
                stats["diag7_ratio"] >= 0.14
                and ploop["diag"] >= 0.082
                and ploop["top"] >= 0.18
            )
            strong_seven_stroke = p17_all["top_bar_strength"] >= 0.40 and p17_all["leftward_slope"] >= 0.02
            if seven_like and (p[7] >= max(0.04, 0.32 * p[3]) or (strong_seven_stroke and p[7] >= 0.03)):
                return 7

        # 5 vs 6: 6 tends to show an enclosed lower loop.
        if pred in (5, 6) and top2_set == {5, 6} and abs(p[5] - p[6]) <= 0.24:
            if stats["holes"] >= 1:
                return 6
            return 5

        # Recover missed 6 when model is uncertain but loop geometry is present.
        if 6 in top_digits and confidence <= 0.72:
            six_like = (
                stats["holes"] >= 1
                and stats["hole_y"] >= 0.44
                and stats["bottom_ratio"] >= 0.20
            )
            if six_like and p[6] >= 0.16:
                return 6

        # 6 vs 9: both can have one hole; upper hole -> 9, lower hole -> 6.
        if pred in (6, 9) and top2_set == {6, 9} and abs(p[6] - p[9]) <= 0.22 and stats["holes"] >= 1:
            return 9 if stats["hole_y"] < 0.52 else 6

        # Recover missed 9s only if 9 is already in top-3 and confidence is low.
        if pred in (6, 9) and 9 in top_digits and confidence <= 0.70 and p[9] >= 0.20 and stats["holes"] >= 1 and stats["hole_y"] < 0.50:
            return 9

        return pred

    def predict_digit_with_confidence(self, img_28x28: np.ndarray):
        if img_28x28.shape != (28, 28):
            raise ValueError("predict_digit_with_confidence expects a 28x28 image")

        if self.kind == "hog_svm":
            # Aggressive multi-view ensemble.
            k2 = np.ones((2, 2), np.uint8)
            k3 = np.ones((3, 3), np.uint8)
            views = [
                img_28x28,
                cv2.GaussianBlur(img_28x28, (3, 3), 0.6),
                cv2.morphologyEx(img_28x28, cv2.MORPH_CLOSE, k2),
                cv2.dilate(img_28x28, k2, iterations=1),
                cv2.erode(img_28x28, k2, iterations=1),
            ]

            for ang in (-6.0, -3.0, 3.0, 6.0):
                m = cv2.getRotationMatrix2D((14, 14), ang, 1.0)
                views.append(cv2.warpAffine(img_28x28, m, (28, 28), flags=cv2.INTER_LINEAR, borderValue=0))

            # Shear views to recover slanted handwritten-style 1/7.
            sh1 = np.array([[1.0, 0.14, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
            sh2 = np.array([[1.0, -0.14, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
            views.append(cv2.warpAffine(img_28x28, sh1, (28, 28), flags=cv2.INTER_LINEAR, borderValue=0))
            views.append(cv2.warpAffine(img_28x28, sh2, (28, 28), flags=cv2.INTER_LINEAR, borderValue=0))
            views.append(cv2.morphologyEx(img_28x28, cv2.MORPH_CLOSE, k3))

            # Weights favor original/close views but still include robustness transforms.
            weights = np.array([1.35, 1.05, 1.20, 0.90, 0.90, 0.85, 0.90, 0.90, 0.85, 0.80, 0.80, 1.00], dtype=np.float32)
            weights = weights[: len(views)]
            weights = weights / np.sum(weights)

            prob_list = []
            if hasattr(self.model, "predict_proba"):
                for view in views:
                    x = self._hog_features(view).reshape(1, -1)
                    base_probs = np.asarray(self.model.predict_proba(x)[0], dtype=np.float32)
                    boosted = self._aggressive_confusion_boost(base_probs, view)
                    prob_list.append(boosted)

                probs = np.average(np.stack(prob_list, axis=0), axis=0, weights=weights)
                digit_idx = int(np.argmax(probs))
                digit = int(self.model.classes_[digit_idx])
                confidence = float(np.max(probs))
                sorted_probs = np.sort(probs)
                top2_margin = float(sorted_probs[-1] - sorted_probs[-2]) if len(sorted_probs) >= 2 else 1.0
                digit = self._disambiguate_digit(digit, confidence, probs, top2_margin, img_28x28)
                return digit, confidence, probs, top2_margin

            if hasattr(self.model, "decision_function"):
                classes = getattr(self.model, "classes_", None)
                for view in views:
                    x = self._hog_features(view).reshape(1, -1)
                    raw_scores = self.model.decision_function(x)
                    scores = np.asarray(raw_scores, dtype=np.float32).reshape(-1)
                    base_probs = self._softmax(scores)
                    boosted = self._aggressive_confusion_boost(base_probs, view)
                    prob_list.append(boosted)
                    if classes is None:
                        classes = np.arange(len(scores))

                probs = np.average(np.stack(prob_list, axis=0), axis=0, weights=weights)
                digit_idx = int(np.argmax(probs))
                if classes is None:
                    classes = np.arange(len(probs))
                digit = int(classes[digit_idx])
                confidence = float(probs[digit_idx])
                sorted_probs = np.sort(probs)
                top2_margin = float(sorted_probs[-1] - sorted_probs[-2]) if len(sorted_probs) >= 2 else 1.0
                digit = self._disambiguate_digit(digit, confidence, probs, top2_margin, img_28x28)
                return digit, confidence, probs, top2_margin

            x = self._hog_features(img_28x28).reshape(1, -1)
            digit = int(self.model.predict(x)[0])
            return digit, 1.0, None, 1.0

        x = img_28x28.astype(np.float32).reshape(1, -1) / 255.0
        if hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba(x)[0]
            digit = int(np.argmax(probs))
            confidence = float(np.max(probs))
            sorted_probs = np.sort(probs)
            top2_margin = float(sorted_probs[-1] - sorted_probs[-2]) if len(sorted_probs) >= 2 else 1.0
            digit = self._disambiguate_digit(digit, confidence, probs, top2_margin, img_28x28)
            return digit, confidence, probs, top2_margin

        pred = int(self.model.predict(x)[0])
        return pred, 1.0, None, 1.0

    def predict_digit(self, img_28x28: np.ndarray) -> int:
        digit, confidence, probs, top2_margin = self.predict_digit_with_confidence(img_28x28)
        if confidence < CONF_THRESHOLD:
            return 0
        if probs is not None and top2_margin < TOP2_MARGIN_THRESHOLD:
            return 0
        return digit
