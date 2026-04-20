import cv2
import numpy as np

from utils.image_utils import four_point_transform


def _auto_canny(image: np.ndarray, sigma: float = 0.33) -> np.ndarray:
    med = float(np.median(image))
    low = int(max(0, (1.0 - sigma) * med))
    high = int(min(255, (1.0 + sigma) * med))
    return cv2.Canny(image, low, high)


def find_sudoku_grid(screen_bgr: np.ndarray):
    """Detect the most prominent square-like contour in the phone screen region."""
    gray = cv2.cvtColor(screen_bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    norm = clahe.apply(gray)
    blur = cv2.GaussianBlur(norm, (5, 5), 0)

    edges = _auto_canny(blur)
    edge_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, edge_kernel, iterations=1)

    th = cv2.adaptiveThreshold(
        blur,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        11,
        2,
    )

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel, iterations=2)
    combined = cv2.bitwise_or(th, edges)

    contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return None, None, combined

    screen_area = screen_bgr.shape[0] * screen_bgr.shape[1]
    best = None
    best_score = -1.0

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 0.10 * screen_area:
            continue

        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue

        x, y, w, h = cv2.boundingRect(approx)
        aspect = w / float(h)
        if not (0.7 <= aspect <= 1.3):
            continue

        # Combined score favors larger and more square-like contours.
        score = area * (1.0 - abs(1.0 - aspect))
        if score > best_score:
            best_score = score
            best = approx.reshape(4, 2)

    if best is None:
        return None, None, combined

    warped, m = four_point_transform(screen_bgr, best, size=450)
    return best, (warped, m), combined
