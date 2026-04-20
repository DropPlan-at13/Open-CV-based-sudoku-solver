import argparse
import itertools
import os
from pathlib import Path

import cv2
import joblib
import numpy as np
from skimage.feature import hog
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


def load_dataset(root: Path, max_per_class: int | None = None, cache_path: Path | None = None):
    if cache_path is not None and cache_path.exists():
        data = np.load(cache_path)
        return data["x"], data["y"]

    x = []
    y = []
    rng = np.random.default_rng(42)

    for label in range(10):
        label_dir = root / str(label)
        if not label_dir.exists():
            continue

        if max_per_class is not None and max_per_class > 0:
            # Important optimization: avoid listing all files when we only need a cap.
            paths = list(itertools.islice(label_dir.glob("*.png"), max_per_class))
        else:
            paths = list(label_dir.glob("*.png"))

        for img_path in paths:
            img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            img = cv2.resize(img, (28, 28), interpolation=cv2.INTER_AREA)
            x.append(img)
            y.append(label)

    x_arr = np.array(x, dtype=np.uint8)
    y_arr = np.array(y, dtype=np.int32)

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, x=x_arr, y=y_arr)

    return x_arr, y_arr


def augment_digit(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply camera-like augmentation to MNIST digit image (28x28 uint8)."""
    out = img.copy()

    angle = rng.uniform(-10.0, 10.0)
    scale = rng.uniform(0.92, 1.08)
    shift_x = int(rng.integers(-2, 3))
    shift_y = int(rng.integers(-2, 3))

    m = cv2.getRotationMatrix2D((14, 14), angle, scale)
    m[0, 2] += shift_x
    m[1, 2] += shift_y
    out = cv2.warpAffine(out, m, (28, 28), flags=cv2.INTER_LINEAR, borderValue=0)

    if rng.random() < 0.8:
        k = int(rng.choice([3, 5]))
        out = cv2.GaussianBlur(out, (k, k), rng.uniform(0.2, 1.1))

    alpha = rng.uniform(0.75, 1.25)
    beta = rng.uniform(-22, 22)
    out = cv2.convertScaleAbs(out, alpha=alpha, beta=beta)

    noise = rng.normal(0.0, rng.uniform(5.0, 16.0), size=out.shape).astype(np.float32)
    out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    return out


def augment_digit_targeted(img: np.ndarray, label: int, rng: np.random.Generator) -> np.ndarray:
    """Class-targeted hard augmentation for confusion-prone digits."""
    out = augment_digit(img, rng)

    stroke = int(rng.integers(150, 240))
    thin = int(rng.choice([1, 1, 2]))

    if label == 7:
        # Reinforce the top bar and diagonal stroke for 7.
        cv2.line(out, (4, 5), (23, 5), stroke, thin)
        cv2.line(out, (22, 6), (9, 24), int(stroke * 0.9), thin)
    elif label == 1:
        # Keep 1 as a dominant vertical stroke and suppress accidental top-bar look.
        cv2.line(out, (14, 4), (14, 24), stroke, thin)
        out[3:7, 4:24] = (out[3:7, 4:24].astype(np.float32) * 0.72).astype(np.uint8)
    elif label == 5:
        # Reinforce upper hook and middle crossbar for 5.
        cv2.line(out, (5, 5), (22, 5), stroke, thin)
        cv2.line(out, (5, 5), (5, 14), int(stroke * 0.9), thin)
        cv2.line(out, (6, 14), (21, 14), int(stroke * 0.9), thin)
    elif label == 6:
        # Encourage a closed lower loop for 6.
        out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))
        cv2.circle(out, (13, 17), int(rng.integers(5, 7)), int(stroke * 0.85), thin)
    elif label == 9:
        # Encourage a strong upper loop and right-side stem for 9.
        cv2.circle(out, (13, 10), int(rng.integers(5, 7)), int(stroke * 0.9), thin)
        cv2.line(out, (18, 10), (18, 24), int(stroke * 0.85), thin)

    return np.clip(out, 0, 255).astype(np.uint8)


def build_hog_features(images: np.ndarray, n_jobs: int = 1) -> np.ndarray:
    def _hog_one(img):
        return hog(
            img,
            orientations=9,
            pixels_per_cell=(4, 4),
            cells_per_block=(2, 2),
            block_norm="L2-Hys",
            transform_sqrt=True,
            feature_vector=True,
        )

    n_jobs = max(1, int(n_jobs))
    feats = joblib.Parallel(n_jobs=n_jobs, prefer="threads")(joblib.delayed(_hog_one)(img) for img in images)
    return np.asarray(feats, dtype=np.float32)


def train_hog_svm(
    dataset_root: Path,
    model_out: Path,
    augment_factor: int = 1,
    confusion_boost: int = 2,
    calibration_cv: int = 2,
    max_per_class: int | None = None,
    use_calibration: bool = True,
    use_cache: bool = True,
    hog_jobs: int = 1,
):
    train_dir = dataset_root / "train"
    cache_root = dataset_root / ".cache"
    cache_name = f"train_28_m{max_per_class or 0}.npz"
    cache_path = (cache_root / cache_name) if use_cache else None
    x_train, y_train = load_dataset(train_dir, max_per_class=max_per_class, cache_path=cache_path)

    if len(x_train) == 0:
        raise RuntimeError("Dataset is empty or not found. Expected structure: mnist_png/train/0..9")

    rng = np.random.default_rng(42)
    aug_images = [x_train]
    aug_labels = [y_train]

    for _ in range(max(0, augment_factor)):
        transformed = np.array([augment_digit(img, rng) for img in x_train], dtype=np.uint8)
        aug_images.append(transformed)
        aug_labels.append(y_train)

    # Extra targeted augmentation for commonly confused Sudoku digits.
    if confusion_boost > 0:
        hard_digits = {1, 5, 6, 7, 9}
        hard_mask = np.isin(y_train, list(hard_digits))
        hard_images = x_train[hard_mask]
        hard_labels = y_train[hard_mask]
        if len(hard_images) > 0:
            for _ in range(confusion_boost):
                transformed_hard = np.array(
                    [augment_digit_targeted(img, int(lbl), rng) for img, lbl in zip(hard_images, hard_labels)],
                    dtype=np.uint8,
                )
                aug_images.append(transformed_hard)
                aug_labels.append(hard_labels)

    all_images = np.concatenate(aug_images, axis=0)
    all_labels = np.concatenate(aug_labels, axis=0)
    x_hog = build_hog_features(all_images, n_jobs=hog_jobs)

    if use_calibration:
        svm_step = CalibratedClassifierCV(
            estimator=LinearSVC(C=2.6, max_iter=18000, tol=5e-4, dual=False, class_weight="balanced"),
            cv=max(2, int(calibration_cv)),
            method="sigmoid",
        )
    else:
        svm_step = LinearSVC(C=2.6, max_iter=18000, tol=5e-4, dual=False, class_weight="balanced")

    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("svm", svm_step),
        ]
    )
    model.fit(x_hog, all_labels)

    x_hog_train = x_hog[: len(x_train)]
    y_pred = model.predict(x_hog_train)
    acc = accuracy_score(y_train, y_pred)

    cm = confusion_matrix(y_train, y_pred, labels=np.arange(10))
    pair_counts = {
        "1->7": int(cm[1, 7]),
        "7->1": int(cm[7, 1]),
        "5->6": int(cm[5, 6]),
        "6->5": int(cm[6, 5]),
        "9->6": int(cm[9, 6]),
        "6->9": int(cm[6, 9]),
    }

    model_out.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "kind": "hog_svm",
        "input_size": (28, 28),
        "calibrated": bool(use_calibration),
        "model": model,
    }
    joblib.dump(artifact, model_out)

    return acc, pair_counts


def main():
    parser = argparse.ArgumentParser(description="Train robust HOG+SVM digit classifier on mnist_png/train")
    parser.add_argument("--dataset", type=str, default="mnist_png", help="Path to mnist_png root")
    parser.add_argument("--output", type=str, default="ml/knn_mnist.joblib", help="Model output path")
    parser.add_argument("--augment-factor", type=int, default=1, help="Number of augmented variants per training sample")
    parser.add_argument("--confusion-boost", type=int, default=2, help="Extra augmentation rounds for digits 1,5,6,7,9")
    parser.add_argument("--calibration-cv", type=int, default=2, help="Calibration folds (2 is much faster than 3)")
    parser.add_argument("--max-per-class", type=int, default=0, help="If >0, randomly cap train samples per class for faster training")
    parser.add_argument("--no-calibration", action="store_true", help="Disable probability calibration for much faster training")
    parser.add_argument("--no-cache", action="store_true", help="Disable dataset cache file reuse")
    parser.add_argument("--hog-jobs", type=int, default=1, help="Parallel workers for HOG extraction")
    parser.add_argument("--fast", action="store_true", help="Fast iterate mode (lower augmentation and sample cap)")
    parser.add_argument(
        "--accurate",
        action="store_true",
        help="Accuracy mode (more augmentation + calibration; slower but more robust on camera captures)",
    )
    args = parser.parse_args()

    dataset_root = Path(args.dataset)
    out_path = Path(args.output)

    augment_factor = args.augment_factor
    confusion_boost = args.confusion_boost
    calibration_cv = args.calibration_cv
    max_per_class = args.max_per_class if args.max_per_class > 0 else None
    use_calibration = not args.no_calibration
    use_cache = not args.no_cache
    hog_jobs = max(1, int(args.hog_jobs))

    if args.fast:
        # Fast mode keeps confusion focus while minimizing runtime.
        augment_factor = 0
        confusion_boost = min(confusion_boost, 1)
        calibration_cv = 2
        max_per_class = 800
        use_calibration = False
        hog_jobs = 1

    if args.accurate:
        # Accuracy mode favors robustness over speed.
        augment_factor = max(augment_factor, 2)
        confusion_boost = max(confusion_boost, 3)
        calibration_cv = max(calibration_cv, 3)
        use_calibration = True
        if max_per_class is not None and max_per_class < 2000:
            max_per_class = 2000

    if max_per_class is not None and max_per_class < 300:
        print(
            "[WARN] --max-per-class is very low; OCR quality can degrade significantly. "
            "Use >=2000 or omit the flag for best accuracy."
        )

    acc, pair_counts = train_hog_svm(
        dataset_root,
        out_path,
        augment_factor=augment_factor,
        confusion_boost=confusion_boost,
        calibration_cv=calibration_cv,
        max_per_class=max_per_class,
        use_calibration=use_calibration,
        use_cache=use_cache,
        hog_jobs=hog_jobs,
    )
    print(f"Model saved to {out_path}")
    print(f"Train accuracy (original train split): {acc * 100:.2f}%")
    print("Confusion-pair counts on train split:")
    print(
        " ".join(
            [
                f"1->7={pair_counts['1->7']}",
                f"7->1={pair_counts['7->1']}",
                f"5->6={pair_counts['5->6']}",
                f"6->5={pair_counts['6->5']}",
                f"9->6={pair_counts['9->6']}",
                f"6->9={pair_counts['6->9']}",
            ]
        )
    )


if __name__ == "__main__":
    main()
