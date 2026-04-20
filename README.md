# Real-Time Sudoku Recognition and Solver

<p align="center">
	<img src="https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge" />
	<img src="https://img.shields.io/badge/OpenCV-vision-ff6f00?style=for-the-badge" />
	<img src="https://img.shields.io/badge/Status-active-success?style=for-the-badge" />
</p>

<p align="center">
	A real-time Sudoku OCR + solver built for webcam capture, live board detection, digit recognition, and on-screen solution overlay. 🎯
</p>

## ✨ What It Does

- Detects a Sudoku board from a live camera feed
- Warps the board into a clean top-down view
- Recognizes digits with a HOG + SVM model trained on <code>mnist_png/train</code>
- Solves the puzzle with a deterministic backtracking solver
- Draws the solved digits back onto the original frame

## 🧠 How It Works

1. Capture a frame from the webcam
2. Find the screen and Sudoku board contours
3. Perspective-warp the board into a flat grid
4. Preprocess the image for OCR
5. Split the board into 9x9 cells
6. Predict digits and build the Sudoku matrix
7. Solve the puzzle
8. Overlay the solution back on the camera view

## 🗂️ Project Layout

- [main.py](main.py) - real-time pipeline entry point
- [vision/](vision/) - screen detection, grid extraction, preprocessing, and cell splitting
- [ml/train_model.py](ml/train_model.py) - trains the digit classifier
- [ml/predict.py](ml/predict.py) - loads the model and predicts digits
- [solver/sudoku_solver.py](solver/sudoku_solver.py) - Sudoku backtracking solver
- [tests/](tests/) - solver tests and validation helpers

## 🚀 Quick Start

### 1) Create and activate a virtual environment

```powershell
python -m venv .venv
.venv\Scripts\activate
```

### 2) Install dependencies

```powershell
pip install -r requirements.txt
```

### 3) Train the digit model

```powershell
python -m ml.train_model --dataset mnist_png --output ml/knn_mnist.joblib --augment-factor 1 --confusion-boost 1
```

### 4) Run the app

```powershell
python main.py
```

## 🎥 Live Controls

- `y` - capture and freeze the current frame
- `r` - return to live mode
- `q` - quit

## 🔎 Debug Windows

- `predicted_grid` - reconstructed 9x9 OCR grid
- `binary_grid` - thresholded board used for cell recognition
- `threshold` - adaptive threshold view of the warped board
- `sudoku_warp` - perspective-corrected Sudoku board

## ⚙️ Training Notes

The model is trained offline and then reused at runtime.

- Training uses the `mnist_png/train` split only
- Augmentation helps the model handle camera blur, small rotations, and lighting variation
- Runtime OCR only loads `ml/knn_mnist.joblib` and performs inference

## 🧩 Repository Structure

```text
main.py
ml/
	train_model.py
	predict.py
solver/
	sudoku_solver.py
vision/
tests/
mnist_png/
```

## ✅ Validation

Run the test suite:

```powershell
pytest -q
```

## 💡 Tips

- Keep the board centered and well lit for better OCR
- A steady camera improves prediction consistency
- If OCR looks off, recapture the board after a brief pause

## 📌 Notes

- The solver is deterministic and backtracking-based
- OCR quality depends on the input image and board clarity
- Debug windows are useful for tuning thresholding and digit recognition

## 🖼️ Screenshots

If you are browsing this repo in VS Code or GitHub, add a few images here later to show:

- live camera capture
- thresholded board view
- predicted grid window
- final solved overlay on the original frame

## 🛠️ Troubleshooting

- If the model file is missing, train it first with `ml/train_model.py`
- If the board is not detected, move the phone closer to the camera and increase lighting
- If digits look wrong, recapture the board when the camera is steadier
- If solving fails, check the `predicted_grid` window to see whether OCR misread a few cells

## 🚧 Future Ideas

- Add a nicer UI overlay for the solved board
- Save captured frames and solved results to disk
- Add a confidence heatmap for OCR predictions
- Improve detection for tilted or partially occluded boards
- Package the app with a one-command launcher script

## 🙌 Credits

- Built with Python, OpenCV, NumPy, and scikit-learn
- Inspired by the challenge of making Sudoku OCR work reliably in real-time

