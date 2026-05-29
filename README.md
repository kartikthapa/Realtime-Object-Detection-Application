# 🎯 Real-Time Object Detection App

A YOLOv8-powered object detection web app built with Python, OpenCV, and Streamlit.
Detects 80+ object classes in images and videos with an interactive UI and adjustable confidence thresholds.

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square&logo=python)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-purple?style=flat-square)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35-red?style=flat-square&logo=streamlit)
![OpenCV](https://img.shields.io/badge/OpenCV-4.9-green?style=flat-square&logo=opencv)

---

## 📸 Demo

> Upload an image and get instant bounding boxes, class labels, and confidence scores.

<!-- Replace this line with your GIF after recording -->

![Demo GIF](assets/demo.gif)

---

## ✨ Features

- 📷 **Image detection** — upload any JPG/PNG, get annotated results instantly
- 🎬 **Video detection** — frame-by-frame detection with live FPS counter
- 📹 **Webcam mode** — real-time detection via OpenCV window (local only)
- 🎛️ **Confidence threshold** — adjustable slider to tune sensitivity
- 🔍 **Class filter** — show only the object classes you care about
- 📊 **Detection summary** — per-class counts and full detection table
- ⬇️ **Download output** — save annotated images directly from the UI

---

## 🛠️ Tech Stack

| Tool                                                               | Purpose                       |
| ------------------------------------------------------------------ | ----------------------------- |
| [YOLOv8 (Ultralytics)](https://github.com/ultralytics/ultralytics) | Object detection model        |
| [OpenCV](https://opencv.org/)                                      | Frame processing & annotation |
| [Streamlit](https://streamlit.io/)                                 | Web interface                 |
| Python 3.10+                                                       | Core language                 |

---

## 🚀 Run Locally

**1. Clone the repo**

```bash
git clone https://github.com/YOUR_USERNAME/object-detection-app.git
cd object-detection-app
```

**2. Install dependencies**

```bash
pip install -r requirements.txt
```

**3. Run the app**

```bash
python -m streamlit run app.py
```

**4. Test with sample image**

```bash
curl -L https://ultralytics.com/images/bus.jpg -o assets/sample.jpg
python detector.py assets/sample.jpg
```

---

## 📁 Project Structure

```
object-detection-app/
├── app.py              # Streamlit UI — all three modes
├── detector.py         # YOLOv8 inference logic
├── utils.py            # Helpers: FPS, converters, annotation
├── requirements.txt    # Dependencies
├── assets/
│   └── sample.jpg      # Test image
└── README.md
```

---

## 🧠 How It Works

1. Image is uploaded via Streamlit and converted to a BGR numpy array
2. YOLOv8n runs inference and returns bounding boxes, class IDs, and confidence scores
3. OpenCV draws annotated boxes on a copy of the image
4. Result is converted back to RGB and displayed in Streamlit

---

## 📌 Notes

- Webcam mode only works locally — not on Streamlit Cloud
- Model (`yolov8n.pt`) downloads automatically on first run (~6MB)
- For better accuracy, swap `yolov8n.pt` → `yolov8s.pt` in `detector.py`

---

## 👤 Author

**Kartik Thapa**  
[LinkedIn](https://linkedin.com/in/kartik-thapa) · [GitHub](https://github.com/kartikthapa)
