# Deepfake Detector — FaceForensics

A production-grade deepfake detection system built with EfficientNet-B4, 
Grad-CAM explainability, Flask backend and React frontend.

![Python](https://img.shields.io/badge/Python-3.10-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.2.2-orange)
![AUC](https://img.shields.io/badge/Val%20AUC-0.9823-green)
![Accuracy](https://img.shields.io/badge/Accuracy-93.18%25-green)

---

## What it does

Upload any face image and the system will:
- Detect whether the face is **real or AI-generated**
- Show a **confidence score** (0–100%)
- Generate a **Grad-CAM heatmap** highlighting suspicious facial regions
- Explain *why* the model made its decision (Explainable AI)

---

## Results

| Metric | Value |
|---|---|
| Validation AUC | 0.9823 |
| Validation Accuracy | 93.18% |
| Dataset | 140,000 images (real + fake) |
| Model | EfficientNet-B4 (pretrained + fine-tuned) |

---

## Tech Stack

| Layer | Technology |
|---|---|
| Deep Learning | PyTorch, EfficientNet-B4 |
| Face Detection | MTCNN (facenet-pytorch) |
| Explainability | Grad-CAM (pytorch-grad-cam) |
| Backend | Flask, Flask-CORS |
| Frontend | React 18, Vite, TailwindCSS |
| Containerisation | Docker, Docker Compose |

---

## Project Structure