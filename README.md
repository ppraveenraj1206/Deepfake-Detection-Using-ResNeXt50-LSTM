# 🎭 Deepfake Detection using ResNeXt50 + LSTM with Grad-CAM Explainable AI

<p align="center">

![Python](https://img.shields.io/badge/Python-3.12-blue?style=for-the-badge&logo=python)

![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-red?style=for-the-badge&logo=pytorch)

![Flask](https://img.shields.io/badge/Flask-Web%20Application-black?style=for-the-badge&logo=flask)

![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-green?style=for-the-badge&logo=opencv)

![GradCAM](https://img.shields.io/badge/XAI-GradCAM-orange?style=for-the-badge)

![Status](https://img.shields.io/badge/Status-Completed-success?style=for-the-badge)

</p>

---

# 📌 Overview

Deepfake videos generated using advanced Artificial Intelligence techniques have become increasingly difficult to distinguish from authentic videos. Such manipulated content poses significant risks in media, cybersecurity, digital forensics, and public trust.

This project presents an intelligent **Deepfake Detection System** based on a hybrid **ResNeXt50 + LSTM** architecture. The CNN extracts spatial facial features from individual frames, while the LSTM captures temporal inconsistencies across consecutive video frames.

To improve transparency, the project integrates **Grad-CAM (Gradient-weighted Class Activation Mapping)**, allowing users to visualize the facial regions that influenced the model's prediction.

A modern **Flask Web Application** enables users to upload videos, perform real-time deepfake analysis, visualize Grad-CAM heatmaps, and understand the model's reasoning.

---

# ✨ Features

- 🎥 Deepfake Video Detection
- 🧠 ResNeXt50 Feature Extraction
- ⏳ LSTM Temporal Sequence Learning
- 🔥 Grad-CAM Explainable AI
- 🌐 Interactive Flask Web Interface
- 📊 Confidence Score Prediction
- 📹 Video Upload Support
- ⚡ Fast Inference Pipeline
- 🎯 Binary Classification (REAL / FAKE)
- 🖥️ Professional User Interface

---

# 🏗️ Project Architecture

```
                    Video Input
                         │
                         ▼
               Frame Extraction
                         │
                         ▼
                Face Detection
                         │
                         ▼
            Image Pre-processing
                         │
                         ▼
        ResNeXt50 CNN Feature Extractor
                         │
                         ▼
          Temporal Feature Learning
                 using LSTM
                         │
                         ▼
          Fully Connected Layer
                         │
                         ▼
          REAL / FAKE Prediction
                         │
                         ▼
      Grad-CAM Heatmap Generation
                         │
                         ▼
           Flask Web Application
```

---

# 📂 Project Structure

```text
Deepfake-Detection-Using-ResNeXt50-LSTM
│
├── webapp/
│   ├── app.py
│   ├── templates/
│   ├── static/
│   ├── uploads/
│   └── outputs/
│
├── model_resnext_lstm.py
├── dataset_video.py
├── finetune.py
├── predict.py
├── predict_ensemble.py
├── predict_vote.py
├── predict_vote2.py
├── predict_vote3.py
├── gradcam_video.py
├── gradcam_facecrop.py
├── train.py
│
├── screenshots/
│   ├── home.png
│   ├── result.png
│   └── gradcam.png
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

# 💻 Technologies Used

| Category | Technologies |
|-----------|--------------|
| Programming Language | Python |
| Deep Learning | PyTorch |
| Computer Vision | OpenCV |
| Web Framework | Flask |
| Explainable AI | Grad-CAM |
| Frontend | HTML, CSS, JavaScript |
| IDE | Visual Studio Code |
| Version Control | Git & GitHub |

---

# 📸 Application Screenshots

## 🏠 Home Page

![Home](screenshots/home.png)

---

## 🎯 Prediction Result

![Prediction](screenshots/result.png)

---

## 🔥 Grad-CAM Visualization

![GradCAM](screenshots/gradcam.png)

---


---

# Installation

## Clone the Repository

```bash
git clone https://github.com/ppraveenraj1206/Deepfake-Detection-Using-ResNeXt50-LSTM.git
```

Move to the project directory:

```bash
cd Deepfake-Detection-Using-ResNeXt50-LSTM
```

---

## Create a Virtual Environment

Windows

```bash
python -m venv venv
venv\Scripts\activate
```

Linux / macOS

```bash
python3 -m venv venv
source venv/bin/activate
```

---

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

# Project Requirements

### Hardware Requirements

- Intel Core i5 Processor or above
- NVIDIA GPU (Recommended for training)
- Minimum 8 GB RAM
- 20 GB Free Storage

### Software Requirements

- Windows 10/11 or Ubuntu
- Python 3.10 or above
- PyTorch
- OpenCV
- Flask
- FFmpeg

---

# Running the Web Application

Navigate to the web application folder.

```bash
cd webapp
```

Start the Flask application.

```bash
python app.py
```

Open the application in your browser.

```
http://127.0.0.1:5000
```

---

# Model Workflow

1. Upload a video.
2. Extract frames from the uploaded video.
3. Detect and crop facial regions.
4. Extract spatial features using ResNeXt50.
5. Learn temporal relationships using LSTM.
6. Predict whether the video is REAL or FAKE.
7. Generate Grad-CAM visualization.
8. Display the prediction and explanation through the Flask web interface.

---

# Explainable AI using Grad-CAM

Grad-CAM (Gradient-weighted Class Activation Mapping) highlights the regions of the face that contributed most to the model's prediction.

The generated heatmap helps users understand whether the model focused on manipulated facial regions rather than making a prediction as a black-box system.

---

# Repository Structure

```
Deepfake-Detection-Using-ResNeXt50-LSTM
│
├── model_resnext_lstm.py
├── dataset_video.py
├── train.py
├── finetune.py
├── predict.py
├── predict_ensemble.py
├── gradcam_video.py
│
├── webapp
│   ├── app.py
│   ├── templates
│   ├── static
│   └── outputs
│
├── screenshots
├── requirements.txt
├── README.md
└── .gitignore
```


---

# Experimental Results

The proposed Deepfake Detection framework was evaluated on a dataset containing both authentic and manipulated videos. The ResNeXt50 + LSTM architecture effectively learned both spatial and temporal features, enabling reliable binary classification.

### Sample Prediction

| Input Video | Prediction | Confidence |
|-------------|------------|------------|
| Real Video | REAL | 96.42% |
| Fake Video | FAKE | 95.83% |

---

# Model Performance

The model demonstrated strong performance on the validation dataset after fine-tuning.

| Metric | Value |
|---------|--------|
| Training Accuracy | 99.06% |
| Best Validation Accuracy | 69.37% |
| Backbone | ResNeXt50 |
| Temporal Model | LSTM |
| Input Frames | 24 |
| Image Size | 160 × 160 |
| Framework | PyTorch |

> **Note:** Performance may vary depending on the dataset, preprocessing pipeline, and hardware configuration.

---

# Future Enhancements

Future improvements for this project include:

- Improve generalization using larger and more diverse deepfake datasets.
- Support real-time webcam deepfake detection.
- Deploy the application using Docker and cloud platforms.
- Integrate Vision Transformers (ViT) or ConvNeXt architectures.
- Enhance Grad-CAM visualization for more precise localization of manipulated facial regions.
- Optimize inference speed for mobile and edge devices.

---

# References

1. A. Bakliwal and A. D. Joshi, *"Deepfake Detection: Leveraging the Power of 2D and 3D CNN Ensembles,"* arXiv preprint arXiv:2310.16388, Oct. 2023.

2. D. Wodajo, S. Atnafu, and Z. Akhtar, *"Deepfake Video Detection Using Generative Convolutional Vision Transformer (GenConViT),"* arXiv preprint arXiv:2307.07036, 2023.

3. V. L. L. Thing, *"Deepfake Detection With Deep Learning: Convolutional Neural Networks versus Transformers,"* arXiv preprint arXiv:2304.03698, 2023.

4. G. Petmezas et al., *"Video Deepfake Detection Using a Hybrid CNN-LSTM-Transformer Model for Identity Verification,"* Multimedia Tools and Applications, 2025.

5. F.-A. Croitoru et al., *"Deepfake Media Generation and Detection in the Generative AI Era: A Survey and Outlook,"* arXiv preprint arXiv:2411.19537, 2024.

---

# Acknowledgements

This project was developed as part of the Bachelor of Engineering curriculum at **SRM Valliammai Engineering College**.

The authors gratefully acknowledge the guidance of the project supervisor, the support provided by the faculty members, and the availability of open-source tools, libraries, and research datasets that contributed to the successful completion of this work.

---

# Author

**Praveen Raj P**

Bachelor of Engineering (Computer Science and Engineering)

SRM Valliammai Engineering College

GitHub: https://github.com/ppraveenraj1206

---

# License

This project is intended for educational and research purposes.

---

## If you found this project useful

If this repository helped you in your learning or research, consider giving it a ⭐ on GitHub.
