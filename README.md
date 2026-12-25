# Indian Cricket Team Member Face Identification

A Python computer vision and machine learning web application built with **Streamlit**, **MTCNN**, **FaceNet (`InceptionResnetV1`)**, and **Scikit-learn SVM** to identify 10 Indian Cricket Team players from uploaded photos.

## Supported Players

1. Virat Kohli
2. Rohit Sharma
3. Jasprit Bumrah
4. Hardik Pandya
5. Ravindra Jadeja
6. Rishabh Pant
7. KL Rahul
8. Shubman Gill
9. Mohammed Siraj
10. Suryakumar Yadav

## How It Works

1. **Face Detection (MTCNN):** Detects and aligns faces from uploaded `JPG`, `JPEG`, or `PNG` photos, handling no-face and multi-face images cleanly.
2. **Feature Extraction (FaceNet):** Uses `InceptionResnetV1` pretrained on `VGGFace2` (CPU) to convert each aligned face into an L2-normalized 512-dimensional embedding.
3. **Classification (SVM):** Uses a trained linear Scikit-learn `SVC` classifier to predict the player and probability confidence score, returning **Unknown** when confidence is below the selected threshold.

## Project Structure

```text
Indian-Cricket-Face-ID/
├── app.py                     # Streamlit web application
├── face_utils.py              # MTCNN face detection & FaceNet embedding utilities
├── train_model.py             # Training & evaluation pipeline
├── dataset_check.py           # Local dataset validation helper
├── requirements.txt           # Python dependencies (CPU & Streamlit Cloud compatible)
├── models/
│   ├── face_svm_model.joblib  # Trained SVM classifier + LabelEncoder bundle
│   ├── training_metrics.json  # Saved evaluation metrics from training
│   └── confusion_matrix.png   # Saved confusion matrix plot
├── assets/                    # Static assets
├── .gitignore                 # Excludes venv, datasets, caches, and temp files
└── README.md
```

## Model Evaluation Summary

Evaluated on a stratified 80:20 split (`182` training / `46` test single-face images from `228` valid images across `250` dataset photos):
- **Accuracy:** `100.00%` (`46 / 46` correct)
- **Weighted Precision / Recall / F1-Score:** `1.0000`
- Final model retrained on all `228` valid single-face embeddings and saved to `models/face_svm_model.joblib`.

## Run Locally (Windows)

```cmd
python -m venv venv
venv\Scripts\activate
python -m pip install -r requirements.txt
streamlit run app.py
```

*(To retrain the model after adding local photos under `dataset/`, run `python train_model.py`.)*

## Deploy on Streamlit Community Cloud

1. Push the repository to GitHub (make sure `models/` is included and `dataset/`, `raw_dataset/`, and `venv/` remain ignored by `.gitignore`).
2. In Streamlit Community Cloud, create a new app pointing to your GitHub repository with main file path `app.py` and Python `3.11`.
3. Note: On first startup, `facenet-pytorch` downloads the pretrained `VGGFace2` weights (~107 MB) into cache before caching the model with `@st.cache_resource`.
