# EEG-Based Human Emotion Detection System

This is the project I worked on during my Data Analyst Internship at Qmansys Infosolutions LLP. The goal was to build a machine learning system that can read internal brain activity (EEG signals) and classify human emotions into Positive, Negative, or Neutral states, instead of relying on external things like facial expressions.

## What I Did in This Project
* **Data Cleaning:** Cleaned raw EEG data by applying FIR (band-pass) filters and normalization to remove baseline noise, eye blinks, and muscle movements.
* **Feature Extraction:** Extracted statistical features like mean, variance, and standard deviation across different brain wave frequencies (Delta, Theta, Alpha, Beta, Gamma).
* **Model Building:** Instead of relying on just one algorithm, I built an Ensemble Model combining SVM and Random Forest using a voting strategy.
* **Results:** The standalone SVM model gave 85% accuracy and Random Forest gave 88%. Combining them into an ensemble boosted the accuracy to **91%**.

## Repository Structure
* `eeg_final.ipynb` - My main notebook with all the data cleaning, feature extraction, and training code.
* `model_Deployment.py` - Python script to run and test the model setup.
* `xgboost_model.pkl` - The final trained weights of the model.
* `code_to_clean.py` - Clean helper script used for signal processing.
* `requirements.txt` - All libraries needed to run this project (Pandas, NumPy, Scikit-learn, etc.).
* `real_world_test.csv` - A small sample slice of data used to verify model predictions.

## Tech Stack Used
* Python
* Scikit-learn, NumPy, Pandas, Matplotlib
* Jupyter Notebook

---
*Note: This repository represents the core technical work and modeling done during my internship stint from July 2025 to October 2025.*
