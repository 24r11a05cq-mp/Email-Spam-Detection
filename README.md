# Student Project: Email Spam Filter Classifier

## Overview
This project implements a Machine Learning pipeline in Python to classify emails into two categories: **Spam** (unsolicited commercial emails) or **Ham** (legitimate/regular emails). 

It is designed as a student project showcasing data generation, cleaning, preprocessing, model training, evaluation, and visualization.

---

## Project Structure
- `dataset_generator.py`: Generates the synthetic email dataset with missing values.
- `spam_filter.py`: The main Machine Learning pipeline containing preprocessing, training, evaluation, and sample testing.
- `email_dataset.csv`: The generated CSV dataset (created by running `dataset_generator.py`).
- `model_metrics_comparison.png`: Bar chart comparing the performance metrics (Accuracy, Precision, Recall) of all 5 classifiers.
- `best_model_confusion_matrix.png`: Confusion matrix plot for the best-performing model.

---

## Machine Learning Pipeline Steps

### 1. Synthetic Data Generation
We generated a balanced dataset of 400 emails (200 Spam and 200 Ham) using common spam triggers (e.g., "urgent", "won lottery", "free gift card") and typical ham text (e.g., meeting updates, lunch plans, project reviews).
- To simulate real-world data cleaning challenges, **8% of the values** in the `email_text` column were randomly set to missing (`NaN`).

### 2. Exploratory Data Analysis (EDA)
Upon loading, the script prints summary statistics about the class counts and displays the proportion of spam vs. ham.

### 3. Data Cleaning (Handling Missing Values)
Rows containing missing values in the text field are detected and handled by dropping them from the dataset, leaving 368 clean records for training and testing.

### 4. Text Preprocessing
Raw email strings are cleaned before vectorization:
- Converted entirely to lowercase.
- Stripped of special characters and punctuation using regular expressions (`re.sub`).
- Normalized to remove duplicate whitespaces.

### 5. Train-Test Split
The dataset is split using a stratified 80/20 train-test split:
- **Training samples:** 294
- **Testing samples:** 74

### 6. Text Vectorization (Feature Extraction)
We used `CountVectorizer` (with English stop words removed) to convert the text documents into a matrix of token counts (Bag of Words representation), resulting in a vocabulary of 297 unique terms.

### 7. Model Training & Evaluation
We trained and compared 5 distinct classification models:
1. **Naive Bayes** (MultinomialNB)
2. **Logistic Regression**
3. **Decision Tree Classifier**
4. **Random Forest Classifier**
5. **Support Vector Machine (SVM)** (Linear Kernel)

Each model is evaluated on the test set using:
- **Accuracy:** Proportion of correctly predicted emails.
- **Precision:** Of all predicted spam emails, how many were actually spam?
- **Recall:** Of all actual spam emails, how many were correctly detected?

---

## Results Summary

Due to the distinct structural patterns of the synthetic dataset, all models achieved perfect scores on the test partition:

| Model | Accuracy | Precision | Recall |
| :--- | :---: | :---: | :---: |
| Naive Bayes | 1.0000 | 1.0000 | 1.0000 |
| Logistic Regression | 1.0000 | 1.0000 | 1.0000 |
| Decision Tree | 1.0000 | 1.0000 | 1.0000 |
| Random Forest | 1.0000 | 1.0000 | 1.0000 |
| SVM (Linear) | 1.0000 | 1.0000 | 1.0000 |

*Note: In real-world projects with noisier data, performance scores will typically be lower and vary between models.*

---

## How to Setup and Run

### 1. Install Dependencies
Make sure you have Python and the required libraries installed:
```bash
pip install pandas numpy scikit-learn matplotlib
```

### 2. Generate the Dataset
Create the CSV dataset by running the generator script:
```bash
python dataset_generator.py
```

### 3. Run the ML Pipeline
Train and evaluate the models, save the comparison plots, and run sample predictions:
```bash
python spam_filter.py
```

The plots `model_metrics_comparison.png` and `best_model_confusion_matrix.png` will be saved directly in the project directory.
