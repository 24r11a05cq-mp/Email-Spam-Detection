"""
Email Spam Filter Project
-------------------------
A student-level Machine Learning project to classify emails as Spam or Ham (Legitimate).
Implements text preprocessing, vectorization, and compares 5 different ML models.

Requirements: pandas, scikit-learn, matplotlib, numpy
"""

import os
import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, ConfusionMatrixDisplay

def main():
    print("=" * 60)
    print("          EMAIL SPAM DETECTOR - STUDENT PROJECT          ")
    print("=" * 60)

    # ----------------------------------------------------
    # Step 1 & 2: Load the dataset
    # ----------------------------------------------------
    dataset_file = "email_dataset.csv"
    if not os.path.exists(dataset_file):
        print(f"Error: {dataset_file} not found. Please run dataset_generator.py first.")
        return

    print(f"\n[1] Loading dataset '{dataset_file}'...")
    df = pd.read_csv(dataset_file)
    print("Dataset loaded successfully.")

    # ----------------------------------------------------
    # Step 3: Exploratory Data Analysis (EDA)
    # ----------------------------------------------------
    print("\n[2] Exploratory Data Analysis (EDA):")
    total_emails = len(df)
    spam_count = df['is_spam'].sum()
    ham_count = total_emails - spam_count
    
    print(f"  - Total emails in dataset: {total_emails}")
    print(f"  - Spam emails (class 1): {spam_count} ({spam_count/total_emails*100:.1f}%)")
    print(f"  - Legitimate emails (class 0): {ham_count} ({ham_count/total_emails*100:.1f}%)")

    # ----------------------------------------------------
    # Step 5: Handle Missing Values
    # ----------------------------------------------------
    print("\n[3] Handling missing values:")
    missing_count = df['email_text'].isnull().sum()
    print(f"  - Number of missing values found in 'email_text': {missing_count}")
    
    if missing_count > 0:
        print("  - Action: Dropping rows with missing 'email_text'...")
        df = df.dropna(subset=['email_text']).reset_index(drop=True)
        print(f"  - Cleaned dataset size: {len(df)} rows")
    else:
        print("  - No missing values found.")

    # ----------------------------------------------------
    # Step 4: Text Preprocessing
    # ----------------------------------------------------
    print("\n[4] Text Preprocessing:")
    
    def preprocess_text(text):
        # Handle cases where input is not a string (just in case)
        if not isinstance(text, str):
            return ""
        # 1. Convert to lowercase
        text = text.lower()
        # 2. Remove special characters and punctuation (keep letters, numbers, and basic spacing)
        text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
        # 3. Normalize whitespace (remove double spaces, newlines, etc.)
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    # Print a preprocessing sample to demonstrate the process
    sample_idx = 0
    original_sample = df.loc[sample_idx, 'email_text']
    cleaned_sample = preprocess_text(original_sample)
    
    print("  - Preprocessing sample:")
    print("    * BEFORE:")
    print("      " + original_sample.replace('\n', ' // ')[:120] + "...")
    print("    * AFTER:")
    print("      " + cleaned_sample[:120] + "...")

    # Apply preprocessing to the whole dataset
    df['cleaned_text'] = df['email_text'].apply(preprocess_text)
    print("  - Preprocessing complete for all records.")

    # ----------------------------------------------------
    # Step 6: Split Data into Train/Test (80/20)
    # ----------------------------------------------------
    print("\n[5] Splitting dataset (80% Train / 20% Test):")
    X = df['cleaned_text']
    y = df['is_spam']
    
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    
    print(f"  - Training samples: {len(X_train_raw)}")
    print(f"  - Testing samples: {len(X_test_raw)}")

    # ----------------------------------------------------
    # Step 4 (cont.): CountVectorizer (Text to Numbers)
    # ----------------------------------------------------
    print("\n[6] Vectorizing text with CountVectorizer:")
    vectorizer = CountVectorizer(stop_words='english')
    X_train = vectorizer.fit_transform(X_train_raw)
    X_test = vectorizer.transform(X_test_raw)
    
    print(f"  - Vocabulary size (unique words): {len(vectorizer.vocabulary_)}")
    print(f"  - Train feature matrix shape: {X_train.shape}")
    print(f"  - Test feature matrix shape: {X_test.shape}")

    # ----------------------------------------------------
    # Step 7: Train and test 5 models
    # ----------------------------------------------------
    print("\n[7] Training and evaluating 5 models:")
    
    models = {
        "Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(random_state=42),
        "Support Vector Machine": SVC(kernel='linear', random_state=42)
    }
    
    results = {}
    
    for name, model in models.items():
        # Train model
        model.fit(X_train, y_train)
        # Predict on test data
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        
        results[name] = {
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "Model_Object": model
        }
        
        print(f"  * {name}:")
        print(f"    - Accuracy:  {acc:.4f}")
        print(f"    - Precision: {prec:.4f}")
        print(f"    - Recall:    {rec:.4f}")

    # ----------------------------------------------------
    # Step 9: Create a bar chart comparing all 5 models
    # ----------------------------------------------------
    print("\n[8] Generating model comparison bar chart...")
    
    # Structure the data for plotting
    model_names = list(results.keys())
    accuracies = [results[m]["Accuracy"] for m in model_names]
    precisions = [results[m]["Precision"] for m in model_names]
    recalls = [results[m]["Recall"] for m in model_names]
    
    x = np.arange(len(model_names))
    width = 0.25
    
    # Modern professional colors
    colors = {
        'Accuracy': '#4A90E2',   # Sleek Blue
        'Precision': '#50E3C2',  # Modern Mint/Teal
        'Recall': '#F5A623'      # Bright Coral/Orange
    }
    
    fig, ax = plt.subplots(figsize=(10, 6), dpi=150)
    
    rects1 = ax.bar(x - width, accuracies, width, label='Accuracy', color=colors['Accuracy'], edgecolor='grey', linewidth=0.5)
    rects2 = ax.bar(x, precisions, width, label='Precision', color=colors['Precision'], edgecolor='grey', linewidth=0.5)
    rects3 = ax.bar(x + width, recalls, width, label='Recall', color=colors['Recall'], edgecolor='grey', linewidth=0.5)
    
    # Design Polish
    ax.set_ylabel('Scores', fontsize=12, fontweight='bold', labelpad=10)
    ax.set_title('Performance Comparison of 5 Machine Learning Models', fontsize=14, fontweight='bold', pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, fontsize=10, fontweight='bold')
    ax.set_ylim(0, 1.1)
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    ax.legend(loc='lower right', frameon=True, shadow=True)
    
    # Attach a text label above each bar in rects, displaying its height.
    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height:.2f}',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),  # 3 points vertical offset
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=8)
            
    autolabel(rects1)
    autolabel(rects2)
    autolabel(rects3)
    
    plt.tight_layout()
    comparison_chart_name = "model_metrics_comparison.png"
    plt.savefig(comparison_chart_name)
    plt.close()
    print(f"  - Saved bar chart to: {comparison_chart_name}")

    # ----------------------------------------------------
    # Step 10: Show confusion matrix for the best model
    # ----------------------------------------------------
    # Let's find the best model based on accuracy
    best_model_name = max(results, key=lambda k: results[k]["Accuracy"])
    best_model_info = results[best_model_name]
    best_model = best_model_info["Model_Object"]
    
    print(f"\n[9] Best model selected: {best_model_name} (Accuracy: {best_model_info['Accuracy']:.4f})")
    print(f"    Generating confusion matrix for {best_model_name}...")
    
    y_pred_best = best_model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred_best)
    
    # Custom beautiful styling for the Confusion Matrix
    fig, ax = plt.subplots(figsize=(6, 5), dpi=150)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Ham', 'Spam'])
    # Use a nice blue/purple sequential colormap
    disp.plot(cmap=plt.cm.Blues, ax=ax, colorbar=False)
    
    ax.set_title(f'Confusion Matrix\n(Best Model: {best_model_name})', fontsize=12, fontweight='bold', pad=10)
    plt.tight_layout()
    confusion_matrix_name = "best_model_confusion_matrix.png"
    plt.savefig(confusion_matrix_name)
    plt.close()
    print(f"  - Saved confusion matrix to: {confusion_matrix_name}")

    # ----------------------------------------------------
    # Step 11: Test on 3 sample emails
    # ----------------------------------------------------
    print("\n[10] Testing best model on 3 custom sample emails:")
    
    sample_emails = [
        "Hey! Are you free for lunch today? Let me know if you want to grab pizza around noon.",
        "URGENT: Click here to claim your free $500 Amazon gift card immediately! No cost to join, limited offer!",
        "Hi moses, could you please review the attached team notes and send your feedback before the meeting tomorrow?"
    ]
    
    # Preprocess samples
    cleaned_samples = [preprocess_text(email) for email in sample_emails]
    # Transform samples to numeric representation
    vectorized_samples = vectorizer.transform(cleaned_samples)
    # Predict using the best model
    predictions = best_model.predict(vectorized_samples)
    # Get probability/decision scores if available
    probabilities = None
    if hasattr(best_model, "predict_proba"):
        probabilities = best_model.predict_proba(vectorized_samples)
    elif hasattr(best_model, "decision_function"):
        probabilities = best_model.decision_function(vectorized_samples)
    
    for i, email in enumerate(sample_emails):
        pred_label = "SPAM" if predictions[i] == 1 else "HAM (Legitimate)"
        print(f"  * Sample {i+1}:")
        print(f"    - Content: \"{email}\"")
        print(f"    - Preprocessed: \"{cleaned_samples[i]}\"")
        print(f"    - Prediction: {pred_label}")
        if probabilities is not None:
            if hasattr(best_model, "predict_proba"):
                spam_prob = probabilities[i][1] * 100
                print(f"      Confidence/Probability of Spam: {spam_prob:.1f}%")
            else:
                decision_val = probabilities[i]
                print(f"      Decision Function Score: {decision_val:.3f}")
        print("-" * 50)

    print("\n" + "=" * 60)
    print("              PROJECT EXECUTION COMPLETE!                ")
    print("=" * 60)

if __name__ == "__main__":
    main()
