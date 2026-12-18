
import numpy as np
import pandas as pd
import time

from sklearn.model_selection import train_test_split
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier
)
from xgboost import XGBClassifier

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# 1. Loading the dataset
data = pd.read_csv('creditcard.csv')

fraud_cases = data[data['Class'] == 1]

print(f"Total number of fraud cases: {len(fraud_cases)}")

# 2. Preprocessing
data.dropna(inplace=True)
data['Class'] = data['Class'].astype(int)

# 3. Splitting features and target
X = data.drop(['Class'], axis=1)
y = data['Class']

train_X, test_X, train_y, test_y = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 4. Defining models
models = {

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1,
        max_depth=40,
        class_weight={0: 1, 1: 30}
    ),

    "XGBoost": XGBClassifier(
        n_estimators=1000,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=30,
        objective='binary:logistic',
        eval_metric='logloss',
        random_state=42,
        n_jobs=-1,
        tree_method='hist'
    ),

    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=300,
        learning_rate=0.1,
        subsample=0.8,
        max_depth=6,
        min_samples_split=20,
        min_samples_leaf=5,
        random_state=42
    )
}

# 5. Threshold experiments
thresholds = [0.5, 0.4, 0.3, 0.25, 0.275, 0.2, 0.1]

all_results = []

print("\nTotal fraud cases in test dataset:", test_y.sum())

# 6. Training and evaluating each model
for model_name, model in models.items():

    print("\n" + "=" * 55)
    print(f"MODEL: {model_name}")
    print("=" * 55)

    # Training time
    start_time = time.time()

    model.fit(train_X, train_y)

    end_time = time.time()

    training_time = end_time - start_time

    print(f"\nTraining Time: {training_time:.2f} seconds")

    # Get fraud probabilities
    probabilities = model.predict_proba(test_X)[:, 1]

    print("\n----- Threshold Comparison -----")

    for threshold in thresholds:

        predictions = (probabilities >= threshold).astype(int)

        accuracy = accuracy_score(test_y, predictions)

        precision = precision_score(
            test_y, predictions, zero_division=0
        )

        recall = recall_score(
            test_y, predictions, zero_division=0
        )

        f1 = f1_score(
            test_y, predictions, zero_division=0
        )

        matrix = confusion_matrix(test_y, predictions)

        tn, fp, fn, tp = matrix.ravel()

        all_results.append({
            'Model': model_name,
            'Threshold': threshold,
            'Accuracy': accuracy,
            'Precision': precision,
            'Recall': recall,
            'F1 Score': f1,
            'True Positives': tp,
            'False Positives': fp,
            'False Negatives': fn,
            'Training Time': training_time
        })

        print(f"\nThreshold: {threshold}")
        print(f"Accuracy: {accuracy:.6f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1 Score: {f1:.4f}")

        print("\nConfusion Matrix:")
        print(matrix)

# 7. Final comparison
results_df = pd.DataFrame(all_results)

print("\n" + "=" * 70)
print("FINAL MODEL COMPARISON")
print("=" * 70)

print(results_df.to_string(index=False))

print("\nTest Data Distribution:")
print(test_y.value_counts())

print("\nTrain Data Distribution:")
print(train_y.value_counts())
