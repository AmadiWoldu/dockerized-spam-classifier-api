import joblib
import pandas as pd
import wandb

from sklearn.model_selection import (
    train_test_split,
    RandomizedSearchCV
)

from sklearn.pipeline import Pipeline

from sklearn.feature_extraction.text import (
    TfidfVectorizer
)

from sklearn.linear_model import (
    LogisticRegression
)

from sklearn.naive_bayes import (
    BernoulliNB
)

from sklearn.ensemble import (
    StackingClassifier
)

from sklearn.metrics import (
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# =====================================================
# W&B
# =====================================================

wandb.init(
    project="spam-classifier",
    name="fast-stacking-v2"
)

# =====================================================
# Load Data
# =====================================================

df = pd.read_csv("data/combined_data.csv")

X = df["text"]
y = df["label"]

# =====================================================
# Train Test Split
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# =====================================================
# Base Models
# =====================================================

# Logistic Regression is extremely strong for TF-IDF text
lr_model = LogisticRegression(
    max_iter=300,
    n_jobs=-1,
    random_state=42
)

# Fast and effective for spam detection
bnb_model = BernoulliNB()

# =====================================================
# Stacking Ensemble
# =====================================================

base_estimators = [

    ("lr", lr_model),

    ("bnb", bnb_model)
]

stack_model = StackingClassifier(

    estimators=base_estimators,

    final_estimator=LogisticRegression(
        max_iter=300
    ),

    # reduced from 5 -> 3
    cv=3,

    # allows final model to also use original TF-IDF features
    passthrough=True,

    n_jobs=-1
)

# =====================================================
# Pipeline
# =====================================================

pipeline = Pipeline([

    (
        "tfidf",

        TfidfVectorizer(

            stop_words="english",

            # speeds things up
            sublinear_tf=True
        )
    ),

    (
        "classifier",
        stack_model
    )
])

# =====================================================
# Faster Hyperparameter Search
# =====================================================

param_distributions = {

    "tfidf__max_features": [
        2000,
        5000
    ],

    "tfidf__ngram_range": [
        (1, 1),
        (1, 2)
    ],

    "classifier__final_estimator__C": [
        0.5,
        1,
        2
    ]
}

# =====================================================
# Randomized Search
# =====================================================

search = RandomizedSearchCV(

    estimator=pipeline,

    param_distributions=param_distributions,

    # only test 5 random combinations
    n_iter=5,

    scoring="f1",

    # reduced from 5 -> 3
    cv=3,

    verbose=2,

    n_jobs=-1,

    random_state=42
)

# =====================================================
# Train
# =====================================================

search.fit(
    X_train,
    y_train
)

# =====================================================
# Best Model
# =====================================================

best_pipeline = search.best_estimator_

print("\nBest Parameters:")
print(search.best_params_)

print("\nBest CV Score:")
print(search.best_score_)

# =====================================================
# Prediction
# =====================================================

y_pred = best_pipeline.predict(
    X_test
)

# =====================================================
# Metrics
# =====================================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

precision = precision_score(
    y_test,
    y_pred
)

recall = recall_score(
    y_test,
    y_pred
)

f1 = f1_score(
    y_test,
    y_pred
)

print("\nClassification Report\n")

print(
    classification_report(
        y_test,
        y_pred
    )
)

print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1 Score : {f1:.4f}")

# =====================================================
# W&B Logging
# =====================================================

wandb.config.update(
    search.best_params_
)

wandb.log({

    "accuracy": accuracy,

    "precision": precision,

    "recall": recall,

    "f1": f1,

    "best_cv_f1":
        search.best_score_
})

# =====================================================
# Save Model
# =====================================================

joblib.dump(
    best_pipeline,
    "model/artifacts/best_pipeline.pkl"
)

artifact = wandb.Artifact(
    name="spam-classifier",
    type="model"
)

artifact.add_file(
    "model/artifacts/best_pipeline.pkl"
)

wandb.log_artifact(
    artifact
)

wandb.finish()