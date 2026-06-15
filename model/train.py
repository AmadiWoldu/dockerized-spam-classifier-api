import joblib
import pandas as pd
import wandb
import xgboost as xgb

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV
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
    name="stacking-gridsearch-v1"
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

lr_model = LogisticRegression(
    max_iter=500
)

bnb_model = BernoulliNB()

xgb_model = xgb.XGBClassifier(
    objective="binary:logistic",
    eval_metric="logloss",
    n_jobs=-1,
    random_state=42
)

# =====================================================
# Stacking Ensemble
# =====================================================

base_estimators = [

    ("lr", lr_model),

    ("bnb", bnb_model),

    ("xgb", xgb_model)
]

stack_model = StackingClassifier(

    estimators=base_estimators,

    final_estimator=LogisticRegression(),

    cv=5,

    n_jobs=-1
)

# =====================================================
# Pipeline
# =====================================================

pipeline = Pipeline([

    (
        "tfidf",
        TfidfVectorizer(
            stop_words="english"
        )
    ),

    (
        "classifier",
        stack_model
    )
])

# =====================================================
# Grid Search
# =====================================================

param_grid = {

    "tfidf__max_features": [
        1000,
        2000,
        5000
    ],

    "tfidf__ngram_range": [
        (1, 1),
        (1, 2)
    ],

    "classifier__final_estimator__C": [
        0.1,
        1,
        10
    ]
}

grid_search = GridSearchCV(

    estimator=pipeline,

    param_grid=param_grid,

    scoring="f1",

    cv=5,

    verbose=2,

    n_jobs=-1
)

# =====================================================
# Train
# =====================================================

grid_search.fit(
    X_train,
    y_train
)

# =====================================================
# Best Model
# =====================================================

best_pipeline = grid_search.best_estimator_

print("\nBest Parameters:")
print(grid_search.best_params_)

print("\nBest CV Score:")
print(grid_search.best_score_)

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

print("\nClassification Report")
print(
    classification_report(
        y_test,
        y_pred
    )
)

# =====================================================
# W&B Logging
# =====================================================

wandb.config.update(
    grid_search.best_params_
)

wandb.log({

    "accuracy": accuracy,

    "precision": precision,

    "recall": recall,

    "f1": f1,

    "best_cv_f1":
        grid_search.best_score_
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