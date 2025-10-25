import pandas as pd
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
import numpy as np

def tune_model_auto(model, param_distributions, X, y, cv=2, n_iter=5, threshold=10):
    total_combinations = np.prod([len(v) for v in param_distributions.values()])
    print(f"\nTuning {model.__class__.__name__} ...")
    print(f"Parameter space size: {total_combinations}")

    # Always use GridSearch if total combos < n_iter
    if total_combinations <= n_iter:
        print(" Using GridSearchCV (fast)")
        search = GridSearchCV(
            estimator=model,
            param_grid=param_distributions,
            cv=cv,
            scoring="accuracy",
            n_jobs=-1,
            verbose=2
        )
    else:
        print(" Using RandomizedSearchCV (sampled)")
        search = RandomizedSearchCV(
            estimator=model,
            param_distributions=param_distributions,
            n_iter=n_iter,
            cv=cv,
            scoring="accuracy",
            random_state=42,
            n_jobs=-1,
            verbose=2
        )

    search.fit(X, y)
    return search.best_estimator_, search.best_params_, search.best_score_

if __name__ == "__main__":
    print("Script started...")

    data = pd.read_csv("Cardiovascular_Disease_Dataset.csv")
    target_col = "target"
    X = pd.get_dummies(data.drop(columns=["patientid", target_col]))
    y = data[target_col]

    print("Feature matrix shape:", X.shape)

    # ---- Small parameter grids (fast) ----
    dt_params = {"max_depth": [3, 5], "min_samples_split": [2, 5]}
    rf_params = {"n_estimators": [50, 100], "max_depth": [3, 5]}
    svm_params = {"C": [0.1, 1], "kernel": ["linear", "rbf"]}

    best_dt, dt_best_params, dt_score = tune_model_auto(DecisionTreeClassifier(), dt_params, X, y)
    print("Best Decision Tree Params:", dt_best_params)
    print("Best CV Score:", dt_score)

    best_rf, rf_best_params, rf_score = tune_model_auto(RandomForestClassifier(), rf_params, X, y)
    print("Best Random Forest Params:", rf_best_params)
    print("Best CV Score:", rf_score)

    best_svm, svm_best_params, svm_score = tune_model_auto(SVC(), svm_params, X, y)
    print("Best SVM Params:", svm_best_params)
    print("Best CV Score:", svm_score)
