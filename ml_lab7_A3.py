import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from catboost import CatBoostClassifier
from xgboost import XGBClassifier
import seaborn as sns
import matplotlib.pyplot as plt

def evaluate_classifiers(X_train, X_test, y_train, y_test):
    """
    Train multiple classifiers and return evaluation results as a DataFrame.
    """
    classifiers = {
        "DecisionTree": DecisionTreeClassifier(),
        "RandomForest": RandomForestClassifier(),
        "AdaBoost": AdaBoostClassifier(),
        "NaiveBayes": GaussianNB(),
        "SVM": SVC(),
        "MLP": MLPClassifier(max_iter=1000),
        "CatBoost": CatBoostClassifier(verbose=0, random_state=42),
        "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric="mlogloss", random_state=42)
    }
    results = []

    for name, model in classifiers.items():
        model.fit(X_train, y_train)
        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)
        results.append({
            "Model": name,
            "Train Accuracy": accuracy_score(y_train, y_pred_train),
            "Test Accuracy": accuracy_score(y_test, y_pred_test),
            "Precision": precision_score(y_test, y_pred_test, average="weighted"),
            "Recall": recall_score(y_test, y_pred_test, average="weighted"),
            "F1 Score": f1_score(y_test, y_pred_test, average="weighted")
        })
    return pd.DataFrame(results)


if __name__ == "__main__":
    # Load dataset
    data = pd.read_csv("Cardiovascular_Disease_Dataset.csv")
    print("Columns in dataset:", data.columns.tolist())

    target_col = "target" if "target" in data.columns else data.columns[-1]
    print("Using target column:", target_col)

    X = pd.get_dummies(data.drop(columns=[target_col]))
    y = data[target_col]

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    # Evaluate all classifiers
    results_df = evaluate_classifiers(X_train, X_test, y_train, y_test)
    print("\nClassification Results:\n", results_df)

    # Save results to CSV
    results_df.to_csv("results.csv", index=False)
    print(" Results saved to results.csv")

    # Save plot to PNG
    plt.figure(figsize=(10, 6))
    sns.barplot(x="Model", y="Test Accuracy", data=results_df)
    plt.title("Classifier Test Accuracy Comparison")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig("classifier_accuracy.png")
    print(" Plot saved to classifier_accuracy.png")
