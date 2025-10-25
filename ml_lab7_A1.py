import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree
from matplotlib.colors import ListedColormap


# Utility Functions

def equal_width_binning(series, num_bins=4):
    """
    Perform equal width binning on a numeric pandas Series.
    """
    return pd.cut(series, bins=num_bins, labels=False, duplicates="drop")


def calculate_entropy(series):
    """
    Calculate entropy of a categorical pandas Series.
    """
    value_counts = series.value_counts(normalize=True)
    return -np.sum(value_counts * np.log2(value_counts + 1e-9))


def calculate_gini(series):
    """
    Calculate Gini index of a categorical pandas Series.
    """
    value_counts = series.value_counts(normalize=True)
    return 1 - np.sum(value_counts ** 2)


def information_gain(data, feature, target):
    """
    Calculate Information Gain of a given feature with respect to target.
    """
    total_entropy = calculate_entropy(data[target])
    feature_values = data[feature].unique()
    weighted_entropy = 0
    for value in feature_values:
        subset = data[data[feature] == value]
        prob = len(subset) / len(data)
        weighted_entropy += prob * calculate_entropy(subset[target])
    return total_entropy - weighted_entropy


def find_best_feature(data, target, num_bins=4):
    """
    Find the feature with maximum Information Gain.
    """
    info_gains = {}
    for feature in data.columns:
        if feature == target:
            continue
        if pd.api.types.is_numeric_dtype(data[feature]):
            feature_series = equal_width_binning(data[feature], num_bins)
        else:
            feature_series = data[feature]
        temp_data = data.copy()
        temp_data[feature] = feature_series
        info_gains[feature] = information_gain(temp_data, feature, target)
    best_feature = max(info_gains, key=info_gains.get)
    return best_feature, info_gains


# Visualization Functions

def visualize_decision_tree(data, target, max_depth=3):
    """
    Train and visualize a Decision Tree on the dataset.
    """
    X = pd.get_dummies(data.drop(columns=[target]))  # Encode categorical
    y = data[target]

    model = DecisionTreeClassifier(max_depth=max_depth, criterion="entropy")
    model.fit(X, y)

    plt.figure(figsize=(15, 8))
    plot_tree(model, feature_names=X.columns,
              class_names=[str(c) for c in y.unique()],
              filled=True, rounded=True)
    plt.show()


def visualize_decision_boundary(data, target, feature1, feature2, max_depth=3):
    """
    Visualize decision boundary for 2D feature space using Decision Tree.
    """
    X = data[[feature1, feature2]]
    y = data[target]

    model = DecisionTreeClassifier(max_depth=max_depth, criterion="entropy")
    model.fit(X, y)

    x_min, x_max = X[feature1].min() - 1, X[feature1].max() + 1
    y_min, y_max = X[feature2].min() - 1, X[feature2].max() + 1
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200),
                         np.linspace(y_min, y_max, 200))

    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    cmap_light = ListedColormap(['#FFAAAA', '#AAFFAA', '#AAAAFF'])
    cmap_bold = ['red', 'green', 'blue']

    plt.contourf(xx, yy, Z, alpha=0.3, cmap=cmap_light)
    plt.scatter(X[feature1], X[feature2], c=y,
                cmap=ListedColormap(cmap_bold), edgecolor='k')
    plt.xlabel(feature1)
    plt.ylabel(feature2)
    plt.title("Decision Boundary (Decision Tree)")
    plt.show()


# Main Program

if __name__ == "__main__":
    # Load dataset
    data = pd.read_csv("Cardiovascular_Disease_Dataset.csv")
    target_col = "target" if "target" in data.columns else data.columns[-1]

    # Entropy and Gini
    entropy_val = calculate_entropy(data[target_col])
    gini_val = calculate_gini(data[target_col])

    # Best feature using Information Gain
    best_feature, ig_scores = find_best_feature(data, target_col)

    # Print results
    print("Entropy of target:", entropy_val)
    print("Gini Index of target:", gini_val)
    print("Information Gain values:", ig_scores)
    print("Best feature (Root Node):", best_feature)

    # Visualizations
    visualize_decision_tree(data, target_col, max_depth=3)
    visualize_decision_boundary(data, target_col, "age", "serumcholestrol", max_depth=3)
