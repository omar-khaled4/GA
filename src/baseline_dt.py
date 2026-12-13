from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from source_code import get_prepared_data


def run_baseline_dt(random_state=42):
    X_train, X_test, y_train, y_test, feature_names = get_prepared_data(random_state=random_state)

    model = DecisionTreeClassifier(random_state=random_state)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print("=== Baseline Decision Tree (All Features) ===")
    print(f"Selected Features Count: {X_train.shape[1]} / {len(feature_names)}")
    print(f"Test Accuracy:  {acc:.4f} ({acc * 100:.2f}%)")
    print(f"Test Precision: {prec:.4f}")
    print(f"Test Recall:    {rec:.4f}")
    print(f"Test F1-Score:  {f1:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Malignant (0)", "Benign (1)"]))

    return model, acc, X_train.shape[1]


if __name__ == "__main__":
    run_baseline_dt()