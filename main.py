from preprocess import load_data, preprocess_data
from model import train_decision_tree, train_random_forest, evaluate_model, cross_validate
from visualize import plot_decision_tree, plot_feature_importances

def main():
    # Load dataset
    df = load_data("heart.csv")

    # Preprocess
    X_train, X_test, y_train, y_test, scaler, feature_names = preprocess_data(df)

    #  Decision Tree
    dt_model = train_decision_tree(X_train, y_train, max_depth=None)
    dt_eval = evaluate_model(dt_model, X_test, y_test)
    print("\n Decision Tree Results:")
    print(dt_eval["Report"])
    print("Confusion Matrix:\n", dt_eval["Confusion Matrix"])
    print("ROC-AUC:", dt_eval["ROC-AUC"])

    # Decision Tree with depth control (to reduce overfitting)
    dt_pruned = train_decision_tree(X_train, y_train, max_depth=4)
    pruned_eval = evaluate_model(dt_pruned, X_test, y_test)
    print("\n Pruned Decision Tree (max_depth=4):")
    print(pruned_eval["Report"])

    # Plot tree
    plot_decision_tree(dt_pruned, feature_names)

    # ✅ Random Forest
    rf_model = train_random_forest(X_train, y_train)
    rf_eval = evaluate_model(rf_model, X_test, y_test)
    print("\n Random Forest Results:")
    print(rf_eval["Report"])
    print("Confusion Matrix:\n", rf_eval["Confusion Matrix"])
    print("ROC-AUC:", rf_eval["ROC-AUC"])

    # Feature Importances
    plot_feature_importances(rf_model, feature_names)

    # Cross Validation
    mean_acc, std_acc = cross_validate(rf_model, X_train, y_train, cv=5)
    print(f"\n Cross-Validation Accuracy: {mean_acc:.3f} ± {std_acc:.3f}")

if __name__ == "__main__":
    main()
