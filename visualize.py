import matplotlib.pyplot as plt
from sklearn import tree
import seaborn as sns

def plot_decision_tree(model, feature_names):
    plt.figure(figsize=(16, 10))
    tree.plot_tree(model, filled=True, feature_names=feature_names, class_names=["No Disease", "Disease"])
    plt.show()

def plot_feature_importances(model, feature_names):
    importances = model.feature_importances_
    indices = importances.argsort()[::-1]

    plt.figure(figsize=(10, 6))
    sns.barplot(x=importances[indices], y=[feature_names[i] for i in indices])
    plt.title("Feature Importances")
    plt.show()
