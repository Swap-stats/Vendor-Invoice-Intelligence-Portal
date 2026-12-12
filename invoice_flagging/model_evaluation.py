import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)


# Evaluate classification model
def evaluate_model(model, X_test, y_test, model_name):

    y_pred = model.predict(X_test)

    print(f"\n{model_name} Performance")

    print("--------------------------------")

    print("Accuracy:",
          accuracy_score(y_test, y_pred))

    print("Precision:",
          precision_score(
              y_test, y_pred, zero_division=0
          ))

    print("Recall:",
          recall_score(
              y_test, y_pred, zero_division=0
          ))

    print("F1 Score:",
          f1_score(
              y_test, y_pred, zero_division=0
          ))

    print("\nClassification Report:")

    print(classification_report(
        y_test,
        y_pred,
        zero_division=0
    ))

    return y_pred


# Confusion matrix
def plot_confusion_matrix(y_test, y_pred):

    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(7, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Normal", "Flagged"],
        yticklabels=["Normal", "Flagged"]
    )

    plt.xlabel("Predicted")

    plt.ylabel("Actual")

    plt.title("Confusion Matrix")

    plt.show()


# Feature importance
def feature_importance(model, feature_names):

    importance_df = pd.DataFrame({

        "feature": feature_names,

        "importance": model.feature_importances_

    })

    importance_df = importance_df.sort_values(
        by="importance",
        ascending=False
    )

    print("\nFeature Importance:")

    print(importance_df)

    plt.figure(figsize=(9, 5))

    sns.barplot(
        data=importance_df,
        x="importance",
        y="feature"
    )

    plt.title("Random Forest Feature Importance")

    plt.show()

    return importance_df