import joblib
import os

from sklearn.ensemble import RandomForestClassifier

from sklearn.model_selection import GridSearchCV

from sklearn.metrics import make_scorer, f1_score


# Import functions from other files
from data_preprocessing import (
    load_vendor_invoice_data,
    prepare_features,
    split_data
)

from model_evaluation import (
    evaluate_model,
    plot_confusion_matrix,
    feature_importance
)


# Main training function
def train_model():

    print("Loading invoice data...")

    # Step 1: Load data
    df = load_vendor_invoice_data()

    print("Data loaded successfully!")

    print("Dataset Shape:", df.shape)


    # Step 2: Prepare features
    print("\nPreparing features...")

    X, y = prepare_features(df)

    print("Features:", X.columns.tolist())


    # Step 3: Split and scale data
    print("\nSplitting dataset...")

    (
        X_train,
        X_test,
        y_train,
        y_test,
        X_train_scaled,
        X_test_scaled,
        scaler
    ) = split_data(X, y)


    # Step 4: Define Random Forest
    rf = RandomForestClassifier(
        random_state=42,
        n_jobs=-1
    )


    # Step 5: Hyperparameter grid
    param_grid = {

        "n_estimators": [100, 200, 300],

        "max_depth": [None, 4, 5, 6],

        "min_samples_split": [2, 3, 5],

        "min_samples_leaf": [1, 2, 5],

        "criterion": ["gini", "entropy"]

    }


    # Step 6: GridSearchCV
    print("\nStarting Hyperparameter Tuning...")

    scorer = make_scorer(f1_score)

    grid_search = GridSearchCV(

        estimator=rf,

        param_grid=param_grid,

        cv=5,

        scoring=scorer,

        n_jobs=-1,

        verbose=2

    )

    grid_search.fit(X_train_scaled, y_train)


    # Step 7: Best model
    best_model = grid_search.best_estimator_

    print("\nBest Parameters:")

    print(grid_search.best_params_)


    # Step 8: Model evaluation
    y_pred = evaluate_model(

        best_model,

        X_test_scaled,

        y_test,

        "Random Forest Classifier"

    )


    # Step 9: Confusion matrix
    plot_confusion_matrix(y_test, y_pred)


    # Step 10: Feature importance
    feature_importance(

        best_model,

        X.columns

    )


    # Step 11: Save model
    os.makedirs("models", exist_ok=True)

    joblib.dump(
        best_model,
        "models/invoice_flagging_model.pkl"
    )

    joblib.dump(
        scaler,
        "models/scaler.pkl"
    )

    joblib.dump(
        X.columns.tolist(),
        "models/feature_names.pkl"
    )

    print("\nModel saved successfully!")

    print("Training completed!")


# Execute training
if __name__ == "__main__":

    train_model()