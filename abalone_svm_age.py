"""
SVM(scikit is SVR(support vector regression)) model to predict abalone age from the Abalone dataset

Age is computed as Rings + 1.5 (years)

python abalone_svm_age.py --csv "C:/Users/huli0/Desktop/SIM Degree/AI/svm/abalone.csv"  

"""

import argparse
import numpy as np
import pandas as pd
from pathlib import Path
import time

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def load_data(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    # normalize column names in case they vary slightly
    df.columns = [c.strip().replace(" ", "_").lower() for c in df.columns]
    # columns: sex,length,diameter,height,whole_weight,shucked_weight,viscera_weight,shell_weight,rings
    # expected output/sanity checking:
    expected = {"sex","length","diameter","height","whole_weight","shucked_weight","viscera_weight","shell_weight","rings"}
    missing = sorted(list(expected - set(df.columns)))
    if missing:
        raise ValueError(f"Missing expected columns: {missing}\nFound: {list(df.columns)}")
    # Compute Age from Rings (years)
    df["age_years"] = df["rings"] + 1.5
    return df

def build_pipeline(categorical_features, numeric_features):
    pre = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
            ("num", StandardScaler(), numeric_features),
        ]
    )
    svr = SVR(kernel="rbf")
    pipe = Pipeline([("pre", pre), ("svr", svr)])
    return pipe

def main(args):
    start_time = time.time()

    csv_path = Path(args.csv)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    df = load_data(csv_path)

    target_col = "age_years"
    categorical_features = ["sex"]
    numeric_features = [
        "length", "diameter", "height",
        "whole_weight", "shucked_weight",
        "viscera_weight", "shell_weight"
    ]

    X = df[categorical_features + numeric_features]
    y = df[target_col].astype(float)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3,shuffle=True
    )

    pipe = build_pipeline(categorical_features, numeric_features)

    # grid for SVR with RBF
    param_grid = {
        "svr__C": [1.0, 10.0, 100.0],
        "svr__gamma": ["scale", 0.1, 0.01],
        "svr__epsilon": [0.1, 0.2, 0.3],
    }

    grid = GridSearchCV(
        pipe,
        param_grid,
        scoring="neg_mean_absolute_error",  # MAE(Average Error) is intuitive for age
        cv=5,
        n_jobs=-1,
        verbose=0,
    )

    grid.fit(X_train, y_train)

    best_model = grid.best_estimator_
    print("Best parameters:", grid.best_params_)
    print("CV best (Average Error(MAE)):", -grid.best_score_)
    """
    MAE = average error
    MSE = Mean Square error
    R² = Accuracy
    CV means cross validation
    """
    # evaluate on held-out test set
    y_pred = best_model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred, squared=False)
    r2 = r2_score(y_test, y_pred)

    print("\n=== Test Performance ===")
    print(f"Average Error(MAE)  : {mae:.3f} years")
    print(f"Mean Square Error(MSE) : {mse:.3f} years")
    print(f"Accuracy(R²)   : {r2:.4f}")

    # quick cross-val on all data with the tuned model (for a stability check)
    cv_mae = -cross_val_score(best_model, X, y, cv=5, scoring="neg_mean_absolute_error", n_jobs=-1)
    print("\n5-fold CV MAE (post-tuning) mean±std:", f"{cv_mae.mean():.3f} ± {cv_mae.std():.3f} years")

    # show a few predictions vs truth
    preview = pd.DataFrame({
        "y_true_age": y_test.values,
        "y_pred_age": y_pred,
        "abs_error": np.abs(y_test.values - y_pred)
    }).reset_index(drop=True)
    print("\nSample predictions (first 10):")
    print(preview.head(10).to_string(index=False))

    end_time = time.time()
    runtime = end_time - start_time
    print(f"\nTotal runtime: {runtime:.2f} seconds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, default="abalone.csv", help="Path to abalone CSV")
    parser.add_argument("--test_size", type=float, default=0.2, help="Test set fraction")
    args = parser.parse_args()
    main(args)
