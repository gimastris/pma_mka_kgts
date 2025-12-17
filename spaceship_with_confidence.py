import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from catboost import CatBoostClassifier

# === TAMBAHAN: untuk gambar learning curve ===
import matplotlib.pyplot as plt


def add_group_features_minimal(df: pd.DataFrame) -> pd.DataFrame:
    """
    PassengerId: GGGG_PP
    -> group_size (jumlah orang dalam grup)
    -> is_grouped (0/1)
    """
    grp = df["PassengerId"].str.split("_", expand=True)
    df["_group_id"] = grp[0]

    df["group_size"] = df.groupby("_group_id")["_group_id"].transform("count")
    df["is_grouped"] = (df["group_size"] > 1).astype(int)

    # hanya simpan fitur minimal yg diminta
    df = df.drop(columns=["_group_id"])
    return df


def split_cabin_xyz(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cabin format: Deck/Num/Side  ->  Cabin_X / Cabin_Y / Cabin_Z (nominal)
    Contoh: B/0/P -> X='B', Y='0', Z='P'
    Jika missing -> 'Unknown'
    """
    # pastikan string, handle NaN
    cabin = df["Cabin"].fillna("Unknown").astype(str)

    # split jadi 3 bagian; jika tidak lengkap, akan jadi NaN
    parts = cabin.str.split("/", expand=True)

    df["Cabin_X"] = parts[0].fillna("Unknown").astype(str)  # Deck
    df["Cabin_Y"] = parts[1].fillna("Unknown").astype(str)  # Num (tetap string/nominal)
    df["Cabin_Z"] = parts[2].fillna("Unknown").astype(str)  # Side

    # drop Cabin original
    df = df.drop(columns=["Cabin"])
    return df


# === TAMBAHAN: helper untuk plot curve + tanda best iteration ===
def _get_validation_key(evals_result: dict) -> str:
    # CatBoost kadang pakai "validation", kadang "validation_0"
    for k in evals_result.keys():
        if k.startswith("validation"):
            return k
    raise RuntimeError(f"Tidak menemukan key validation pada evals_result. Keys: {list(evals_result.keys())}")


def plot_curve_with_best(evals_result: dict, metric: str, best_iter: int, out_png: str):
    val_key = _get_validation_key(evals_result)

    if metric not in evals_result["learn"]:
        raise RuntimeError(f"Metric '{metric}' tidak ada di learn. Tersedia: {list(evals_result['learn'].keys())}")
    if metric not in evals_result[val_key]:
        raise RuntimeError(f"Metric '{metric}' tidak ada di {val_key}. Tersedia: {list(evals_result[val_key].keys())}")

    train_curve = evals_result["learn"][metric]
    val_curve = evals_result[val_key][metric]

    # guard best_iter
    best_iter = int(best_iter) if best_iter is not None else None
    if best_iter is None or best_iter < 0 or best_iter >= len(val_curve):
        # fallback: jika metric accuracy -> max, jika logloss -> min
        if metric.lower() == "accuracy":
            best_iter = int(max(range(len(val_curve)), key=lambda i: val_curve[i]))
        else:
            best_iter = int(min(range(len(val_curve)), key=lambda i: val_curve[i]))

    best_val = val_curve[best_iter]

    plt.figure()
    plt.plot(train_curve, label="Train")
    plt.plot(val_curve, label="Validation")

    # Tanda best iteration
    plt.axvline(best_iter, linestyle="--", linewidth=1, label=f"Best iter = {best_iter}")
    plt.scatter([best_iter], [best_val], s=60)
    plt.annotate(
        f"iter={best_iter}\n{metric}={best_val:.4f}",
        xy=(best_iter, best_val),
        xytext=(best_iter + max(5, len(val_curve) // 50), best_val),
        arrowprops=dict(arrowstyle="->"),
    )

    plt.xlabel("Iteration")
    plt.ylabel(metric)
    plt.title(f"Learning Curve ({metric})")
    plt.legend()
    plt.grid(True)
    plt.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close()


def main():
    print("Loading data...")
    train = pd.read_csv("train.csv")
    test = pd.read_csv("test.csv")
    sample_sub = pd.read_csv("sample_submission.csv")

    # 1) Feature: PassengerId -> is_grouped, group_size
    print("Adding PassengerId group features (is_grouped, group_size)...")
    train = add_group_features_minimal(train)
    test = add_group_features_minimal(test)

    # 2) Feature: Cabin -> Cabin_X/Y/Z (nominal)
    print("Splitting Cabin into Cabin_X/Cabin_Y/Cabin_Z (nominal)...")
    train = split_cabin_xyz(train)
    test = split_cabin_xyz(test)

    # Target
    y = train["Transported"].astype(int)

    # Drop non-feature columns
    drop_train = ["Transported", "PassengerId", "Name"]
    drop_test = ["PassengerId", "Name"]

    X = train.drop(columns=drop_train)
    X_test = test.drop(columns=drop_test)

    # Pastikan kolom sama
    assert list(X.columns) == list(X_test.columns), "Kolom train dan test tidak sama!"

    # Tentukan kolom kategorikal untuk CatBoost
    cat_cols = X.select_dtypes(include=["object"]).columns.tolist()

    # Isi NaN kategorikal agar CatBoost tidak error
    for c in cat_cols:
        X[c] = X[c].fillna("Unknown").astype(str)
        X_test[c] = X_test[c].fillna("Unknown").astype(str)

    # Isi NaN numerik pakai median (aman & stabil)
    num_cols = X.select_dtypes(include=["float", "int"]).columns.tolist()
    for c in num_cols:
        med = X[c].median()
        X[c] = X[c].fillna(med)
        X_test[c] = X_test[c].fillna(med)

    cat_features_idx = [X.columns.get_loc(c) for c in cat_cols]

    print(f"Total features: {X.shape[1]}")
    print(f"Categorical features ({len(cat_cols)}): {cat_cols}")

    # Split untuk evaluasi lokal
    X_train, X_valid, y_train, y_valid = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # ==========================================================
    # CatBoost: parameter fixed sesuai permintaan
    # ==========================================================
    params = {
        "learning_rate": 0.03,
        "l2_leaf_reg": 11,
        "iterations": 1000,
        "depth": 6,
        "border_count": 128,
        "bagging_temperature": 0.5,
    }

    print("Training CatBoost (validation split) with fixed params...")
    model = CatBoostClassifier(
        loss_function="Logloss",
        eval_metric="Accuracy",
        random_seed=42,
        verbose=200,
        **params
    )

    model.fit(
        X_train, y_train,
        eval_set=(X_valid, y_valid),
        cat_features=cat_features_idx,
        use_best_model=True
    )
    evals = model.get_evals_result()
    best_iter = model.get_best_iteration()  # best iteration menurut eval_metric (Accuracy)
    plot_curve_with_best(evals, "Accuracy", best_iter, "learning_curve_accuracy.png")
    plot_curve_with_best(evals, "Logloss", best_iter, "learning_curve_logloss.png")
    print(f"Saved: learning_curve_accuracy.png (best_iter={best_iter})")
    print(f"Saved: learning_curve_logloss.png (best_iter={best_iter})")
    # Evaluate
    y_valid_pred = model.predict(X_valid).astype(int)
    acc = accuracy_score(y_valid, y_valid_pred)
    print(f"Validation Accuracy: {acc:.4f}")


    # Train final on full data
    print("Training final CatBoost on full training data...")
    final_model = CatBoostClassifier(
        loss_function="Logloss",
        eval_metric="Accuracy",
        random_seed=42,
        verbose=200,
        **params
    )
    

    final_model.fit(X, y, cat_features=cat_features_idx)

    # Predict & submission
    print("Predicting and creating submission.csv ...")
    test_pred = final_model.predict(X_test).astype(int)

    # Also save prediction confidence (probability of Transported=True)
    # Note: Kaggle submission usually expects only PassengerId + Transported,
    # so we keep submission.csv as-is and write a separate file with confidence.
    test_proba = final_model.predict_proba(X_test)
    transported_proba = test_proba[:, 1]  # P(Transported=True)

    submission_conf = sample_sub.copy()
    submission_conf["Transported"] = test_pred.astype(bool)
    submission_conf["confidence"] = transported_proba
    submission_conf.to_csv("submission_with_confidence.csv", index=False)

    print("Done. File 'submission_with_confidence.csv' created.")

    submission = sample_sub.copy()
    submission["Transported"] = test_pred.astype(bool)
    submission.to_csv("submission.csv", index=False)

    print("Done. File 'submission.csv' created.")


if __name__ == "__main__":
    main()