import argparse
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.optimize import OptimizeWarning
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import TimeSeriesSplit

# Já não precisa de importar MVI
from auxiliares import balance_data, lag_selection, eliminar_col

warnings.filterwarnings("ignore", category=OptimizeWarning)
warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")

TRAINING_FOLDER = Path(__file__).resolve().parent
PLOTS_FOLDER = TRAINING_FOLDER / "plots_resultados"
PLOTS_FOLDER.mkdir(parents=True, exist_ok=True)

CLUSTERS_DEFAULT = [0, 1, 2, 3, 4, 5]
TARGET = "PN"

LEARNING_RATE_OPTIONS = [0.05, 0.1]
MAX_ITER_OPTIONS = [100, 200]
MAX_DEPTH_OPTIONS = [None, 6, 10]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Grid search com HistGradientBoosting (sem MVI), balanceamento e thresholds."
    )
    parser.add_argument("data_path", type=Path, help="Caminho para o ficheiro CSV ou Excel.")
    return parser.parse_args()


def criar_modelo(learning_rate, max_iter, max_depth, use_class_weight=False):
    cw = "balanced" if use_class_weight else None
    return HistGradientBoostingClassifier(
        learning_rate=learning_rate,
        max_iter=max_iter,
        max_depth=max_depth,
        class_weight=cw,
        random_state=42,
    )


def main():
    # Leitura e definição dos paths para correr - pode ser o csv ou o excel
    args = parse_args()
    data_path = args.data_path.expanduser().resolve()

    if not data_path.is_file():
        raise FileNotFoundError(f"Ficheiro não encontrado: {data_path}")

    if data_path.suffix.lower() in [".xlsx", ".xls"]:
        df = pd.read_excel(data_path)
    else:
        df = pd.read_csv(data_path)

    df["Date"] = pd.to_datetime(df["Date"], dayfirst=False)
    df = df.sort_values(by="Date", kind="mergesort").reset_index(drop=True)

    # One-hot encoding dos clusters
    if "spatial_cluster" in df.columns:
        cluster_vals = pd.to_numeric(df["spatial_cluster"])
        for cluster in CLUSTERS_DEFAULT:
            df[f"spatial_cluster_{cluster}"] = (cluster_vals == cluster).astype(float)
        df = df.drop(columns=["spatial_cluster"])

    remover_cols = ["Date", "Year", "Day", "Month", "Season"]
    df_modelo = df.drop(columns=[c for c in remover_cols if c in df.columns])

    X = df_modelo.drop(columns=[TARGET])
    y = df_modelo[TARGET].astype(int)

    # Split temporal: 80% treino+validação / 20% teste final
    test_index = int(len(df_modelo) * 0.8)
    tr = slice(None, test_index)
    X_train_full = X.iloc[tr].copy()
    y_train_full = y.iloc[tr].copy()
    X_test = X.iloc[test_index:].copy()
    y_test = y.iloc[test_index:].copy()

    thresholds = [0.5, 0.7, 0.8]
    # Sem "smote" porque SMOTE não aceita NaNs
    bal_methods = ["none", "undersample"]
    modelos = [
        (f"HGB (lr={lr}, iter={it}, depth={d})", lr, it, d)
        for lr in LEARNING_RATE_OPTIONS
        for it in MAX_ITER_OPTIONS
        for d in MAX_DEPTH_OPTIONS
    ]

    folds = TimeSeriesSplit(n_splits=3)
    resultados = []
    melhor_bacc_cv = -1.0
    melhor_config = None
    melhor_y_pred = None

    total = len(thresholds) * len(bal_methods) * len(modelos)
    print(f"\nA correr {total} combinações...\n")

    for i in thresholds:
        cols_to_keep = eliminar_col(X_train_full, tr, i)
        X_train_i = lag_selection(X_train_full[cols_to_keep])
        X_test_i = lag_selection(X_test[cols_to_keep])

        for bal_method in bal_methods:
            for nome_modelo, lr, max_iter, max_depth in modelos:
                cv_bacc = []
                cv_f1 = []

                for train_idx, val_idx in folds.split(X_train_i):
                    X_tr = X_train_i.iloc[train_idx]
                    X_val = X_train_i.iloc[val_idx]
                    y_tr = y_train_full.iloc[train_idx]
                    y_val = y_train_full.iloc[val_idx]

                    # Sem MVI e sem StandardScaler: passa diretamente para o balanceamento
                    X_tr_bal, y_tr_bal, use_cw = balance_data(
                        X_tr, y_tr, bal_method
                    )

                    clf = criar_modelo(lr, max_iter, max_depth, use_cw)
                    clf.fit(X_tr_bal, y_tr_bal)

                    y_val_pred = clf.predict(X_val)
                    cv_bacc.append(balanced_accuracy_score(y_val, y_val_pred))
                    cv_f1.append(
                        f1_score(y_val, y_val_pred, average="macro", zero_division=0)
                    )

                mean_cv_bacc = float(np.mean(cv_bacc))
                mean_cv_f1 = float(np.mean(cv_f1))

                # Treino final nos 80% e avaliação nos últimos 20%
                X_train_bal, y_train_bal, use_cw_final = balance_data(
                    X_train_i, y_train_full, bal_method
                )

                final_model = criar_modelo(lr, max_iter, max_depth, use_cw_final)
                final_model.fit(X_train_bal, y_train_bal)
                y_test_pred = final_model.predict(X_test_i)

                test_bacc = balanced_accuracy_score(y_test, y_test_pred)
                test_f1 = f1_score(y_test, y_test_pred, average="macro", zero_division=0)
                test_prec = precision_score(
                    y_test, y_test_pred, average="macro", zero_division=0
                )
                test_rec = recall_score(
                    y_test, y_test_pred, average="macro", zero_division=0
                )

                resultados.append({
                    "Threshold": i,
                    "Modelo": nome_modelo,
                    "Balanceamento": bal_method,
                    "CV_BAcc": round(mean_cv_bacc, 4),
                    "CV_F1": round(mean_cv_f1, 4),
                    "Test_BAcc": round(test_bacc, 4),
                    "Test_F1": round(test_f1, 4),
                    "Test_Precision": round(test_prec, 4),
                    "Test_Recall": round(test_rec, 4),
                })

                if mean_cv_bacc > melhor_bacc_cv:
                    melhor_bacc_cv = mean_cv_bacc
                    melhor_config = (i, nome_modelo, bal_method)
                    melhor_y_pred = y_test_pred

    # Guardar tabela ordenada por CV_BAcc
    df_res = (
        pd.DataFrame(resultados)
        .sort_values(by="CV_BAcc", ascending=False)
        .reset_index(drop=True)
    )
    df_res.to_csv(PLOTS_FOLDER / "resultados_grid_search_hgb.csv", index=False)

    print("\n--- Top 10 Combinações (por CV Balanced Accuracy) ---")
    print(df_res.head(10).to_string(index=False))

    # Relatório e matriz de confusão da melhor combinação
    best_i, nome_modelo, bal_method = melhor_config
    print(
        f"\n--- Melhor Combinação: Thr={best_i} | {nome_modelo} | Bal={bal_method} ---"
    )
    print("\nClassification Report (Teste 20%):")
    print(classification_report(y_test, melhor_y_pred, zero_division=0))

    cm = confusion_matrix(y_test, melhor_y_pred)
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=True)
    plt.xlabel("Previsto")
    plt.ylabel("Real")
    plt.title(
        f"Melhor Modelo: {nome_modelo} (Thr={best_i})\n"
        f"Sem MVI | Bal: {bal_method}"
    )
    plt.tight_layout()
    plt.savefig(PLOTS_FOLDER / "melhor_matriz_confusao_hgb.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()