import argparse
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.optimize import OptimizeWarning
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.preprocessing import StandardScaler

from auxiliares import MVI, lag_selection, eliminar_col

warnings.filterwarnings("ignore", category=OptimizeWarning)
warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")

TRAINING_FOLDER = Path(__file__).resolve().parent
PLOTS_FOLDER = TRAINING_FOLDER / "plots_resultados"
PLOTS_FOLDER.mkdir(parents=True, exist_ok=True)

CLUSTERS_DEFAULT = [0, 1, 2, 3, 4, 5]
TARGET = "PN"

DEPTH_OPTIONS = [None, 8, 15]
LEAF_OPTIONS = [1, 3, 5]
ESTIMATOR_OPTIONS = [100, 300]


def parse_args():
    parser = argparse.ArgumentParser(description="Grid search com Logistic Regression, MVI, balanceamento e thresholds.")
    parser.add_argument("data_path", type=Path, help="Caminho para o ficheiro CSV ou Excel.")
    return parser.parse_args()


# Criação do modelo de Random Forest com os parâmetros a testar no grid search
def criar_modelo(n_estimators, max_depth, min_samples_leaf, use_class_weight=False):
    cw = "balanced" if use_class_weight else None
    return RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        class_weight=cw,
        n_jobs=-1,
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

    angulo = 2 * np.pi * (df["Date"].dt.dayofyear - 1) / 365.25
    df["epoca_sin"] = np.sin(angulo)

    # One-hot encoding dos clusters
    if "spatial_cluster" in df.columns:
        cluster_vals = pd.to_numeric(df["spatial_cluster"])
        for cluster in CLUSTERS_DEFAULT:
            df[f"spatial_cluster_{cluster}"] = (cluster_vals == cluster).astype(float)
        df = df.drop(columns=["spatial_cluster"])

    df_com_season = df.copy()

    remover_cols = ["Date", "Year", "Day", "Month", "Season"]
    df_modelo = df.drop(columns=[c for c in remover_cols if c in df.columns])

    X = df_modelo.drop(columns=[TARGET])
    y = df_modelo[TARGET].astype(int)

    # Split temporal: até 2019 treino+validação / 2020 teste final
    anos = df["Date"].dt.year
    test_index = int((anos < 2020).sum())  # o df está ordenado por data
    tr = slice(None, test_index)
    y_train_full = y.iloc[tr].copy()
    y_test = y.loc[anos == 2020].copy()

    thresholds = [0.5, 0.7, 0.8]
    mvi_methods = ["mean", "median", "seasonal_average", "knn"]
    bal_methods = ["None"]
    modelos = [
        (f"RF (n={n}, max_depth={d}, min_samples_leaf={l})", n, d, l)
        for n in ESTIMATOR_OPTIONS
        for d in DEPTH_OPTIONS
        for l in LEAF_OPTIONS
    ]

    # Janela expansiva: <=2017 -> val 2018, <=2018 -> val 2019
    anos_train = anos.iloc[:test_index]
    folds_anuais = [
        (np.where(anos_train < ano_val)[0], np.where(anos_train == ano_val)[0])
        for ano_val in [2018, 2019]
    ]

    resultados = []
    melhor_bacc_cv = -1.0
    melhor_config = None
    melhor_y_pred = None

    total = len(thresholds) * len(mvi_methods) * len(bal_methods) * len(modelos)
    print(f"\nA correr {total} combinações...\n")

    X_medias = lag_selection(X)  # médias primeiro, com todos os lags

    for i in thresholds:
        cols_to_keep = eliminar_col(X_medias, tr, i)
        X_train_i = X_medias.iloc[tr][cols_to_keep]
        X_test_i = X_medias.loc[anos == 2020][cols_to_keep]

        for mvi_method in mvi_methods:
            for bal_method in bal_methods:
                for nome_modelo, n_estimators, max_depth, min_samples_leaf in modelos:
                    cv_bacc = []
                    cv_f1 = []

                    for train_idx, val_idx in folds_anuais:
                        # Colunas escolhidas só com o treino deste fold
                        tr_fold = slice(None, len(train_idx))
                        cols_fold = eliminar_col(X_medias, tr_fold, i)

                        X_tr = X_medias.iloc[train_idx][cols_fold]
                        X_val = X_medias.iloc[val_idx][cols_fold]
                        y_tr = y_train_full.iloc[train_idx]
                        y_val = y_train_full.iloc[val_idx]

                        scaler = StandardScaler()
                        X_tr_scaled, X_val_scaled = MVI(X_tr, X_val, mvi_method, scaler, df_com_season)

                        # True = class_weight="balanced"
                        clf = criar_modelo(n_estimators, max_depth, min_samples_leaf, True)
                        clf.fit(X_tr_scaled, y_tr)

                        y_val_pred = clf.predict(X_val_scaled)
                        cv_bacc.append(balanced_accuracy_score(y_val, y_val_pred))
                        cv_f1.append(
                            f1_score(y_val, y_val_pred, average="macro", zero_division=0)
                        )

                    mean_cv_bacc = float(np.mean(cv_bacc))
                    mean_cv_f1 = float(np.mean(cv_f1))

                    # Treino final até 2019 e avaliação em 2020
                    final_scaler = StandardScaler()
                    X_train_scaled, X_test_scaled = MVI(X_train_i, X_test_i, mvi_method, final_scaler, df_com_season)

                    final_model = criar_modelo(n_estimators, max_depth, min_samples_leaf, True)
                    final_model.fit(X_train_scaled, y_train_full)
                    y_test_pred = final_model.predict(X_test_scaled)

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
                        "MVI": mvi_method,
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
                        melhor_config = (i, nome_modelo, mvi_method, bal_method)
                        melhor_y_pred = y_test_pred

    # Guardar tabela ordenada por CV_BAcc
    df_res = (
        pd.DataFrame(resultados)
        .sort_values(by="CV_BAcc", ascending=False)
        .reset_index(drop=True)
    )
    df_res.to_csv(PLOTS_FOLDER / "resultados_grid_search.csv", index=False)

    print("\n--- Top 10 Combinações (por CV Balanced Accuracy) ---")
    print(df_res.head(10).to_string(index=False))

    # Relatório e matriz de confusão da melhor combinação
    best_i, nome_modelo, mvi_method, bal_method = melhor_config
    print(
        f"\n--- Melhor Combinação: Thr={best_i} | {nome_modelo} | "
        f"MVI={mvi_method} | Bal={bal_method} ---"
    )
    print("\nClassification Report (Teste 2020):")
    print(classification_report(y_test, melhor_y_pred, zero_division=0))

    cm = confusion_matrix(y_test, melhor_y_pred)
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=True)
    plt.xlabel("Previsto")
    plt.ylabel("Real")
    plt.title(
        f"Melhor Modelo: {nome_modelo} (Thr={best_i})\n"
        f"MVI: {mvi_method} | Bal: {bal_method}"
    )
    plt.tight_layout()
    plt.savefig(PLOTS_FOLDER / "melhor_matriz_confusao.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
