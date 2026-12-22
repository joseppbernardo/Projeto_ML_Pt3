import argparse
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.optimize import OptimizeWarning
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from auxiliares import MVI, lag_selection, eliminar_col

warnings.filterwarnings("ignore", category=OptimizeWarning)
warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")

TRAINING_FOLDER = Path(__file__).resolve().parent
PLOTS_FOLDER = TRAINING_FOLDER / "plots_resultados"
PLOTS_FOLDER.mkdir(parents=True, exist_ok=True)

CLUSTERS_DEFAULT = [0, 1, 2, 3, 4, 5]
TARGET = "PN"

MVI_METHODS = ["mean",  "seasonal_average", "knn"]

MODELOS = [
    ("LogReg (C=0.006, pen=l2)", MVI_METHODS, LogisticRegression(C=0.006, penalty="l2", solver="lbfgs", class_weight="balanced", random_state=42, max_iter=2000)),
    ("SVM (C=10, gamma=0.01)", MVI_METHODS, SVC(C=1, gamma=0.001, kernel="rbf", class_weight="balanced", random_state=42, max_iter=-1)),
    ("HGB (lr=0.05, iter=200, depth=None)", [None], HistGradientBoostingClassifier(learning_rate=0.05, max_iter=200, max_depth=None, class_weight="balanced", random_state=42)),
    ("RF (n=200, depth=10)", MVI_METHODS, RandomForestClassifier(n_estimators=300, max_depth=8,min_samples_leaf=5, class_weight="balanced", random_state=42, n_jobs=-1)),
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Grid search com LR, SVM, HGB e Random Forest, MVI e thresholds."
    )
    parser.add_argument("data_path", type=Path, help="Caminho para o ficheiro CSV ou Excel.")
    return parser.parse_args()


def main():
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
    #adição do seno como feature
    angulo = 2 * np.pi * (df["Date"].dt.dayofyear - 1) / 365.25
    df["epoca_sin"] = np.sin(angulo)
    #one hot encoding dos clusters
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
    classes_globais = np.sort(y.unique())

    #definiçºao de folds anuais p a validação cruzada, é utilizada uma janela expansiva, 2020 fica para teste apenas
    anos = df["Date"].dt.year
    print(pd.crosstab(anos, y))
    test_index = int((anos < 2020).sum())
    tr = slice(None, test_index)
    y_train_full = y.iloc[tr].copy()
    y_test = y.loc[anos == 2020].copy()

    #são testados 3 percentagens de threshold para eliminar colunas com x% de missing values
    thresholds = [0.5, 0.7, 0.8]
    bal_methods = ["None"]

    #definição da janela expansora
    anos_train = anos.iloc[:test_index].reset_index(drop=True)
    folds_anuais = [
        (np.where(anos_train < ano_val)[0], np.where(anos_train == ano_val)[0])
        for ano_val in [2018, 2019]
    ]

    resultados = []
    melhor_score_cv = -1.0
    melhor_config = None
    melhor_y_pred = None

    total = len(thresholds) * len(bal_methods) * sum(len(mvis) for _, mvis, _ in MODELOS)
    print(f"\nA correr {total} combinações...\n")

    #são calculadas janelas de média com os lags, antes de os remover no loop
    X_medias = lag_selection(X)  # médias primeiro, com todos os lags

    for i in thresholds:
        cols_to_keep = eliminar_col(X_medias, tr, i) #função q elimina as colunas q contenham a cima de i% de missing values
        X_train_i = X_medias.iloc[tr][cols_to_keep]
        X_test_i = X_medias.loc[anos == 2020][cols_to_keep]

        for nome_modelo, mvis_modelo, modelo_base in MODELOS:
            for mvi_method in mvis_modelo:
                mvi_label = mvi_method if mvi_method is not None else "None"

                for bal_method in bal_methods:
                    cv_bacc = []
                    cv_f1 = []

                    for train_idx, val_idx in folds_anuais:
                        # Seleção de colunas apenas com o treino deste fold
                        tr_fold = slice(None, len(train_idx))
                        cols_fold = eliminar_col(X_medias, tr_fold, i)
                        X_tr = X_medias.iloc[train_idx][cols_fold]
                        X_val = X_medias.iloc[val_idx][cols_fold]
                        y_tr = y_train_full.iloc[train_idx]
                        y_val = y_train_full.iloc[val_idx]

                        if mvi_method is not None:
                            scaler = StandardScaler()
                            X_tr_scaled, X_val_scaled = MVI(
                                X_tr, X_val, mvi_method, scaler, df_com_season
                            )
                        else:
                            X_tr_scaled, X_val_scaled = X_tr, X_val

                        clf = clone(modelo_base)
                        clf.fit(X_tr_scaled, y_tr)

                        y_val_pred = clf.predict(X_val_scaled)
                        cv_bacc.append(balanced_accuracy_score(y_val, y_val_pred))
                        cv_f1.append(
                            f1_score(y_val, y_val_pred, average="macro", zero_division=0)
                        )

                    mean_cv_bacc = float(np.mean(cv_bacc))
                    mean_cv_f1 = float(np.mean(cv_f1))

                    # Treino final até 2019 e avaliação em 2020
                    if mvi_method is not None:
                        final_scaler = StandardScaler()
                        X_train_scaled, X_test_scaled = MVI(
                            X_train_i, X_test_i, mvi_method, final_scaler, df_com_season
                        )
                    else:
                        X_train_scaled, X_test_scaled = X_train_i, X_test_i

                    final_model = clone(modelo_base)
                    final_model.fit(X_train_scaled, y_train_full)

                    y_test_pred = final_model.predict(X_test_scaled)

                    test_bacc = balanced_accuracy_score(y_test, y_test_pred)
                    test_f1 = f1_score(
                        y_test, y_test_pred, average="macro", zero_division=0
                    )
                    test_prec = precision_score(
                        y_test, y_test_pred, average="macro", zero_division=0
                    )
                    test_rec = recall_score(
                        y_test, y_test_pred, average="macro", zero_division=0
                    )

                    resultados.append({
                        "Threshold": i,
                        "Modelo": nome_modelo,
                        "MVI": mvi_label,
                        "Balanceamento": bal_method,
                        "CV_BAcc": round(mean_cv_bacc, 4),
                        "CV_F1": round(mean_cv_f1, 4),
                        "Test_BAcc": round(test_bacc, 4),
                        "Test_F1": round(test_f1, 4),
                        "Test_Precision": round(test_prec, 4),
                        "Test_Recall": round(test_rec, 4),
                    })

                    if mean_cv_bacc > melhor_score_cv:
                        melhor_score_cv = mean_cv_bacc
                        melhor_config = (i, nome_modelo, mvi_label, bal_method)
                        melhor_y_pred = y_test_pred

    df_res = (
        pd.DataFrame(resultados)
        .sort_values(by="CV_BAcc", ascending=False)
        .reset_index(drop=True)
    )
    df_res.to_csv(PLOTS_FOLDER / "resultados_grid_search.csv", index=False)

    print("\n--- Top 10 Combinações (por CV_BAcc) ---")
    print(df_res.head(10).to_string(index=False))

    best_i, nome_modelo, mvi_method, bal_method = melhor_config
    print(
        f"\n--- Melhor Combinação: Thr={best_i} | {nome_modelo} | "
        f"MVI={mvi_method} | Bal={bal_method} ---"
    )

    print("\nClassification Report (Teste 2020):")
    print(classification_report(y_test, melhor_y_pred, zero_division=0))

    cm = confusion_matrix(y_test, melhor_y_pred, labels=classes_globais)
    plt.figure(figsize=(6, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=True,
        xticklabels=classes_globais,
        yticklabels=classes_globais,
    )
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
