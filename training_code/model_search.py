import argparse
import itertools
import json
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.optimize import OptimizeWarning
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

from auxiliares import MVI, balance_data, lag_selection, eliminar_col

warnings.filterwarnings("ignore", category=OptimizeWarning)
warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")

TRAINING_FOLDER = Path(__file__).resolve().parent
PLOTS_FOLDER = TRAINING_FOLDER / "plots_resultados"
PLOTS_FOLDER.mkdir(parents=True, exist_ok=True)

CLUSTERS_DEFAULT = [0, 1, 2, 3, 4, 5]
TARGET = "PN"

C_OPTIONS = [0.006, 0.01, 0.1, 0.5]
PENALTY_OPTIONS = ["l1", "l2"]
MULTIPLIER_GRID = [0.5, 0.75, 1.0, 1.25, 1.5]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Grid search com Logistic Regression, MVI, balanceamento e multiplicadores."
    )
    parser.add_argument("data_path", type=Path, help="Caminho para o ficheiro CSV ou Excel.")
    return parser.parse_args()


def criar_modelo(c, p, use_class_weight=False):
    cw = "balanced" if use_class_weight else None
    return LogisticRegression(
        C=c,
        penalty=p,
        solver="liblinear" if p == "l1" else "lbfgs",
        class_weight=cw,
        random_state=42,
        max_iter=2000,
    )


def alinhar_proba(proba, model_classes, target_classes):
    """Garante que as colunas de predict_proba correspondem a target_classes."""
    aligned = np.zeros((proba.shape[0], len(target_classes)), dtype=float)
    col_map = {cls: idx for idx, cls in enumerate(target_classes)}
    for j, cls in enumerate(model_classes):
        if cls in col_map:
            aligned[:, col_map[cls]] = proba[:, j]
    return aligned


def aplicar_multiplicadores(proba, multiplicadores, classes):
    mult_vec = np.array([multiplicadores[c] for c in classes], dtype=float)
    scores = proba * mult_vec
    idx = np.argmax(scores, axis=1)
    return classes[idx]


def procurar_multiplicadores(
    fold_probas,
    fold_ys,
    classes,
    grid=MULTIPLIER_GRID,
    n_passes=3,
    metric="bacc",
):
    """
    Procura multiplicadores por classe usando a média nos folds de validação.
    fold_probas: lista de arrays (n_val_i, n_classes)
    fold_ys: lista de Series/arrays (n_val_i,)
    """
    def score_mult(mult_dict):
        scores = []
        for proba, y_true in zip(fold_probas, fold_ys):
            y_pred = aplicar_multiplicadores(proba, mult_dict, classes)
            if metric == "f1_macro":
                scores.append(f1_score(y_true, y_pred, average="macro", zero_division=0))
            else:
                scores.append(balanced_accuracy_score(y_true, y_pred))
        return float(np.mean(scores))

    base_mult = {c: 1.0 for c in classes}
    best_score = score_mult(base_mult)
    best_mult = dict(base_mult)

    # Caso binário: grelha direta no multiplicador da classe positiva
    if len(classes) == 2:
        neg_cls, pos_cls = classes[0], classes[1]
        for m_pos in grid:
            cand = {neg_cls: 1.0, pos_cls: float(m_pos)}
            s = score_mult(cand)
            if s > best_score:
                best_score = s
                best_mult = cand
        return best_mult, best_score

    # Caso multiclasse: coordinate ascent em várias passagens
    for _ in range(n_passes):
        improved = False
        for cls in classes:
            for m in grid:
                cand = dict(best_mult)
                cand[cls] = float(m)
                # Normaliza para evitar deriva de escala
                max_val = max(cand.values())
                if max_val > 0:
                    cand = {k: v / max_val for k, v in cand.items()}
                s = score_mult(cand)
                if s > best_score + 1e-9:
                    best_score = s
                    best_mult = cand
                    improved = True
        if not improved:
            break

    return best_mult, best_score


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

    angulo = 2 * np.pi * (df["Date"].dt.dayofyear - 1) / 365.25
    df["epoca_sin"] = np.sin(angulo)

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

    anos = df["Date"].dt.year
    print(pd.crosstab(anos, y))
    test_index = int((anos < 2020).sum())
    tr = slice(None, test_index)
    X_train_full = X.iloc[tr].copy()
    y_train_full = y.iloc[tr].copy()
    X_test = X.loc[anos == 2020].copy()
    y_test = y.loc[anos == 2020].copy()

    thresholds = [0.5, 0.7, 0.8]
    mvi_methods = ["seasonal_average"]
    bal_methods = ["None"]
    modelos = [
        (f"LogReg (C={c}, pen={p})", c, p)
        for c in C_OPTIONS
        for p in PENALTY_OPTIONS
    ]

    anos_train = anos.iloc[:test_index].reset_index(drop=True)
    folds_anuais = [
        (np.where(anos_train < ano_val)[0], np.where(anos_train == ano_val)[0])
        for ano_val in [2018, 2019]
    ]

    resultados = []
    melhor_score_cv = -1.0
    melhor_config = None
    melhor_mult = None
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
                for nome_modelo, c, p in modelos:
                    cv_bacc_raw = []
                    cv_f1_raw = []
                    fold_probas = []
                    fold_ys = []

                    for train_idx, val_idx in folds_anuais:
                        # Seleção de colunas apenas com o treino deste fold
                        tr_fold = slice(None, len(train_idx))
                        cols_fold = eliminar_col(X_medias, tr_fold, i)
                        X_tr = X_medias.iloc[train_idx][cols_fold]
                        X_val = X_medias.iloc[val_idx][cols_fold]
                        y_tr = y_train_full.iloc[train_idx]
                        y_val = y_train_full.iloc[val_idx]

                        scaler = StandardScaler()
                        X_tr_scaled, X_val_scaled = MVI(
                            X_tr, X_val, mvi_method, scaler, df_com_season
                        )

                        X_tr_bal, y_tr_bal, use_cw = balance_data(
                            X_tr_scaled, y_tr, bal_method
                        )

                        clf = criar_modelo(c, p, use_cw)
                        clf.fit(X_tr_bal, y_tr_bal)

                        y_val_pred_raw = clf.predict(X_val_scaled)
                        cv_bacc_raw.append(balanced_accuracy_score(y_val, y_val_pred_raw))
                        cv_f1_raw.append(
                            f1_score(y_val, y_val_pred_raw, average="macro", zero_division=0)
                        )

                        proba_val = alinhar_proba(
                            clf.predict_proba(X_val_scaled),
                            clf.classes_,
                            classes_globais,
                        )
                        fold_probas.append(proba_val)
                        fold_ys.append(y_val.to_numpy())

                    # Avaliação dos multiplicadores sem usar o próprio fold:
                    # são escolhidos nos anos anteriores e avaliados no seguinte
                    cv_bacc_mult = []
                    cv_f1_mult = []
                    for k in range(1, len(fold_probas)):
                        mult_k, _ = procurar_multiplicadores(
                            fold_probas[:k],
                            fold_ys[:k],
                            classes_globais,
                            grid=MULTIPLIER_GRID,
                            n_passes=3,
                            metric="bacc",
                        )
                        y_pred_k = aplicar_multiplicadores(
                            fold_probas[k], mult_k, classes_globais
                        )
                        cv_bacc_mult.append(
                            balanced_accuracy_score(fold_ys[k], y_pred_k)
                        )
                        cv_f1_mult.append(
                            f1_score(fold_ys[k], y_pred_k, average="macro", zero_division=0)
                        )
                    mean_cv_bacc_mult = float(np.mean(cv_bacc_mult))

                    # Multiplicadores finais (para o teste): todos os folds
                    mult_otimos, _ = procurar_multiplicadores(
                        fold_probas,
                        fold_ys,
                        classes_globais,
                        grid=MULTIPLIER_GRID,
                        n_passes=3,
                        metric="bacc",
                    )

                    # Treino final até 2019 e avaliação em 2020
                    final_scaler = StandardScaler()
                    X_train_scaled, X_test_scaled = MVI(
                        X_train_i, X_test_i, mvi_method, final_scaler, df_com_season
                    )
                    X_train_bal, y_train_bal, use_cw_final = balance_data(
                        X_train_scaled, y_train_full, bal_method
                    )

                    final_model = criar_modelo(c, p, use_cw_final)
                    final_model.fit(X_train_bal, y_train_bal)

                    proba_test = alinhar_proba(
                        final_model.predict_proba(X_test_scaled),
                        final_model.classes_,
                        classes_globais,
                    )
                    y_test_pred_raw = classes_globais[np.argmax(proba_test, axis=1)]
                    y_test_pred_mult = aplicar_multiplicadores(
                        proba_test, mult_otimos, classes_globais
                    )

                    test_bacc_raw = balanced_accuracy_score(y_test, y_test_pred_raw)
                    test_bacc_mult = balanced_accuracy_score(y_test, y_test_pred_mult)
                    test_f1_mult = f1_score(
                        y_test, y_test_pred_mult, average="macro", zero_division=0
                    )
                    test_prec_mult = precision_score(
                        y_test, y_test_pred_mult, average="macro", zero_division=0
                    )
                    test_rec_mult = recall_score(
                        y_test, y_test_pred_mult, average="macro", zero_division=0
                    )

                    mult_serializavel = {int(k): round(float(v), 4) for k, v in mult_otimos.items()}

                    resultados.append({
                        "Threshold": i,
                        "Modelo": nome_modelo,
                        "MVI": mvi_method,
                        "Balanceamento": bal_method,
                        "CV_BAcc_Raw": round(float(np.mean(cv_bacc_raw[1:])), 4),
                        "CV_BAcc_Mult": round(mean_cv_bacc_mult, 4),
                        "CV_F1_Raw": round(float(np.mean(cv_f1_raw[1:])), 4),
                        "CV_F1_Mult": round(float(np.mean(cv_f1_mult)), 4),
                        "Test_BAcc_Raw": round(test_bacc_raw, 4),
                        "Test_BAcc_Mult": round(test_bacc_mult, 4),
                        "Test_F1_Mult": round(test_f1_mult, 4),
                        "Test_Precision_Mult": round(test_prec_mult, 4),
                        "Test_Recall_Mult": round(test_rec_mult, 4),
                    })

                    if mean_cv_bacc_mult > melhor_score_cv:
                        melhor_score_cv = mean_cv_bacc_mult
                        melhor_config = (i, nome_modelo, mvi_method, bal_method)
                        melhor_mult = mult_serializavel
                        melhor_y_pred = y_test_pred_mult

    df_res = (
        pd.DataFrame(resultados)
        .sort_values(by="CV_BAcc_Mult", ascending=False)
        .reset_index(drop=True)
    )
    df_res.to_csv(PLOTS_FOLDER / "resultados_grid_search.csv", index=False)

    print("\n--- Top 10 Combinações (por CV_BAcc_Mult) ---")
    print(df_res.head(10).to_string(index=False))

    best_i, nome_modelo, mvi_method, bal_method = melhor_config
    print(
        f"\n--- Melhor Combinação: Thr={best_i} | {nome_modelo} | "
        f"MVI={mvi_method} | Bal={bal_method} ---"
    )

    print(f"Mult={melhor_mult}")
    print("\nClassification Report (Teste 2020, com multiplicadores):")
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
        f"MVI: {mvi_method} | Bal: {bal_method} | Mult: {melhor_mult}"
    )
    plt.tight_layout()
    plt.savefig(PLOTS_FOLDER / "melhor_matriz_confusao.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()