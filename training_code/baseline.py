'''
FICHEIRO DE BASELINE

Correr com:
python baseline.py /caminho/completo/para/o/ficheiro.csv (não está preparado para o xlsx, apenas csv)

Corre Logistic Regression (softmax) com class_weight="balanced" e C=0.1
Train + validation = 80% das datas; Test = 20%
Faz validação com TimeSeriesSplit com 3 folds, separados por datas
Remove as colunas com mais de 50% MV, e no resto faz MVI com a seasonal average
Faz one-hot encoding para os clusters
'''

import argparse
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
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=OptimizeWarning)
warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")

CLUSTERS_DEFAULT = [0, 1, 2, 3, 4, 5]
TARGET = "PN"


def parse_args():
    parser = argparse.ArgumentParser(description="Treina e avalia modelos de classificação a partir de um ficheiro CSV.")
    parser.add_argument("csv_path", type=Path, help="Caminho para o ficheiro CSV de dados.")
    return parser.parse_args()


# Preenche valores em falta com a média sazonal calculada em X_fit
def fill_seasonal_average(X_fit, seasons_fit, X_target, seasons_target):
    seasonal_means = X_fit.groupby(seasons_fit).mean()
    preenchimento = seasonal_means.reindex(seasons_target)
    preenchimento.index = X_target.index
    return X_target.fillna(preenchimento).fillna(0.0)


# Tudo o que é aprendido (colunas, médias, escala, modelo) vem só do treino
def treinar_e_prever(X_tr, y_tr, s_tr, X_va, s_va):
    cols = X_tr.columns[X_tr.isna().mean() <= 0.50]
    X_tr, X_va = X_tr[cols], X_va[cols]

    X_va = fill_seasonal_average(X_tr, s_tr, X_va, s_va)
    X_tr = fill_seasonal_average(X_tr, s_tr, X_tr, s_tr)

    scaler = StandardScaler()
    clf = LogisticRegression(max_iter=1000, random_state=42, C=0.1, class_weight="balanced")
    clf.fit(scaler.fit_transform(X_tr), y_tr)
    return clf.predict(scaler.transform(X_va))


def main():
    args = parse_args()
    csv_path = args.csv_path.expanduser().resolve()

    if not csv_path.is_file():
        raise FileNotFoundError(f"Ficheiro CSV não encontrado: {csv_path}")

    df = pd.read_csv(csv_path)
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=False)
    df = df.sort_values(by="Date", kind="mergesort").reset_index(drop=True)

    datas_linha = df["Date"].copy()
    seasons = df["Season"].astype(str).str.strip()

    # One-hot encoding dos clusters
    if "spatial_cluster" in df.columns:
        cluster_vals = pd.to_numeric(df["spatial_cluster"])
        one_hot = pd.DataFrame({f"spatial_cluster_{c}": (cluster_vals == c).astype(float)
                                for c in CLUSTERS_DEFAULT})
        df = pd.concat([df.drop(columns=["spatial_cluster"]), one_hot], axis=1)

    remover_cols = ["Date", "Year", "Day", "Month", "Season"]
    df = df.drop(columns=[c for c in remover_cols if c in df.columns])

    X = df.drop(columns=[TARGET])
    y = df[TARGET].astype(int)

    # Split temporal por datas: 80% para treino e validação, 20% para teste
    datas = datas_linha.drop_duplicates().to_numpy()
    datas_train = datas[: int(len(datas) * 0.8)]
    train = datas_linha.isin(datas_train).to_numpy()
    test = ~train

    # Validação temporal: treino sempre anterior à validação
    cv_f1_macro = []
    cv_bal_acc = []

    for i_tr, i_va in TimeSeriesSplit(n_splits=3).split(datas_train):
        tr = datas_linha.isin(datas_train[i_tr]).to_numpy()
        va = datas_linha.isin(datas_train[i_va]).to_numpy()

        pred = treinar_e_prever(X[tr], y[tr], seasons[tr], X[va], seasons[va])
        cv_f1_macro.append(f1_score(y[va], pred, average="macro", zero_division=0))
        cv_bal_acc.append(balanced_accuracy_score(y[va], pred))

    print("\n--- Validação (TimeSeriesSplit) ---")
    print("Balanced Accuracy por fold:", [round(float(v), 4) for v in cv_bal_acc])
    print("Balanced Accuracy média:", round(float(np.mean(cv_bal_acc)), 4))
    print("F1-macro média:", round(float(np.mean(cv_f1_macro)), 4))

    # Modelo final treinado nos 80% e avaliado nos 20%
    y_test = y[test]
    y_test_pred = treinar_e_prever(X[train], y[train], seasons[train], X[test], seasons[test])

    print("\n--- Avaliação no conjunto de teste (20%) ---")
    print("F1-macro:", round(f1_score(y_test, y_test_pred, average="macro", zero_division=0), 4))
    print("Balanced Accuracy:", round(balanced_accuracy_score(y_test, y_test_pred), 4))
    print("Precision (macro):", round(precision_score(y_test, y_test_pred, average="macro", zero_division=0), 4))
    print("Recall (macro):", round(recall_score(y_test, y_test_pred, average="macro", zero_division=0), 4))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_test_pred))
    print("\nClassification Report:\n", classification_report(y_test, y_test_pred, zero_division=0))

    plt.figure(figsize=(6, 4))
    sns.heatmap(confusion_matrix(y_test, y_test_pred), annot=True, fmt="d", cmap="Blues", cbar=True)
    plt.xlabel("Previsto")
    plt.ylabel("Real")
    plt.title("Matriz de Confusão")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()