'''
FICHEIRO DE BASELINE

Correr com:
python baseline.py /caminho/completo/para/o/ficheiro.csv (não está preparado para o xlsx, apenas csv)

Corre Logistic Regression (softmax) com class_weight="balanced" e C=0.1
Train + validation = 80%; Test = 20%
Faz KFold CV com 3 folds (menos do que isso e começam a existir folds sem as classes todas)
Remove todas as colunas com mais de 50% MV, e no resto faz MVI com a seasonal average
Faz one-hot encoding para os clusters

'''

import argparse
import pandas as pd
from pathlib import Path

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    f1_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    classification_report,
)

import warnings
from scipy.optimize import OptimizeWarning
warnings.filterwarnings("ignore", category=OptimizeWarning)

TRAINING_FOLDER = Path(__file__).resolve().parent
MAIN_FOLDER = TRAINING_FOLDER.parent
MODEL_OUTPUT_PATH = MAIN_FOLDER / "best_model"

CLUSTERS_DEFAULT = [0, 1, 2, 3, 4, 5]
TARGET = "PN"


def parse_args():
    parser = argparse.ArgumentParser(description="Treina e avalia modelos de classificação a partir de um ficheiro CSV.")
    parser.add_argument("csv_path", type=Path, help="Caminho para o ficheiro CSV de dados.")
    return parser.parse_args()


# Preenche valores em falta com a média sazonal calculada em X_fit usando a coluna "season"
def fill_seasonal_average(X_fit, seasons_fit, X_target, seasons_target):

    X_out = X_target.copy()
    seasonal_means = X_fit.groupby(seasons_fit).mean()

    for col in X_out.columns:
        if X_out[col].isna().any():
            col_seasonal = seasons_target.map(seasonal_means[col])
            fallback = (0.0)
            X_out[col] = X_out[col].fillna(col_seasonal).fillna(fallback)

    return X_out


def main():
    args = parse_args()
    csv_path = args.csv_path.expanduser().resolve()

    if not csv_path.is_file():
        raise FileNotFoundError(f"Ficheiro CSV não encontrado: {csv_path}")

    # Carregar o ficheiro de dados e tratar das datas (datetime, ordenação e reset dos índices)
    df = pd.read_csv(csv_path)
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=False)
    df = df.sort_values(by="Date", kind="mergesort").reset_index(drop=True)

    # Pd Series com a coluna das estações (para a podermos remover daqui a pouco)
    seasons = df["Season"].astype(str).str.strip()

    # Adicionar o one-hot encoding para os clusters
    if "spatial_cluster" in df.columns:
        cluster_vals = pd.to_numeric(df["spatial_cluster"])

        for cluster in CLUSTERS_DEFAULT:
            df[f"spatial_cluster_{cluster}"] = (cluster_vals == cluster).astype(float)

        df = df.drop(columns=["spatial_cluster"])

    # Remover a coluna da data, ano, mês, dia e season (ok porque já foi guardada em "seasons")
    remover_cols = ["Date", "Year", "Day", "Month", "Season"]
    df = df.drop(columns=[c for c in remover_cols if c in df.columns])

    # X = Todas as colunas menos a variável target; y = variável target
    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    # Split temporal: 80% (treino + validação para K-Fold CV) / 20% teste
    test_index = int(len(df) * 0.8)

    X_train_full = X.iloc[:test_index].copy()
    y_train_full = y.iloc[:test_index].copy()
    seasons_train_full = seasons.iloc[:test_index].copy()

    X_test = X.iloc[test_index:].copy()
    y_test = y.iloc[test_index:].copy()
    seasons_test = seasons.iloc[test_index:].copy()


    # Teste inicial: remover colunas com > 50% missing values (calculado no treino)
    cols_to_keep = X_train_full.columns[X_train_full.isna().mean() <= 0.50]
    X_train_full = X_train_full[cols_to_keep]
    X_test = X_test[cols_to_keep]

    # Preencher missing values no treino e no teste com a seasonal average calculada no treino
    X_train_proc = fill_seasonal_average(X_train_full, seasons_train_full, X_train_full, seasons_train_full)
    X_test_proc = fill_seasonal_average(X_train_full, seasons_train_full, X_test, seasons_test)

    # KFold no conjunto de treino com softmax
    kf = KFold(n_splits=3, shuffle=False)
    cv_f1_macro = []
    cv_bal_acc = []

    for train_idx, val_idx in kf.split(X_train_proc):
        X_tr, X_val = X_train_proc.iloc[train_idx], X_train_proc.iloc[val_idx]
        y_tr, y_val = y_train_full.iloc[train_idx], y_train_full.iloc[val_idx]

        scaler = StandardScaler()
        X_tr_scaled = scaler.fit_transform(X_tr)
        X_val_scaled = scaler.transform(X_val)

        clf = LogisticRegression(max_iter=1000, random_state=42, C=0.1, class_weight="balanced")
        clf.fit(X_tr_scaled, y_tr)

        y_val_pred = clf.predict(X_val_scaled)
        cv_f1_macro.append(f1_score(y_val, y_val_pred, average="macro", zero_division=0))
        cv_bal_acc.append(balanced_accuracy_score(y_val, y_val_pred))

    # Treinar modelo final em todo o conjunto de treino (80%) e avaliar no teste (20%)
    final_scaler = StandardScaler()
    X_train_scaled = final_scaler.fit_transform(X_train_proc)
    X_test_scaled = final_scaler.transform(X_test_proc)

    final_model = LogisticRegression(max_iter=1000, random_state=42, C=0.1, class_weight="balanced")
    final_model.fit(X_train_scaled, y_train_full)

    y_test_pred = final_model.predict(X_test_scaled)

    print("\n--- Avaliação no conjunto de teste (20%) ---")
    print("F1-macro:", round(f1_score(y_test, y_test_pred, average="macro", zero_division=0), 4))
    print("Balanced Accuracy:", round(balanced_accuracy_score(y_test, y_test_pred), 4))
    print("Precision (macro):", round(precision_score(y_test, y_test_pred, average="macro", zero_division=0), 4))
    print("Recall (macro):", round(recall_score(y_test, y_test_pred, average="macro", zero_division=0), 4))
    print("\nClassification Report:\n", classification_report(y_test, y_test_pred, zero_division=0))

if __name__ == "__main__":
    main()
