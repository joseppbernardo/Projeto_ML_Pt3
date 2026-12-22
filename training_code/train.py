'''
python training_code/train.py classification_task2_train.csv (ou .xlsx)

Treino e avaliação do Logistic Regression final, com todos os parâmetros fixos,
que vêm do estudo realizado no ficheiro model_search.py, seguido de retreino
em 100% dos dados e exportação para model.pkl.

'''

import argparse
import joblib
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import OptimizeWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.preprocessing import StandardScaler

from auxiliares import MVI, balance_data, lag_selection, eliminar_col, lag_de

warnings.filterwarnings("ignore", category=OptimizeWarning)

CLUSTERS_DEFAULT = [0, 1, 2, 3, 4, 5]
TARGET = "PN"
JANELAS = [(1, 7), (8, 14), (15, 30), (31, 45)]  # Janelas do lag_selection


def parse_args():
    parser = argparse.ArgumentParser(
        description="Treino de um único modelo Logistic Regression com MVI e balanceamento."
    )
    parser.add_argument("data_path", type=Path, help="Caminho para o ficheiro CSV ou Excel.")
    return parser.parse_args()


def especificacao_lags(cols):
    # Para cada feature criada pelo lag_selection, devolve as colunas de origem
    # Mesma lógica do lag_selection, mas só com nomes de colunas
    cols = list(cols)
    spec = {c: [c] for c in cols if lag_de(c) == 0}
    bases = sorted({re.sub(r"_lag_?\d+$", "", c) for c in cols if "_lag" in c})
    for base in bases:
        for ini, fim in JANELAS:
            fontes = [c for c in cols if re.fullmatch(re.escape(base) + r"_lag_?\d+", c) and ini <= lag_de(c) <= fim]
            if fontes:
                spec[f"{base}_media_{ini}_{fim}"] = fontes
    return spec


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

    # Encoding para o seno dos dias do ano - o cosseno já existe no dataset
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

    # Split temporal por anos: 2013-2019 treino+validação / 2020 teste final
    anos = df["Date"].dt.year
    mask_train_full = anos.between(2013, 2019)
    mask_test = anos == 2020

    X_train_full = X.loc[mask_train_full].copy()
    y_train_full = y.loc[mask_train_full].copy()
    X_test = X.loc[mask_test].copy()
    y_test = y.loc[mask_test].copy()

    # Validação em janela expansiva: 2013-2017 -> val 2018, 2013-2018 -> val 2019
    anos_train = anos.loc[mask_train_full].reset_index(drop=True)
    anos_unicos = sorted(anos_train.unique())
    folds_anuais = [
        (np.where(anos_train < ano_val)[0], np.where(anos_train == ano_val)[0])
        for ano_val in anos_unicos[5:]
    ]

    # Parâmetros fixos
    threshold = 0.8
    mvi_method = "seasonal_average"
    bal_method = "None"
    nome_modelo = "Logistic Regression"

    cv_bacc = []
    cv_f1 = []

    # Colunas escolhidas só com o treino de cada fold
    for train_idx, val_idx in folds_anuais:
        tr_fold = slice(None, len(train_idx))  # o treino são sempre as primeiras linhas
        cols_fold = eliminar_col(X_train_full, tr_fold, threshold)

        X_tr = lag_selection(X_train_full.iloc[train_idx][cols_fold])
        X_val = lag_selection(X_train_full.iloc[val_idx][cols_fold])
        y_tr = y_train_full.iloc[train_idx]
        y_val = y_train_full.iloc[val_idx]

        scaler = StandardScaler()
        X_tr_scaled, X_val_scaled = MVI(X_tr, X_val, mvi_method, scaler, df_com_season)
        X_tr_bal, y_tr_bal, use_cw = balance_data(X_tr_scaled, y_tr, bal_method)

        class_weight = "balanced" if use_cw else None
        clf = LogisticRegression(max_iter=1000, random_state=42, C=0.5, penalty="l1", solver="liblinear", class_weight=class_weight)
        clf.fit(X_tr_bal, y_tr_bal)

        y_val_pred = clf.predict(X_val_scaled)
        cv_bacc.append(balanced_accuracy_score(y_val, y_val_pred))
        cv_f1.append(f1_score(y_val, y_val_pred, average="macro", zero_division=0))

    mean_cv_bacc = float(np.mean(cv_bacc))
    mean_cv_f1 = float(np.mean(cv_f1))

    # Colunas para o modelo de teste: escolhidas com todo o 2013-2019
    tr = slice(None, len(X_train_full))
    cols_to_keep = eliminar_col(X_train_full, tr, threshold)
    X_train_i = lag_selection(X_train_full[cols_to_keep])
    X_test_i = lag_selection(X_test[cols_to_keep])

    # Treino final em 2013-2019 e avaliação em 2020
    final_scaler = StandardScaler()
    X_train_scaled, X_test_scaled = MVI(X_train_i, X_test_i, mvi_method, final_scaler, df_com_season)
    X_train_bal, y_train_bal, use_cw_final = balance_data(X_train_scaled, y_train_full, bal_method)

    class_weight = "balanced" if use_cw_final else None
    final_model = LogisticRegression(max_iter=1000, random_state=42, C=0.76, penalty="l1", solver="liblinear", class_weight=class_weight)
    final_model.fit(X_train_bal, y_train_bal)
    y_test_pred = final_model.predict(X_test_scaled)

    test_bacc = balanced_accuracy_score(y_test, y_test_pred)
    test_f1 = f1_score(y_test, y_test_pred, average="macro", zero_division=0)
    test_prec = precision_score(y_test, y_test_pred, average="macro", zero_division=0)
    test_rec = recall_score(y_test, y_test_pred, average="macro", zero_division=0)

    resumo = {
        "Threshold": threshold,
        "Modelo": nome_modelo,
        "MVI": mvi_method,
        "Balanceamento": bal_method,
        "CV_BAcc": round(mean_cv_bacc, 4),
        "CV_F1": round(mean_cv_f1, 4),
        "Test_BAcc": round(test_bacc, 4),
        "Test_F1": round(test_f1, 4),
        "Test_Precision": round(test_prec, 4),
        "Test_Recall": round(test_rec, 4),
    }

    for key, value in resumo.items():
        print(f"{key}: {value}")

    print("\nClassification Report (Teste 2020):")
    print(classification_report(y_test, y_test_pred, zero_division=0))

    # Retreino final com todos os dados
    tr_full = slice(None, None)
    cols_to_keep_full = eliminar_col(X, tr_full, threshold)
    X_full_i = lag_selection(X[cols_to_keep_full])
    feature_names_final = list(X_full_i.columns)

    deploy_scaler = StandardScaler()
    X_full_scaled, _ = MVI(X_full_i, X_full_i, mvi_method, deploy_scaler, df_com_season)
    X_full_bal, y_full_bal, use_cw_deploy = balance_data(X_full_scaled, y, bal_method)

    class_weight = "balanced" if use_cw_deploy else None
    deploy_model = LogisticRegression(max_iter=2000, random_state=42, C=0.76, penalty="l1", solver="liblinear", class_weight=class_weight)
    deploy_model.fit(X_full_bal, y_full_bal)

    # Guardar o nomes das colunas cujos lags foram usados
    spec = especificacao_lags(cols_to_keep_full)
    input_columns = list(dict.fromkeys(c for fontes in spec.values() for c in fontes))
    col_idx = {c: i for i, c in enumerate(input_columns)}
    feature_source_idx = [[col_idx[c] for c in fontes] for fontes in spec.values()]

    # Guardar seasonal averages calculadas nos dados completos
    seasons_full = df_com_season["Season"].astype(str).str.strip().values
    seasonal_means = X_full_i.groupby(seasons_full).mean()

    modelo_exportado = {
        "feature_names": feature_names_final,
        "input_columns": input_columns,
        "feature_source_idx": feature_source_idx,
        "scaler_mean": np.asarray(deploy_scaler.mean_, dtype=float),
        "scaler_scale": np.asarray(deploy_scaler.scale_, dtype=float),
        "season_names": [str(s) for s in seasonal_means.index],
        "season_means": seasonal_means[feature_names_final].to_numpy(dtype=float),
        "fill_fallback": 0.0,
        "clusters": list(CLUSTERS_DEFAULT),
        "predictor": deploy_model,
        "info": {
            "target": TARGET,
            "threshold": threshold,
            "mvi_method": mvi_method,
            "bal_method": bal_method,
            "classes": [int(c) for c in deploy_model.classes_],
        },
    }

    model_path = Path(__file__).resolve().parent.parent / "best_model" / "model.pkl"
    joblib.dump(modelo_exportado, model_path)

    print(f"Modelo exportado para: {model_path}")


if __name__ == "__main__":
    main()