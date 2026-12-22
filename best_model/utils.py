import numpy as np
import pandas as pd

def preparar_linha(df, model):
    df = df.iloc[[0]].reset_index(drop=True).copy()

    # Seno dos dias do ano, o cosseno já vem nos dados
    if "Date" in df.columns:
        dias = pd.to_datetime(df["Date"], errors="coerce").dt.dayofyear
        df["epoca_sin"] = np.sin(2 * np.pi * (dias - 1) / 365.25)

    # One-hot dos clusters espaciais
    if "spatial_cluster" in df.columns:
        cluster = pd.to_numeric(df["spatial_cluster"], errors="coerce")
        for c in model["clusters"]:
            df[f"spatial_cluster_{c}"] = (cluster == c).astype(float)

    return df


def features(df, model):
    # Recria as features (lag 0 e médias por janela) a partir das colunas brutas
    cols_brutas = (df.reindex(columns=model["input_columns"]).apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float, copy=True)[0])
    cols_brutas[~np.isfinite(cols_brutas)] = np.nan

    feats = np.full(len(model["feature_source_idx"]), np.nan)
    for j, idx in enumerate(model["feature_source_idx"]):
        valores = cols_brutas[idx]
        valores = valores[~np.isnan(valores)]
        if valores.size:
            feats[j] = valores.mean()
    return feats