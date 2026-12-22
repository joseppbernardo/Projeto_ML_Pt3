"""
escolher melhores lags, usa o modelo da baseline e o método de inputação tb para descobrir
devido à natureza da classificação, usar a correlação de pearson individual acabaria por não ser suficiente «,
então utiliza a ballanced accuracy usando quatro lags diferentes (0, 3, 7, 14, 30, 45) e médias por janela (1-7, 8-14, 15-30, 31-45), escolhendo 
a q tem melhor resultado na validação - acabou por ser a média por janela
   correr no termminal: python training_code/lags_selection.py classification_task2_train.xlsx
"""
from pathlib import Path
import re
import sys
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from scipy.optimize import OptimizeWarning

warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
warnings.filterwarnings("ignore", category=OptimizeWarning)
CLUSTERS_DEFAULT = [0, 1, 2, 3, 4, 5]

pasta_plots = Path(__file__).resolve().parent / "plots_lags"
pasta_plots = Path(__file__).resolve().parent / "plots_lags"
pasta_plots.mkdir(parents=True, exist_ok=True)


df = pd.read_excel(sys.argv[1])
df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date", kind="mergesort").reset_index(drop=True)
seasons = df["Season"].astype(str).str.strip()

if "spatial_cluster" in df.columns:
    cluster_vals = pd.to_numeric(df["spatial_cluster"])
    for cluster in CLUSTERS_DEFAULT:
        df[f"spatial_cluster_{cluster}"] = (cluster_vals == cluster).astype(float)
    df = df.drop(columns=["spatial_cluster"])

# Folds apenas dentro das primeiras 80% das datas; os últimos 20% não são tocados
datas = np.sort(df["Date"].unique())
datas_treino = datas[: int(len(datas) * 0.8)]
folds = list(TimeSeriesSplit(n_splits=5).split(datas_treino))

y = df["PN"].astype(int)
X = df.drop(columns=["PN", "Date", "Year", "Day", "Month", "Season"], errors="ignore")


# Preenche valores em falta com a média sazonal calculada em X_fit
def fill_seasonal_average(X_fit, seasons_fit, X_target, seasons_target):
    seasonal_means = X_fit.groupby(seasons_fit).mean()
    preenchimento = seasonal_means.reindex(seasons_target)
    preenchimento.index = X_target.index
    return X_target.fillna(preenchimento).fillna(0.0)


def lag_de(col):
    m = re.search(r"_lag_?(\d+)$", col)
    return int(m.group(1)) if m else 0


# Candidatas: lags até K, e lag0 + médias por janela
candidatas = {f"lags 0..{k}": X[[c for c in X.columns if lag_de(c) <= k]]
              for k in [0, 3, 7, 14, 30, 45]}
novas = {c: X[c] for c in X.columns if lag_de(c) == 0}
bases = sorted({re.sub(r"_lag_?\d+$", "", c) for c in X.columns if "_lag" in c})
for base in bases:
    for ini, fim in [(1, 7), (8, 14), (15, 30), (31, 45)]:
        cols = [c for c in X.columns
                if re.fullmatch(re.escape(base) + r"_lag_?\d+", c) and ini <= lag_de(c) <= fim]
        if cols:
            novas[f"{base}_media_{ini}_{fim}"] = X[cols].mean(axis=1)
candidatas["médias por janela"] = pd.DataFrame(novas)

classificadores = {
    "Logistic Regression": lambda: LogisticRegression(max_iter=5000, C=0.76,  penalty="l1", solver="liblinear", class_weight="balanced"),
}


def bacc(dados, criar_modelo, tr, va):
    # imputação e escala aprendidas só no treino
    cols = dados.columns[dados[tr].isna().mean() <= 0.50]
    X_tr = fill_seasonal_average(dados.loc[tr, cols], seasons[tr], dados.loc[tr, cols], seasons[tr])
    X_va = fill_seasonal_average(dados.loc[tr, cols], seasons[tr], dados.loc[va, cols], seasons[va])
    scaler = StandardScaler()
    modelo = criar_modelo()
    modelo.fit(scaler.fit_transform(X_tr), y[tr])
    return balanced_accuracy_score(y[va], modelo.predict(scaler.transform(X_va)))


medias = pd.DataFrame(index=list(candidatas), columns=list(classificadores), dtype=float)
erros = medias.copy()
for nome_m, criar in classificadores.items():
    for nome_c, dados in candidatas.items():
        scores = [bacc(dados, criar,
                       df["Date"].isin(datas_treino[i_tr]),
                       df["Date"].isin(datas_treino[i_va])) for i_tr, i_va in folds]
        medias.loc[nome_c, nome_m] = np.mean(scores)
        erros.loc[nome_c, nome_m] = np.std(scores) / np.sqrt(len(scores))
        print(f"{nome_m} | {nome_c}: {np.mean(scores):.3f}", flush=True)

# Modelo com a melhor média; nele, a opção com menos colunas a menos de 1 erro padrão
modelo_final = medias.max().idxmax()
escolha = medias[modelo_final].idxmax()
print(f"\nEscolha: {modelo_final} com {escolha}")

tr = df["Date"].isin(datas_treino)
valor = bacc(candidatas[escolha], classificadores[modelo_final], tr, ~tr)
print(f"BAcc no teste final (20%): {valor:.3f}")

ax = medias.plot.bar(yerr=erros, capsize=3, figsize=(11, 6), rot=30)
ax.axhline(0.25, color="gray", linestyle="--")
ax.set_ylabel("Balanced Accuracy (média dos folds)")
ax.set_title(f"Escolha: {modelo_final}, {escolha}")
plt.tight_layout()
plt.savefig(pasta_plots / "comparacao_lags.png", dpi=150)
plt.show()