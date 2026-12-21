import pandas as pd
import numpy as np
import re

from sklearn.neighbors import  KNeighborsRegressor

import warnings
from scipy.optimize import OptimizeWarning
warnings.filterwarnings("ignore", category=OptimizeWarning)



#Para eliminar colunas com x porcento de missing values ------------------------------------------------------
def eliminar_col(df, tr, max_missing):
    cols = df.columns[df[tr].isna().mean() <= max_missing]
    return cols
#--------------------------------------------------------------------------------


#--------Para fazer uma média por janelas de lags + o lag 0 de cada variável usada----------------------------------------------------------------
def lag_de(col):
    m = re.search(r"_lag_?(\d+)$", col)
    return int(m.group(1)) if m else 0

def lag_selection(X):
    novas = {c: X[c] for c in X.columns if lag_de(c) == 0}
    bases = sorted({re.sub(r"_lag_?\d+$", "", c) for c in X.columns if "_lag" in c})
    for base in bases:
        for ini, fim in [(1, 7), (8, 14), (15, 30), (31, 45)]:
            cols = [c for c in X.columns
                    if re.fullmatch(re.escape(base) + r"_lag_?\d+", c) and ini <= lag_de(c) <= fim]
            if cols:
                novas[f"{base}_media_{ini}_{fim}"] = X[cols].mean(axis=1)
    return pd.DataFrame(novas, index=X.index)

'''
def lag_selection(X):
    cols = [c for c in X.columns if lag_de(c) <= 30]
    return X[cols] #para usar os lags inteiros'''
#-----------------------------------------------------------------------------------------------------------------------------------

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

def MVI(X_train, X_validation, mvi_method, scaler, df):

        # Média
        if mvi_method == "mean":
            train_means = X_train.mean()
            X_train_imp = X_train.fillna(train_means)
            X_validation_imp = X_validation.fillna(train_means)

            X_train_scaled = scaler.fit_transform(X_train_imp)
            X_validation_scaled = scaler.transform(X_validation_imp)

        # Mediana
        elif mvi_method == "median":
            train_medians = X_train.median()
            X_train_imp = X_train.fillna(train_medians)
            X_validation_imp = X_validation.fillna(train_medians)

            X_train_scaled = scaler.fit_transform(X_train_imp)
            X_validation_scaled = scaler.transform(X_validation_imp)

        elif mvi_method == "seasonal_average": 
            seasons = df["Season"].astype(str).str.strip()
            seasons_tr = seasons.loc[X_train.index]
            seasons_va = seasons.loc[X_validation.index]
            X_train_imp = fill_seasonal_average(X_train, seasons_tr, X_train, seasons_tr)
            X_validation_imp = fill_seasonal_average(X_train, seasons_tr, X_validation, seasons_va)

            X_train_scaled = scaler.fit_transform(X_train_imp)
            X_validation_scaled = scaler.transform(X_validation_imp)
            
        # KNN com 10 neighbours
        elif mvi_method == "knn":
            X_train_sc = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns, index=X_train.index)
            X_validation_sc = pd.DataFrame(scaler.transform(X_validation), columns=X_validation.columns, index=X_validation.index)

            X_train_imp = X_train_sc.copy()
            X_validation_imp = X_validation_sc.copy()
            medias_treino = X_train_sc.mean()

            for col in X_train.columns:
                tem_nan_tr = X_train_sc[col].isna().any()
                tem_nan_val = X_validation_sc[col].isna().any()

                if tem_nan_tr or tem_nan_val:
                    linhas_validas_tr = X_train_sc[col].notna()
                    X_fit = X_train_sc.loc[linhas_validas_tr].drop(columns=[col]).fillna(medias_treino)
                    y_fit = X_train_sc.loc[linhas_validas_tr, col]

                    knn_imp = KNeighborsRegressor(n_neighbors=10, weights="distance")
                    knn_imp.fit(X_fit, y_fit)

                    if tem_nan_tr:
                        linhas_nan_tr = X_train_sc[col].isna()
                        X_pred_tr = X_train_sc.loc[linhas_nan_tr].drop(columns=[col]).fillna(medias_treino)
                        X_train_imp.loc[linhas_nan_tr, col] = knn_imp.predict(X_pred_tr)

                    if tem_nan_val:
                        linhas_nan_val = X_validation_sc[col].isna()
                        X_pred_val = X_validation_sc.loc[linhas_nan_val].drop(columns=[col]).fillna(medias_treino)
                        X_validation_imp.loc[linhas_nan_val, col] = knn_imp.predict(X_pred_val)

            X_train_scaled = X_train_imp.to_numpy()
            X_validation_scaled = X_validation_imp.to_numpy()

        # Testar opções de balancing
        return X_train_scaled, X_validation_scaled



def balance_data(X_train_scaled, y_train, bal_method, k_neighbors=5, random_state=42):
    rng = np.random.default_rng(random_state)
    
    # Garantir que os inputs são arrays NumPy
    X = np.asarray(X_train_scaled)
    y = np.asarray(y_train)
    
    classes, counts = np.unique(y, return_counts=True)

    if bal_method == "smote":
        max_count = np.max(counts)
        X_resampled = [X]
        y_resampled = [y]

        for cls, count in zip(classes, counts):
            n_to_generate = max_count - count
            if n_to_generate <= 0:
                continue

            X_cls = X[y == cls]
            n_samples = len(X_cls)
            
            # Caso exista apenas 1 amostra da classe, duplica-a
            if n_samples == 1:
                synthetic = np.repeat(X_cls, n_to_generate, axis=0)
            else:
                k = min(k_neighbors, n_samples - 1)
                
                # Matriz de distâncias euclidianas ao quadrado (apenas NumPy)
                diff = X_cls[:, None, :] - X_cls[None, :, :]
                dist_sq = np.sum(diff ** 2, axis=-1)
                np.fill_diagonal(dist_sq, np.inf)  # Ignorar o próprio ponto
                
                # Índices dos k vizinhos mais próximos
                nn_indices = np.argpartition(dist_sq, kth=k-1, axis=1)[:, :k]

                # Gerar amostras sintéticas por interpolação linear
                base_idx = rng.integers(0, n_samples, size=n_to_generate)
                neighbor_choice = rng.integers(0, k, size=n_to_generate)
                nn_idx = nn_indices[base_idx, neighbor_choice]

                alpha = rng.random((n_to_generate, 1))
                synthetic = X_cls[base_idx] + alpha * (X_cls[nn_idx] - X_cls[base_idx])

            X_resampled.append(synthetic)
            y_resampled.append(np.full(n_to_generate, cls, dtype=y.dtype))

        X_train_final = np.vstack(X_resampled)
        y_train_final = np.concatenate(y_resampled)
        
        # Baralhar os dados finais
        perm = rng.permutation(len(y_train_final))
        X_train_final = X_train_final[perm]
        y_train_final = y_train_final[perm]
        use_cw = False

    elif bal_method == "undersample":
        min_count = np.min(counts)
        selected_indices = []

        for cls in classes:
            cls_indices = np.where(y == cls)[0]
            chosen = rng.choice(cls_indices, size=min_count, replace=False)
            selected_indices.append(chosen)

        selected_indices = np.concatenate(selected_indices)
        rng.shuffle(selected_indices)  # Baralhar os índices selecionados

        X_train_final = X[selected_indices]
        y_train_final = y[selected_indices]
        use_cw = False

    else:
        X_train_final, y_train_final = X, y
        use_cw = True

    return X_train_final, y_train_final, use_cw