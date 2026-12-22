import joblib
import numpy as np

from pathlib import Path
import sys

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from utils import features, preparar_linha


def load_model(model_path):
    return joblib.load(model_path)


def predict(model, day_and_lag_features_df):
    df = preparar_linha(day_and_lag_features_df, model)
    feats = features(df, model)

    # Imputação pela seasonal average
    medias = np.full_like(feats, np.nan)
    if "Season" in df.columns:
        epoca = str(df["Season"].iloc[0]).strip()
        if epoca in model["season_names"]:
            medias = model["season_means"][model["season_names"].index(epoca)]
    feats = np.where(np.isnan(feats), medias, feats)
    feats = np.where(np.isnan(feats), model["fill_fallback"], feats)

    x = (feats - model["scaler_mean"]) / model["scaler_scale"]
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).reshape(1, -1)

    classe = model["predictor"].predict(x)[0]
    return np.array([int(classe)])