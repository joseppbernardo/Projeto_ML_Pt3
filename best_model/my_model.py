import joblib
import numpy as np

from pathlib import Path
import sys

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from utils import features, preparar_linha, obter_classe


def load_model(model_path):
    return joblib.load(model_path)


def predict(model, day_and_lag_features_df):
    df = preparar_linha(day_and_lag_features_df, model)
    feats = features(df, model)
    classe = obter_classe(df, feats, model)
   
    return np.array([int(classe)])