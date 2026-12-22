'''
python training_code/test.py classification_task2_train.csv --model best_model/model.pkl
 
Simula o my_model.py linha a linha com os dados de 2020,
sem a coluna PN. A previsão é sempre otimista porque 2020
está no ficheiro de treino.

'''
import argparse
import sys
import time
from pathlib import Path
 
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
 
sys.path.insert(0, str(Path(__file__).resolve().parent))
from best_model import my_model
 
ANO = 2020
 
 
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data_path", type=Path, help="Ficheiro CSV ou Excel.")
    parser.add_argument(
        "--model", type=Path,
        default=Path(__file__).resolve().parent.parent / "best_model" / "model.pkl",
    )
    args = parser.parse_args()
 
    if args.data_path.suffix.lower() in [".xlsx", ".xls"]:
        df = pd.read_excel(args.data_path)
    else:
        df = pd.read_csv(args.data_path)
 
    df["Date"] = pd.to_datetime(df["Date"])
    df = df[df["Date"].dt.year == ANO].sort_values("Date", kind="mergesort").reset_index(drop=True)
    if df.empty:
        raise SystemExit(f"Não há dados de {ANO} no ficheiro.")
 
    y_real = df["PN"].astype(int).to_numpy() if "PN" in df.columns else None
    entrada = df.drop(columns=["PN"], errors="ignore")
 
    model = my_model.load_model(args.model)
    obrigatorias = {"feature_names", "input_columns", "feature_source_idx", "scaler_mean",
                    "scaler_scale", "season_names", "season_means", "fill_fallback",
                    "clusters", "predictor"}
    em_falta = obrigatorias - set(model)
    if em_falta:
        raise SystemExit(f"O model.pkl não tem as chaves: {sorted(em_falta)}")
 
    previsoes = []
    t0 = time.time()
    for i in range(len(entrada)):
        saida = my_model.predict(model, entrada.iloc[[i]])
        assert isinstance(saida, np.ndarray) and saida.shape == (1,), f"shape inválido: {saida.shape}"
        assert np.isfinite(saida).all(), "valor não finito"
        previsoes.append(saida[0])
    dt = time.time() - t0
 
    previsoes = np.array(previsoes)
    print(f"{len(previsoes)} linhas de {ANO} | {dt / len(previsoes) * 1000:.1f} ms por previsão")

    if y_real is not None:
        print(f"Balanced accuracy em {ANO}: {balanced_accuracy_score(y_real, previsoes):.4f}")
 
 
if __name__ == "__main__":
    main()