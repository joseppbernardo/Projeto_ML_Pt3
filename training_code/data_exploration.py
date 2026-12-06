'''
FICHEIRO DE EXPLORAÇÃO DOS DADOS

Correr com:
python data_exploration.py /caminho/completo/para/o/ficheiro.csv (não está preparado para o xlsx, apenas csv)

'''

import pandas as pd
from pathlib import Path
import argparse


TRAINING_FOLDER = Path(__file__).resolve().parent
MAIN_FOLDER = TRAINING_FOLDER.parent
MODEL_OUTPUT_PATH = MAIN_FOLDER / "best_model"

CLUSTERS_DEFAULT = [0, 1, 2, 3, 4, 5]
TARGET = "PN"


def parse_args():
    parser = argparse.ArgumentParser(description="Treina e avalia modelos de classificação a partir de um ficheiro CSV.")
    parser.add_argument("csv_path", type=Path, help="Caminho para o ficheiro CSV de dados.")
    return parser.parse_args()


def main():
    args = parse_args()
    csv_path = args.csv_path.expanduser().resolve()

    if not csv_path.is_file():
        raise FileNotFoundError(f"Ficheiro CSV não encontrado: {csv_path}")

    # Carregar o ficheiro de dados e tratar das datas (datetime, ordenação e reset dos índices)
    df = pd.read_csv(csv_path)
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=False)
    df = df.sort_values(by="Date", kind="mergesort").reset_index(drop=True)

    # X = Todas as colunas menos a variável target; y = variável target
    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    # Split temporal: 80% (treino + validação para K-Fold CV) / 20% teste
    test_index = int(len(df) * 0.8)

    X_train_full = X.iloc[:test_index].copy()
    y_train_full = y.iloc[:test_index].copy()

    X_test = X.iloc[test_index:].copy()
    y_test = y.iloc[test_index:].copy()


    # ---------- Testes a partir daqui ----------
    

    # Ver as distribuições de cada classe no dataset
    print("Distribuição no treino (80%):")
    print(y_train_full.value_counts().sort_index())

    print("\nDistribuição no teste (20%):")
    print(y_test.value_counts().sort_index())

if __name__ == "__main__":
    main()