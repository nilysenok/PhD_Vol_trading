"""Р9-K1X: состав столбцов dev-рядов K1s (разведка формата, только чтение)."""
import k1x_lib as K
import pandas as pd

for n, f in K.SER.items():
    d = pd.read_parquet(K.T4 / f)
    print(n, f, d.shape, list(d.columns), d["tp"].max(), (d["g2"] > 0).sum() if "g2" in d.columns else "-")
    print(d.head(2).to_string())
