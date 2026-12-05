"""G6b: анализ обучений g5: доля gain по 234 признакам (хороший / плохой режим), топ-30 внешних хорошего режима, признаки, несущие разницу прогноза режимов
в январе–феврале 2020 (TreeSHAP: средний вклад плохой − хороший), значения этих признаков на датах января–февраля 2020. Только dev."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
import prizn_lib as L  # noqa: E402

M = L.OUT / "models"
GOOD_F3, GOOD_MON = ["A.s42", "A.s43", "A.s44"], ["M_A.s42"]
BAD_F3, BAD_MON = ["B.s42", "J.s42", "R13.s42", "D.s42"], ["M_B.s42"]


def gshare(st: str) -> pd.Series:
    g = pd.read_csv(M / f"{st}.y2020.gain.csv").set_index("признак")["gain"]
    return g / g.sum()


def main() -> None:
    cols = L.feature_cols()
    share = pd.DataFrame({st: gshare(st) for st in GOOD_F3 + GOOD_MON + BAD_F3 + BAD_MON}).loc[cols]
    out = pd.DataFrame({"признак": cols, "gain_хороший_F3_среднее3зерна": share[GOOD_F3].mean(axis=1).values, "gain_хороший_MON_s42": share["M_A.s42"].values,
                        "gain_плохой_F3_среднее4": share[BAD_F3].mean(axis=1).values, "gain_плохой_MON_s42": share["M_B.s42"].values})
    for st in GOOD_F3 + GOOD_MON + BAD_F3 + BAD_MON:
        out[f"gain_{st}"] = share[st].values
    out["ранг_хороший_F3"] = out["gain_хороший_F3_среднее3зерна"].rank(ascending=False).astype(int)
    out.to_csv(L.OUT / "G6_gain_234.csv", index=False, encoding="utf-8")
    ext = out[~out["признак"].isin(L.OWN)].sort_values("gain_хороший_F3_среднее3зерна", ascending=False)
    top30 = ext.head(30)
    top30.to_csv(L.OUT / "G6_top30_vneshnie_gain.csv", index=False, encoding="utf-8")
    print("доля gain собственных 23 / внешних 211 (хороший F3):", round(out[out["признак"].isin(L.OWN)]["gain_хороший_F3_среднее3зерна"].sum(), 4), round(ext["gain_хороший_F3_среднее3зерна"].sum(), 4))
    print(top30[["признак", "gain_хороший_F3_среднее3зерна", "gain_хороший_MON_s42", "gain_плохой_F3_среднее4", "ранг_хороший_F3"]].to_string(index=False))
    # --- SHAP: средний вклад по строкам января–февраля 2020 ---
    sh = {st: np.load(M / f"{st}.y2020.shap_JanFeb.npy") for st in GOOD_F3 + GOOD_MON + BAD_F3 + BAD_MON}
    mean = {st: v[:, :-1].mean(axis=0) for st, v in sh.items()}  # без смещения (последний столбец)
    shift = {st: float(v.sum(axis=1).mean()) for st, v in sh.items()}
    base = mean["A.s42"]
    rows = []
    for st in BAD_F3:
        d = mean[st] - base
        rows.append(pd.Series(d, index=cols, name=st))
    D = pd.DataFrame(rows).T
    dmon = pd.Series(mean["M_B.s42"] - mean["M_A.s42"], index=cols, name="MON")
    D["среднее_плохих_F3"] = D.mean(axis=1)
    D["MON_B−A"] = dmon
    tot = {st: float((sh[st].sum(axis=1) - sh["A.s42"].sum(axis=1)).mean()) for st in BAD_F3}
    print("сдвиг среднего ln-прогноза (плохой − хороший s42) на строках янв–фев 2020:", {k: round(v, 4) for k, v in tot.items()}, "MON:", round(float((sh["M_B.s42"].sum(axis=1) - sh["M_A.s42"].sum(axis=1)).mean()), 4))
    D["сумма_|вклада|_ранг"] = D["среднее_плохих_F3"].abs().rank(ascending=False).astype(int)
    D.insert(0, "признак", cols)
    D["группа_own"] = D["признак"].isin(L.OWN)
    D.to_csv(L.OUT / "G6_razlichie_rezhimov_shap.csv", index=False, encoding="utf-8")
    top = D.sort_values("среднее_плохих_F3", key=np.abs, ascending=False).head(15)
    print(top[["признак", "среднее_плохих_F3", "MON_B−A", "B.s42", "J.s42", "R13.s42", "D.s42"]].round(4).to_string(index=False))
    gsum = D.assign(g=D["признак"].map(lambda c: "own" if c in L.OWN else ("idx" if c.startswith(("rv_", "close_", "idx_")) else ("yahoo" if c.startswith("yahoo_") or c in L.YAHOO else "macro"))))
    print("вклад в сдвиг по группам (сумма среднего по плохим F3):", gsum.groupby("g")["среднее_плохих_F3"].sum().round(4).to_dict())
    # --- значения топ-признаков на датах января–февраля 2020 ---
    pit = L.matrix_ext([c for c in top["признак"] if c not in L.OWN])
    jf = pit.loc["2020-01-02":"2020-02-28"]
    vals = pd.DataFrame({"min": jf.min(), "среднее": jf.mean(), "max": jf.max(), "2020-01-15": pit.loc["2020-01-15"], "2020-02-14": pit.loc["2020-02-14"], "2020-02-27": pit.loc["2020-02-27"],
                         "среднее_2018": pit.loc["2018-01-01":"2018-12-31"].mean()})
    vals.to_csv(L.OUT / "G6_znacheniya_top_yanv_fev_2020.csv", encoding="utf-8")
    print(vals.round(4).to_string())


if __name__ == "__main__":
    main()
