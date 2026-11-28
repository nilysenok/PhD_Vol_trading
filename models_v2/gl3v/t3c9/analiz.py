"""T3, цикл 9: описательная диагностика для `ANALIZ.md` (dev, t⁺ ≤ 2021-12-31; только цели и признаки, потерь моделей нет). `python3 -W ignore -m models_v2.gl3v.t3c9.analiz`."""
from __future__ import annotations

import numpy as np

from models_v2.gl3v.common import data
from models_v2.gl3v.t3c9 import feats

EPS = feats.EPS


def corr(a, b) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    return round(float(np.corrcoef(a[ok], b[ok])[0, 1]), 3)


def main() -> None:
    P = data.load("dev", "mix")
    B = feats.block_targets(P)
    P["yn"], P["yf"] = B["yn"].to_numpy(), B["yf"].to_numpy()
    D = P[P["y22"].notna()]
    print("пар h22:", len(D), "; max|(5yn+17yf)/22 − yc22| =", float(np.abs((5 * D.yn + 17 * D.yf) / 22 - D.yc22).max()))
    print("среднее y22 / среднее yc22 =", round(float(D.y22.mean() / D.yc22.mean()), 4), "; среднее ln y22 − ln yc22 =", round(float((np.log(D.y22 + EPS) - np.log(D.yc22 + EPS)).mean()), 3))
    L = {k: np.log(D[k] + EPS) for k in ("y22", "yc22", "yn", "yf")}
    print("corr ln y22 с yn / yf / yc22:", [corr(L["y22"].to_numpy(), L[k].to_numpy()) for k in ("yn", "yf", "yc22")])
    g = [D.ticker, D.date.dt.year]
    R = {k: (L[k] - L[k].groupby(g).transform("mean")).to_numpy() for k in L}
    print("то же после вычета бумага × год:", [corr(R["y22"], R[k]) for k in ("yn", "yf", "yc22")])
    M = feats.market_features(P)
    imo, rimo = np.log(P["idx_IMOEX_rv_annualized_ma22"].clip(lower=EPS)).to_numpy(), np.log(P["rv_IMOEX"].clip(lower=EPS)).to_numpy()
    print("corr mk_m с ln idx_IMOEX_rv_annualized_ma22 / ln rv_IMOEX:", corr(M["mk_m"].to_numpy(), imo), corr(M["mk_m"].to_numpy(), rimo))
    V = feats.level_features(P)
    for c in ("lv252", "lv504"):
        print(c, "доля конечных:", round(float(V[c].notna().mean()), 3), "; corr с ln rv_q / ln rv_m:", corr(V[c].to_numpy(), np.log(P["rv_q"] + EPS).to_numpy()), corr(V[c].to_numpy(), np.log(P["rv_m"] + EPS).to_numpy()))


if __name__ == "__main__":
    main()
