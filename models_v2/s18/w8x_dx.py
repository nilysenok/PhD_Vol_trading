"""W8_X: W8_DX — описательные диагностики команд (вне семейства, без поправки, не критерий; план разд. 4 «Общее»).
S: свойство mean_T A = 1 и 0 обрезанных строк T на каждом активном месяце (проверка, отказ при нарушении 1e-12) и записанный ряд = повторный `ws_walk.walk` побитно; m_T, mean ln A на T и на месяце прогноза (диагностика — на месяце прогноза среднее не обязано быть 1).
T: параметры месяца (c, v) из записанного ряда: доля месяцев с |c| < CZERO, |cos| между v соседних месяцев (v канонического знака, ‖v‖ = 1). Только чтение."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.s18 import w8x_cfg as G

COLS = ["team", "series", "refit", "m_T", "dA_T", "nclip_T", "mlnA_T", "mlnA_R", "mA_R", "c", "v1", "v2", "v3", "cos_prev", "c_near_zero"]


def s_levels() -> list:
    from models_v2.s18 import wk_data as WKD
    from models_v2.s18 import wk_walk as WK
    from models_v2.s18 import ws_walk as SW
    D, rows = WK.load(st=WKD.load(WKD.OUT)), []
    for v, spec in SW.VARS.items():
        parts = SW.walk(D, v)
        bad = SW._prop_bad(D, parts)
        if bad:
            raise SystemExit("S %s: свойство уровня нарушено: %s — отказ" % (spec["id"], "; ".join(bad[:5])))
        saved = pd.read_parquet(SW.OUT / (spec["id"] + ".parquet"))
        again = SW.assemble(D, v, parts)
        if not np.array_equal(saved["F"].to_numpy(float), again["F"].to_numpy(float)):
            raise SystemExit("S %s: записанный ряд ≠ повторный walk побитно — отказ" % spec["id"])
        rows += [dict(team="S", series=spec["id"], refit=str(r.refit), m_T=r.m, dA_T=r.dA_T, nclip_T=r.nclip_T, mlnA_T=r.mlnA_T, mlnA_R=r.mlnA_R, mA_R=r.mA_R) for r in SW.levels(D, parts).itertuples()]
    return rows


def t_params(path) -> list:
    a = pd.read_parquet(path)
    g = a[a["active"].astype(bool)].groupby("refit", sort=True).first()
    c, V = g["p4"].to_numpy(float), g[["p5", "p6", "p7"]].to_numpy(float)
    cos = np.r_[np.nan, np.abs(np.sum(V[1:] * V[:-1], axis=1))]
    return [dict(team="T", series=path.stem, refit=str(k), c=c[i], v1=V[i, 0], v2=V[i, 1], v3=V[i, 2], cos_prev=cos[i], c_near_zero="да" if abs(c[i]) < G.CZERO else "нет") for i, k in enumerate(g.index)]


def dx() -> pd.DataFrame:
    return pd.DataFrame(s_levels() + t_params(G.H / "W8/T/W8-T1.parquet"), columns=COLS)
