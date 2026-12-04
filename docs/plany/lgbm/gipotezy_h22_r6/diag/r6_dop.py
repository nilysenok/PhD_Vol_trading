"""Справочные таблицы, добавленные ПОСЛЕ просмотра G1 (не кандидаты, в PIT-выбор и в критерий не входят):
G4 — слои H22-32…H22-36 с γ = 1 без PIT-выбора (отделяет вред самой поправки от того, что PIT-выбор её выключает);
G5 — разбор H22-32 по зёрнам: где γ включился, какой множитель и эффект по годам (почему на зёрнах 43, 44 −1 %, а на базе 0);
C9 — потеря по бумагам: доля М17, число всплесков RV/F > 5 и их доля в потере бумаги.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import r6_gip as G
from r6_lib import K, SEEDS, TICKERS, ql


def forced(k: K) -> pd.DataFrame:
    rows = []
    for hid, (lab, rel, pt) in G.hyp_defs(k).items():
        c = G.mult(k, k.ens, lab, rel, lab if pt else None)
        f = np.where(c == 1.0, k.ens, k.ens * c)
        r = k.row("G4", f"{hid} γ = 1 (после просмотра)", f, "справочно, после просмотра")
        r["ср_|ln c|"] = float(np.abs(np.log(c)).mean())
        rows.append(r)
    return pd.DataFrame(rows)


def h32_seeds(k: K) -> pd.DataFrame:
    lab = G.lab_32(k)
    rows = []
    for name, b in [("ENS.K", k.ens)] + [(f"зерно {s}", k.ens_s[s]) for s in SEEDS]:
        c = G.mult(k, b, lab, True, None)
        f = G.layer(k, b, lab)
        ch = f != b
        for y in range(2017, 2022):
            m = k.yr == y
            cells = {j: float(c[m & (lab == j)].mean()) if (m & (lab == j)).any() else np.nan for j in (0, 1, 2)}
            rows.append({"ряд": name, "год_d": y, "строк_изменено": int((ch & m).sum()),
                         "первая_d_изменения": str(pd.Timestamp(k.D["date"].to_numpy()[ch & m].min()).date()) if (ch & m).any() else "",
                         "c_jn1": cells[0], "c_jn2…5": cells[1], "c_jn6…22": cells[2],
                         "ср_ln_изменения": float(np.log(f[ch & m] / b[ch & m]).mean()) if (ch & m).any() else 0.0,
                         "эффект_года_%": k.eff(f, b, m)})
    return pd.DataFrame(rows)


def by_ticker(k: K) -> pd.DataFrame:
    q = ql(k.rv, k.ens)
    c = k.contrib(k.ens)
    r = k.rv / k.ens
    rows = []
    for t in TICKERS:
        m = k.tk == t
        qt = np.sort(q[m])[::-1]
        n1 = max(1, int(round(m.sum() * 0.01)))
        rows.append({"бумага": t, "строк": int(m.sum()), "QLIKE_бумаги": float(q[m].mean()), "доля_М17": float(c[m].sum() / c.sum()),
                     "всплесков_RV/F>5": int((r[m] > 5).sum()), "доля_потери_бумаги_на_всплесках": float(q[m][r[m] > 5].sum() / q[m].sum()),
                     "доля_потери_бумаги_на_1%_её_худших": float(qt[:n1].sum() / qt.sum()),
                     "QLIKE_без_всплесков": float(q[m][r[m] <= 5].mean()), "ср_e": float(np.log(r[m]).mean())})
    return pd.DataFrame(rows).sort_values("доля_М17", ascending=False).reset_index(drop=True)


def tables(k: K) -> dict:
    return {"G4_gamma1_posle_prosmotra.csv": forced(k), "G5_h32_zerna.csv": h32_seeds(k), "C9_bumagi.csv": by_ticker(k)}
