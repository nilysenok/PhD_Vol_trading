"""HARJ-CENTR: период до 03.02.2026 для НАЗВАННЫХ клеток (`--period-b ID …`; только посчитанные клетки круга). Якорь 2026 — по правилу `harj_gl3/g3_god2026.py`: обучение — дата пары ≤ 31.12.2024, цель закрыта до 01.01.2026, окно клетки;
панель — основная до 03.02.2026 (`g3_ohrana.read_panel`), год якоря подставляется параметром движка. Числа: М17 периода 2017 — 03.02.2026 (все строки бумаги за период) и М17 строк января–февраля 2026; контроль — М17 2017–2025 на этой панели равно записанному в реестре."""
from __future__ import annotations

import pandas as pd

from models_v2.gl3v.common import data
from models_v2.gl3v.harj_gl3 import g3_god2026 as G, g3_ohrana as O
from models_v2.gl3v.harj_pod import pd_metr as PM

from . import ct_dvizhok as CD, ct_ohrana as OH, ct_reestr as RE, ct_spec as S

YEARS_B = tuple(range(2017, 2027))
FILE = "PERIOD_B.csv"


def one(c: S.Kl, p: pd.DataFrame, n: int) -> list:
    rows = []
    for h in S.HORIZONS:
        got = RE.result(c.id, h, "full")
        if got is None:
            S.die(f"{c.id} h{h}: клетка не посчитана в круге {n} (period-b — только для посчитанных)")
        a, _ = CD.forecast(p, c, h, "full")
        if abs(PM.m17_window(a, "full") - float(got["value"])) > 1e-12:
            S.die(f"{c.id} h{h}: М17 2017–2025 на панели до 03.02.2026 не равно записанному")
        y, info = CD.forecast(p, c, h, "full", years=(S.K.YEAR_2026,))
        G.check_anchor(info, S.K.YEAR_2026)
        y = y[(pd.to_datetime(y["date"]).dt.year == S.K.YEAR_2026) & (pd.to_datetime(y["tp"]) <= S.LIMIT)].reset_index(drop=True)
        OH.guard_frame(y, f"{c.id} h{h} якорь 2026")
        both = pd.concat([a, y], ignore_index=True)
        rows.append({"id": c.id, "h": h, "m17_2017_03022026": PM.m17_years(both, YEARS_B), "m17_yanvar_fevral_2026": PM.m17_years(y, [S.K.YEAR_2026]), "strok_2026": len(y), "zamen_2026": int(y["repl"].sum())})
    return rows


def cmd_period_b(ids: list) -> list:
    if len({i[1:].split(".")[0] for i in ids}) != 1:
        S.die("--period-b: клетки одного круга")
    OH.start()
    with OH.patches():
        OH.check_path(data.FEATURES_DISS)
        p = O.read_panel()
        rows = []
        for cid in ids:
            n = int(cid[1:].split(".")[0])
            c = next((x for x in S.read_cells(n) if x.id == cid), None)
            if c is None:
                S.die(f"{cid}: клетки нет в KLETKI.csv круга {n}")
            rows += one(c, p, n)
    OH.stop()
    if OH.report()["n_forbidden"]:
        S.die(f"открыты запрещённые пути: {OH.report()['forbidden']}")
    n = int(ids[0][1:].split(".")[0])
    f = S.docs(n) / FILE
    old = pd.read_csv(f) if f.exists() else pd.DataFrame()
    new = pd.DataFrame(rows)
    out = pd.concat([old[~old["id"].isin(new["id"])] if len(old) else old, new], ignore_index=True)
    f.write_text(out.to_csv(index=False), encoding="utf-8")
    return [f"{r['id']} h{r['h']}: М17 2017–03.02.2026 {r['m17_2017_03022026']:.6f}; янв.–февр. 2026 {r['m17_yanvar_fevral_2026']:.6f} (строк {r['strok_2026']}, замен {r['zamen_2026']})" for r in rows]
