"""HARJ-CENTR, К6: ряды посчитанной клетки для пакетов по версии (`harj_itog2.i2_komanda --versiya`, `harj_gl3.g3_komanda --versiya`). `--ryady ID --out КАТАЛОГ` кладёт в каталог
`ID.h{1,5,22}.full.parquet` и `ID.T2019_h{1,5,22}.parquet` — побайтные копии рядов клетки (`data/regen/gl3v/HARJ/CENTR/K<N>/`), сверенные по `series_sha` с `STUPENI.csv` круга, —
и `ID.Y2026_h{1,5,22}.parquet` — прогнозы 2026 года с датой цели не позже 03.02.2026 (якорь 2026 по правилу `g3_god2026.py`, как в `--period-b`; считается заново, под аудитом открытий).
Контроль: М17 2017–2025 копий равно записанному в `STUPENI.csv`; М17 2017 — 03.02.2026 равно записанному в `K<N>/PERIOD_B.csv` (если файл есть). Новых клеток не считается, реестр не меняется."""
from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd

from models_v2.gl3v.common import data
from models_v2.gl3v.harj_gl3 import g3_god2026 as G, g3_ohrana as O
from models_v2.gl3v.harj_pod import pd_metr as PM

from . import ct_dvizhok as CD, ct_ohrana as OH, ct_spec as S

TOL = 1e-12


def y2026(c: S.Kl, p: pd.DataFrame, h: int) -> pd.DataFrame:
    y, info = CD.forecast(p, c, h, "full", years=(S.K.YEAR_2026,))
    G.check_anchor(info, S.K.YEAR_2026)
    y = y[(pd.to_datetime(y["date"]).dt.year == S.K.YEAR_2026) & (pd.to_datetime(y["tp"]) <= S.LIMIT)].reset_index(drop=True)
    OH.guard_frame(y, f"{c.id} h{h} якорь 2026")
    return y


def collect(cid: str, dest: Path) -> list:
    n = int(cid[1:].split(".")[0])
    c = next((x for x in S.read_cells(n) if x.id == cid), None)
    st = pd.read_csv(S.docs(n) / "STUPENI.csv")
    st = st[st["id"] == cid]
    if c is None or st.empty:
        S.die(f"{cid}: клетки нет в KLETKI.csv или STUPENI.csv круга {n}")
    st, out = st.iloc[0], []
    dest.mkdir(parents=True, exist_ok=True)
    src = {h: (S.series_path(c, h, "full", n), S.test_path(c, h, n)) for h in S.HORIZONS}
    for h, (sf, stt) in src.items():
        for kind, f, col in (("full", sf, f"sha_full_h{h}"), ("тест 2019", stt, f"sha_test2019_h{h}")):
            if CD.series_sha(pd.read_parquet(f)) != st[col]:
                S.die(f"{cid} h{h} {kind}: sha ряда не равна записанной в STUPENI.csv")
            shutil.copyfile(f, dest / f.name)
            out.append(f"{f.name}: sha ряда = STUPENI.csv")
        if abs(PM.m17_window(pd.read_parquet(sf), "full") - float(st[f"full_h{h}"])) > 5e-7:
            S.die(f"{cid} h{h}: М17 2017–2025 копии не равно STUPENI.csv")
    OH.start()
    with OH.patches():
        OH.check_path(data.FEATURES_DISS)
        p = O.read_panel()
        for h in S.HORIZONS:
            y = y2026(c, p, h)
            y.to_parquet(dest / f"{cid}.Y2026_h{h}.parquet", index=False)
            m = PM.m17_years(pd.concat([pd.read_parquet(src[h][0]), y], ignore_index=True), tuple(range(2017, 2027)))
            pb = S.docs(n) / "PERIOD_B.csv"
            if pb.exists():
                rec = pd.read_csv(pb)
                rec = rec[(rec["id"] == cid) & (rec["h"] == h)]
                if len(rec) and abs(float(rec.iloc[0]["m17_2017_03022026"]) - m) > TOL:
                    S.die(f"{cid} h{h}: М17 до 03.02.2026 по копиям рядов не равно записанному в PERIOD_B.csv")
            out.append(f"{cid}.Y2026_h{h}: строк {len(y)}, замен {int(y['repl'].sum())}, М17 2017 — 03.02.2026 {m:.6f}")
    OH.stop()
    if OH.report()["n_forbidden"]:
        S.die(f"открыты запрещённые пути: {OH.report()['forbidden']}")
    return out
