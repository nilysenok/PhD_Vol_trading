"""Общие средства тестов st30 (К9-Л3): синтетический пакет ступеней, где r = rv / f задан на строке, поэтому потеря QLIKE (r − ln r − 1) известна заранее; временная папка круга 8."""
from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data
from models_v2.gl3v.xgbtik import otchet_popytki as P, st27_stages as S27, st30_kandidaty as K, st30_reestr as RE

TICKERS = list(data.TICKERS)
DAYS = ((3, 1), (6, 15), (9, 15))
FORMS = ("exp", "T2c30")
F2 = 0.9  # форма T2c30: f = 0,9 · f(exp)
GOALS = {"full": {1: 0.390, 5: 0.930, 22: 1.100}, "test2019": {1: 0.270, 5: 0.385, 22: 0.459}, "full_plus": {5: 0.700, 22: 0.855}}
HARJ_R = {1: 1.5, 5: 1.5, 22: 1.5}
DEC_TP = pd.Timestamp("2026-01-05")


def L(r: float) -> float:
    return r - np.log(r) - 1.0


def expected(r_all: float, r19: float, r_dec: float) -> dict:
    """Известный ответ на одну бумагу (17 одинаковых): по 3 строки в год 2017–2025, 2019 с r19, плюс строка 30.12.2025 с r_dec (только в А)."""
    b = (24 * L(r_all) + 3 * L(r19)) / 27
    return {"full_a": (27 * b + L(r_dec)) / 28, "full_b": b, "t19": L(r19), "dev": (12 * L(r_all) + 3 * L(r19)) / 15}


def rows_for(r_all: float, r19: float, r_dec: float, window: str) -> pd.DataFrame:
    """Строки ячеек (как файл якорей): конец декабря 2025 — без rv и tdate."""
    recs = []
    for t in TICKERS:
        for y in range(2017, 2026):
            for m, d in DAYS:
                r, date = (r19 if y == 2019 else r_all), pd.Timestamp(y, m, d)
                recs.append((t, date, date + pd.Timedelta(days=1), 1.0, 0.0, np.log(1.0 / r)))
        recs.append((t, pd.Timestamp(2025, 12, 30), pd.NaT, np.nan, np.nan, np.log(1.0 / r_dec)))
    d = pd.DataFrame(recs, columns=["ticker", "date", "tdate", "rv", "y", "yhat"])
    d["s2_tr"] = d["s2_val"] = 0.0
    if window == "dev":
        d = d[(d["date"].dt.year <= 2021) & (d["tdate"] <= pd.Timestamp("2021-12-31"))]
    return d.reset_index(drop=True)


def frames(stage: str, rows: pd.DataFrame) -> dict:
    f = np.exp(rows["yhat"].to_numpy())
    return {n: pd.DataFrame({"date": rows["date"], "ticker": rows["ticker"], "rv": rows["rv"], "f": f * m}) for n, m in (("exp", 1.0), ("T2c30", F2))}


def new_targets() -> pd.DataFrame:
    return pd.DataFrame({"ticker": TICKERS, "date": pd.Timestamp(2025, 12, 30), "tp": DEC_TP, "rv": 1.0})


def harj_series(h: int) -> pd.DataFrame:
    d = rows_for(HARJ_R[h], HARJ_R[h], HARJ_R[h], "full")
    d, _, _ = RE.fill_targets(d, new_targets())
    d["f"] = np.exp(d["yhat"])
    return d[["date", "ticker", "rv", "f", "tdate"]]


def make_package(spec: dict | None = None, *, cands: list | None = None, unready=(), forms=FORMS, frames_fn=frames, name="fake") -> RE.Package:
    """Пакет по кандидатам (по умолчанию круга 8): spec {(ступень, h): (r_all, r19, r_dec)} (по умолчанию r = 1,02); unready — {(ступень, h)} с неполным числом ячеек."""
    cands, hs = cands or K.candidates_k8(), {}
    for r in cands:
        hs.setdefault(r["stupen"], set()).add(int(r["h"]))
    for s in hs:  # горизонты пакета круга 8 шире файла кандидатов (T25ku25 — h5 и h22), как у st27_stages.ST27
        hs[s] |= set(S27.ST27.get(s, {}).get("hs", ()))
    spec = spec or {}

    def rows(stage, h, window):
        d = rows_for(*spec.get((stage, h), (1.02, 1.02, 1.02)), window)
        return d if window == "dev" else RE.fill_targets(d, new_targets())[0]

    return RE.Package(name, {s: {"hs": tuple(sorted(v))} for s, v in hs.items()}, lambda s, h: (0 if (s, h) in unready else 459, 459), lambda s, h: tuple(forms),
                      frames=frames_fn, rows=rows, harj=harj_series)


def write_world(tmp_path, goals: dict | None = None, pkg: RE.Package | None = None, krug: int = 8, cands: list | None = None):
    """Временная папка круга (KANDIDATY, CELI, TSELI, файл старой опоры, POPYTKI с двумя прежними строками); возвращает (ctx, пакет), пакет — в реестре (подмена `RE.PACKAGES` — на вызывающем)."""
    from models_v2.gl3v.xgbtik import st26_metrika as MK
    g = goals or GOALS
    d, d8 = tmp_path / f"krug_{krug}", tmp_path / "krug_8"
    d.mkdir(parents=True, exist_ok=True)
    d8.mkdir(exist_ok=True)
    (d / "KANDIDATY.csv").write_text(K.csv_text(cands or K.candidates_k8()), encoding="utf-8")
    harj = {h: round(MK.metrics_frame(harj_series(h))["full_a"], 4) for h in (1, 5, 22)}
    lines = ["id,h,value,source"] + [f"{i},{h},{v},t" for i in ("full", "test2019", "full_plus") for h, v in g[i].items()]
    lines += [f"harj_k14_full,{h},{v},t" for h, v in harj.items()] + [f"harj_2019_otdelno,{h},0.3,t" for h in (1, 5, 22)]
    (d / f"CELI_K{krug}.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (tmp_path / "TSELI.csv").write_text("id,h,value,source\n" + "\n".join(f"{i},{h},{v},t" for i in ("full", "test2019") for h, v in g[i].items()) + "\n", encoding="utf-8")
    (d8 / "STARAYA_OPORA_DVA_CHTENIYA.csv").write_text("kod,h,stupen,forma,okno,A,B,cel,otkl_A_pct,status\n" + "\n".join(
        f"{k},{h},T12_18gp12,T2c30,{w},0.38,0.381,0.39,-2.5,взята" for k, h in (("П1", 1), ("П2", 5), ("П3", 22), ("П4", 22)) for w in ("full", "2019")) + "\n", encoding="utf-8")
    old = ["popytka;krug;stupen;forma;data_vremya;okna_otkryty;sha_vhodov;sha_koda;reshenie_vladeltsa",
           "1;7;OLD;exp;05.12.2026 20:00:00;full 2017-2025; 2019;a;b;да, 05.12.2026", "2;7;OLD;T2c30;05.12.2026 20:00:00;full 2017-2025; 2019;a;b;да, 05.12.2026"]
    (tmp_path / "POPYTKI.csv").write_text("\n".join(old[:1] + [x.replace("full 2017-2025; 2019", '"full 2017-2025; 2019"') for x in old[1:]]) + "\n", encoding="utf-8")
    ctx = P.Ctx(cells=tmp_path / "cells", doc=tmp_path, tseli=tmp_path / "TSELI.csv", now=lambda: datetime(2026, 12, 7, 19, 0, 0), shas=lambda: ("a" * 64, "b" * 64))
    return ctx, pkg or make_package()


def snapshot(ctx: P.Ctx) -> tuple:
    return tuple(p.read_bytes() if p.exists() else b"" for p in (ctx.popytki, ctx.prosmotry))
