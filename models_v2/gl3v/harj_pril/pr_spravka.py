"""HARJ-PRIL: справочный счёт для `P_z_irao.md` — шесть чисел новой базовой K14 БЕЗ исключения дефектных пар IRAO (20.01.2015) из обучения. Не круг отбора и не клетка реестра: реестр и счётчики отбора (`CENTR/SCHET.json`) не трогаются.
Движок — `harj_centr.ct_dvizhok` (не правится; `forecast(..., excl=False)`); отдельный прогон теста 2019 — копия `ct_dvizhok.run_test` с переключателем `excl` (при `excl=True` побитно равна движку — контроль в самом счёте).
Охрана дат — та же (`ct_ohrana.guard_panel` внутри движка и `guard_frame` на каждый ряд). Результат — `PRILOZHENIE/SCHET_SPRAVKA.json` (числа, sha рядов, число просмотров) и ряды в `data/regen/gl3v/HARJ/PRIL/`."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from models_v2.gl3v.harj_centr import ct_dvizhok as CD, ct_metr as M, ct_ohrana as OH, ct_shagi as SH, ct_spec as S
from models_v2.gl3v.harj_k3 import k3_dvizhok as D
from models_v2.gl3v.harj_pod import pd_dvizhok as E, pd_spec as P

from . import pr_src as R

FILE = R.PRIL / "SCHET_SPRAVKA.json"
H = R.H


def cell() -> S.Kl:
    forma, lagi, w, k = S.key_of_id(R.BASE)
    return S.Kl(R.BASE, forma, lagi, w, k)


def test_frame(p: pd.DataFrame, c: S.Kl, h: int, excl: bool) -> pd.DataFrame:
    """Отдельный прогон теста 2019 (копия `CD.run_test`; `excl=False` — без исключения дефектных пар из обучения)."""
    OH.guard_panel(p)
    X, ok, yt, date, tp, tk, base = CD._inputs(p, c, h, excl)
    m = E.train_mask(c, pd.Timestamp(P.TEST_YEAR, 1, 1), date, base) & (date >= np.datetime64(pd.Timestamp(P.TRAIN_START))) & (tp <= np.datetime64(pd.Timestamp(P.TRAIN_END)))
    E.split_check(c, date, tp, m)
    tr, yr = np.flatnonzero(m), p["date"].dt.year.to_numpy()
    te = np.flatnonzero(np.isin(yr, (P.VAL_YEAR, P.TEST_YEAR)) & np.isfinite(p[f"y{h}"].to_numpy(dtype=float)))
    assert ok[te].all(), "в тесте есть строки с неполными окнами"
    rows = []
    for t in S.TICKERS:
        j, z, repl, zraw, meta = CD.fit_ticker(X, yt, tr, te, tk, t, c, "test2019")
        rows.append(CD.frame(p, j, z, repl, zraw, meta, c, h, yr[j], "test2019", date, tp, tk))
    return pd.concat(rows, ignore_index=True).sort_values(["ticker", "date"], kind="stable").reset_index(drop=True)


def series(p: pd.DataFrame, c: S.Kl, excl: bool) -> dict:
    """{('full'|'t2019', h): кадр}; ряды проходят охрану дат."""
    out = {}
    for h in H:
        out[("full", h)] = CD.forecast(p, c, h, "full", excl=excl)[0]
        out[("t2019", h)] = test_frame(p, c, h, excl)
    for k, fr in out.items():
        OH.guard_frame(fr, f"справочный счёт {k}")
    return out


def numbers(fr: dict) -> dict:
    return {"full": {str(h): M.m17_full(fr[("full", h)]) for h in H}, "t2019": {str(h): M.m17_test(fr[("t2019", h)]) for h in H}}


def pairs(p: pd.DataFrame, c: S.Kl) -> dict:
    """Дефектные пары (с целью и полными окнами): всего и среди строк оценки 2017–2025 (обязано быть 0): `k3_dvizhok.defect_flags` движка."""
    X, ok = CD.design(p, c)
    days, ev = D.scan_days(p), p["date"].dt.year.between(2017, 2025).to_numpy()
    out = {}
    for h in H:
        f = D.defect_flags(p, days, c, h) & ok & np.isfinite(p[f"y{h}"].to_numpy(dtype=float))
        out[str(h)] = {"pary_iz_obucheniya": int(f.sum()), "v_strokah_ocenki_2017_2025": int((f & ev).sum())}
    return out


def compute() -> tuple:
    """Весь справочный счёт БЕЗ записи на диск: (результат, ряды «без исключения»). С исключением — контроль: равно движку и `ITOG2/PERIOD_CHISLA.csv`."""
    p, c = SH.load_panel("full"), cell()
    ctl, free = series(p, c, True), series(p, c, False)
    eng_ok = all(SH.same_frame(ctl[("full", h)], CD.forecast(p, c, h, "full")[0]) and SH.same_frame(ctl[("t2019", h)], CD.run_test(p, c, h)[0]) for h in H)
    w, wo = numbers(ctl), numbers(free)
    src = R.csv("ITOG2/PERIOD_CHISLA.csv")
    ref = {"full": {str(h): float(src[(src["число"] == "full") & (src["h"] == h)]["до_2025"].iloc[0]) for h in H}, "t2019": {str(h): float(src[(src["число"] == "тест 2019") & (src["h"] == h)]["до_2025"].iloc[0]) for h in H}}
    diff = max(abs(w[k][h] - ref[k][h]) for k in w for h in w[k])
    res = {"версия": R.BASE, "что": "справочный счёт: шесть чисел K14 без исключения дефектных пар IRAO из обучения; не круг отбора, реестр и счётчики отбора не менялись",
            "с_исключением": w, "без_исключения": wo, "пары": pairs(p, c), "sha256_рядов_без_исключения": {f"{k}_h{h}": CD.series_sha(fr) for (k, h), fr in free.items()},
            "контроль": {"с_исключением_равно_движку_побитно": bool(eng_ok), "с_исключением_против_ITOG2_наибольшее_отличие": diff},
            "просмотров": {"full": len(H), "t2019": len(H), "в_реестр_отбора": 0}, "счётчики_отбора": R.jsn("CENTR/SCHET.json")["itogo"]}
    return res, free


def series_file(kind: str, h: int):
    return R.OUT / f"{R.BASE}.{kind}_h{h}.bez_isklyucheniya.parquet"


def write() -> dict:
    """Команда сборки справки: единственное место, где пишутся `SCHET_SPRAVKA.json` и ряды «без исключения»."""
    r, free = compute()
    if not r["контроль"]["с_исключением_равно_движку_побитно"] or r["контроль"]["с_исключением_против_ITOG2_наибольшее_отличие"] > 1e-12:
        raise RuntimeError(f"контроль не прошёл: {r['контроль']}")
    R.OUT.mkdir(parents=True, exist_ok=True)
    for (kind, h), fr in free.items():
        fr.to_parquet(series_file(kind, h), index=False)
    FILE.write_text(json.dumps(r, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return r


def check() -> list:
    """Пересчёт в памяти и сверка с записанными `SCHET_SPRAVKA.json` и рядами `*.bez_isklyucheniya.parquet`; ничего не пишет: числа и sha рядов должны совпасть, файл ряда — равен пересчитанному кадру."""
    old, (new, free) = json.loads(FILE.read_text(encoding="utf-8")), compute()
    bad = [f"расхождение: {k}" for k in ("с_исключением", "без_исключения", "пары", "sha256_рядов_без_исключения") if json.dumps(old[k], sort_keys=True) != json.dumps(new[k], sort_keys=True)]
    for (kind, h), fr in free.items():
        f = series_file(kind, h)
        if not f.exists():
            bad.append(f"нет файла ряда: {f.name}")
        elif CD.series_sha(pd.read_parquet(f)) != CD.series_sha(fr):
            bad.append(f"файл ряда не равен пересчёту: {f.name}")
    return bad
