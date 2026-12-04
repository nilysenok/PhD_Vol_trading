"""Лист В7-H22K: синтетический мир для слоя K1 поверх мира H22G (панель, F3, MON, календарь, проверенные dev-ряды) — свод Д8, сверка, сплиты, бары M10, сохранённые ряды баз full.

Закрытие основной сессии дня i: P_i = 100 + 0,1·i (бары 10:00 и 19:00 — «мусорные», основная сессия — последний бар ≤ 18:40). События (номер сессии гэпа g; запись реестра — сессия g + 1, правило T+2):
E1 SBER g=1000 DPS 5, объявлено на сессии 900 (первичный источник) — строка d = g − 22 исправляется; E2 MOEX g=1100, объявлено на сессии 1095 (позже d = 1078) — не исправляется (PIT);
E3 LKOH g=1200 — второй источник только агрегаторы (исключено); E4 VTBR g=1300 DPS 0,005 до консолидации × 5000 = 25; E5 SBER g = первая сессия 2019 года — d в декабре 2018, календарь 2019 на d не виден (поправки нет);
E6 SBER реестр 2022-03-10 (full), E7 SBER реестр 2024-05-15 (T+1, full); E8 SBER реестр 2026-04-15 (после границы чтения — читать нельзя); E9 без даты объявления; E10 без подтверждения.
"""
from __future__ import annotations

import atexit
import dataclasses
import functools
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import test_gl3v_lgbm_h22g_world as TW
from models_v2.gl3v.lgbm_h22a.load import TICKERS
from models_v2.gl3v.lgbm_h22g import frame as FG, run
from models_v2.gl3v.lgbm_h22g import window as WG
from models_v2.gl3v.lgbm_h22k import window as W

DATES = TW.DATES
G5 = int(DATES.get_loc(pd.Timestamp("2019-01-01")))  # первая сессия 2019 года
COLS_SVOD = ["ticker", "record_date", "dps_rub", "announce_pit", "godna", "prichina", "godna_korr"]
COLS_SV = ["ticker", "record_date", "announce_date", "dps_rub", "src_tablica", "source2_url", "record_date_2", "announce_date_2", "dps_rub_2", "tip_istochnika", "verified", "primechanie"]
PRIM, AGG, NONAGG = ("pervichnoe_emitent", "https://www.sber.ru/x"), ("agregator", "https://www.dohod.ru/x"), ("neagregator", "https://www.interfax.ru/x")
P = lambda i: 100.0 + 0.1 * i  # noqa: E731
# (метка, бумага, сессия записи реестра, DPS, сессия объявления или None, godna_korr, источник сверки или None)
RAW = (("E1", "SBER", 1001, 5.0, 900, 1, PRIM), ("E2", "MOEX", 1101, 3.0, 1095, 1, PRIM), ("E3", "LKOH", 1201, 7.0, 900, 1, AGG), ("E4", "VTBR", 1301, 0.005, 900, 1, NONAGG),
       ("E5", "SBER", G5 + 1, 4.0, 900, 1, PRIM), ("E9", "SBER", 1400, 2.0, None, 1, PRIM), ("E10", "LKOH", 1450, 2.0, 900, 0, None))
LATE = (("E6", "SBER", pd.Timestamp("2022-03-10"), 6.0, PRIM), ("E7", "SBER", pd.Timestamp("2024-05-15"), 8.0, PRIM), ("E8", "SBER", pd.Timestamp("2026-04-15"), 9.0, PRIM))
D = lambda i: DATES[i].strftime("%Y-%m-%d")  # noqa: E731


def _rows() -> tuple:
    svod, sv = [], []
    for _, tk, rec, dps, ann, gk, src in RAW:
        svod.append([tk, D(rec), dps, D(ann) if ann is not None else "", 1 if gk else 0, "", gk])
        if src:
            sv.append([tk, D(rec), D(900), dps, "2017_2021", src[1], D(rec), D(900), dps, src[0], "yes", ""])
    for _, tk, rec, dps, src in LATE:
        r = rec.strftime("%Y-%m-%d")
        svod.append([tk, r, dps, D(900), 1, "", 1])
        sv.append([tk, r, D(900), dps, "2022_2024", src[1], r, D(900), dps, src[0], "yes", ""])
    return svod, sv


def write_k1_files(root: Path) -> None:
    svod, sv = _rows()
    (root / "docs/issledovaniya").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(svod, columns=COLS_SVOD).to_csv(root / W.SVOD_REL, index=False)
    pd.DataFrame(sv, columns=COLS_SV).to_csv(root / "docs/issledovaniya/2026-10-30_div_sverka_A.csv", index=False)
    pd.DataFrame([["VTBR", "2024-07-15", 5000, "обратный сплит 5000:1", "provider_adjusted", "тест"]], columns=["ticker", "date", "factor", "kind", "status", "source"]).to_csv(root / W.CORP_REL, index=False)
    (root / "data/iss_check/bars_10m_full").mkdir(parents=True, exist_ok=True)
    n = len(DATES)
    base = np.repeat(DATES.to_numpy("datetime64[ms]"), 3) + np.tile(np.array([10 * 60, 18 * 60 + 40, 19 * 60], "timedelta64[m]"), n)
    close = np.column_stack([np.ones(n), np.array([P(i) for i in range(n)]), np.full(n, 5e6)]).ravel()
    for t in TICKERS:
        pd.DataFrame({"begin": base, "open": close, "high": close, "low": close, "close": close, "volume": 1, "value": 1.0}).to_parquet(root / W.BARS_REL.format(t), index=False)


def write_base_full(root: Path, ref_root: Path) -> None:
    """Сохранённые ряды баз на full (в бою — файлы H22G): считаются кодом H22G на full-мире."""
    old = WG.MON_FULL_SHA
    WG.MON_FULL_SHA = TW.sha_pins(root)
    try:
        for name in ("H22-11.ENS", "H22-10.S4"):
            cand = WG.CANDS[name]
            e = FG.build(root, WG.FULL, cand)
            (ref_root / "h22g").mkdir(parents=True, exist_ok=True)
            e.D[["date", "ticker", "rv"]].assign(f=run.series_of(cand, e)[cand.final]).to_parquet(ref_root / "h22g" / f"{name}.full.h22.parquet", index=False)
    finally:
        WG.MON_FULL_SHA = old


@functools.lru_cache(maxsize=1)
def shared() -> tuple:
    """(root, ref_root) общего мира на весь прогон."""
    d = Path(tempfile.mkdtemp(prefix="h22k_world_"))
    atexit.register(shutil.rmtree, d, ignore_errors=True)
    TW.write_world(d / "root")
    TW.write_refs(d / "root", d / "ref")
    write_k1_files(d / "root")
    write_base_full(d / "root", d / "ref")
    return d / "root", d / "ref"


def cand_for(ref_root: Path, name: str) -> W.Cand:
    c = W.CANDS[name]
    ref = pd.read_parquet(ref_root / dict((lb, d) for lb, d, _ in c.refs)[c.base.final] / dict((lb, f) for lb, _, f in c.refs)[c.base.final])
    return dataclasses.replace(c, m17_base_dev=run.m17_of(ref, ref["f"].to_numpy(), run.YEARS_DEV))


def paths_in(tmp: Path, ref_root: Path, name: str) -> W.Paths:
    return W.Paths(cand_for(ref_root, name), vorota_csv=tmp / "VOROTA.csv", doc_root=tmp / "doc", data_dir=tmp / "data", ref_root=ref_root, rez_dir=tmp / "rez")


def allow(paths: W.Paths, sha: str, status: str = "разрешено") -> None:
    paths.vorota_csv.write_text(f"candidate,status,code_sha256,date,note\n{paths.cand.name},{status},{sha},2026-12-04,тест\n", encoding="utf-8")


@functools.lru_cache(maxsize=1)
def dev_outputs() -> Path:
    """Счёт dev обоих кандидатов в общем каталоге (один раз); тесты копируют его в свой tmp_path."""
    from models_v2.gl3v.lgbm_h22k import dev
    root, ref = shared()
    d = Path(tempfile.mkdtemp(prefix="h22k_dev_"))
    atexit.register(shutil.rmtree, d, ignore_errors=True)
    pd_ = {n: paths_in(d, ref, n) for n in W.CANDS}
    assert dev.main(root, pd_) == 0
    return d


def copy_dev(tmp: Path) -> None:
    src = dev_outputs()
    for sub in ("data", "rez"):
        shutil.copytree(src / sub, tmp / sub, dirs_exist_ok=True)


tree = TW.tree
