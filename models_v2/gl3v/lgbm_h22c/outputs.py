"""Запись результатов листа и сверка `--check` (ничего не пишет). Повторная запись ряда с иным содержимым — отказ."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22a.load import CUT, M17_F3_DEV
from models_v2.gl3v.lgbm_h22c import render, run

DOC = run.REPO / "docs/plany/lgbm/rezultat/H22C"
DATA = run.REPO / "data/regen/gl3v_lgbm/h22c"
REG = run.REPO / "docs/plany/lgbm/REESTR_LGBM.csv"
CARDS = ("H22-10", "H22-11", "H22-12")  # зарегистрированы до счёта; sha в REESTR_LGBM.csv
CSV = {"H22C_DEV.csv": "stages", "H22C_VERDICT.csv": "verdict", "H22C_PARAMS.csv": "params", "H22C_CAL.csv": "calendar", "H22C_SAT.csv": "sats","H22C_META.csv": "meta", "H22C_READ.csv": "reads"}
BANNED = ("full", "fwd", "OTL", "PROTOKOL_OTLOZH", "h22f", "h1f", "ZHURNAL", "vorota", "VOROTA", "itog")
FMT = "%.6f"


def _csv_text(df: pd.DataFrame) -> str:
    return df.to_csv(index=False, float_format=FMT)


def _series_path(data_dir: Path, name: str) -> Path:
    return Path(data_dir) / f"{name.replace('.', '_')}.h22.dev.parquet"


def same_series(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    return len(a) == len(b) and bool((a["date"].to_numpy() == b["date"].to_numpy()).all() and (a["ticker"].to_numpy() == b["ticker"].to_numpy()).all()
                                     and np.array_equal(a["f"].to_numpy(), b["f"].to_numpy()))


def write(R: dict, doc_dir=DOC, data_dir=DATA) -> list:
    """Пишет ряды (отказ, если файл есть с иным содержимым), csv и H22C_DEV.md."""
    doc_dir, data_dir, out = Path(doc_dir), Path(data_dir), []
    fr = run.series_frames(R)
    for n, df in fr.items():
        p = _series_path(data_dir, n)
        if p.exists() and not same_series(pd.read_parquet(p), df):
            raise SystemExit(f"отказ: {p.name} уже записан с иным содержимым (повторная запись запрещена)")
    data_dir.mkdir(parents=True, exist_ok=True)
    doc_dir.mkdir(parents=True, exist_ok=True)
    for n, df in fr.items():
        p = _series_path(data_dir, n)
        if not p.exists():
            df.to_parquet(p, index=False)
            out.append(p)
    for fn, key in CSV.items():
        (doc_dir / fn).write_text(_csv_text(R[key]))
        out.append(doc_dir / fn)
    (doc_dir / "H22C_DEV.md").write_text(render.render(R))
    return out + [doc_dir / "H22C_DEV.md"]


def _num_diff(old: pd.DataFrame, new: pd.DataFrame) -> list:
    bad = []
    for c in old.columns:
        if pd.api.types.is_numeric_dtype(old[c]) and pd.api.types.is_numeric_dtype(new[c]):
            if not np.allclose(old[c].to_numpy(float), new[c].to_numpy(float), rtol=0, atol=2e-6, equal_nan=True):
                bad.append(c)
        elif not (old[c].fillna("").astype(str) == new[c].fillna("").astype(str)).all():
            bad.append(c)
    return bad


def cards_ok(reg=REG) -> list:
    """sha256 карточек H22-10…12 против REESTR_LGBM.csv: карточки не правятся."""
    rows = {r.split("|")[0]: r.split("|") for r in Path(reg).read_text().splitlines()[1:]}
    return [f"карточка {c} изменена" for c in CARDS if hashlib.sha256((run.REPO / rows[c][2]).read_bytes()).hexdigest() != rows[c][3]]


def real_gates(R: dict) -> list:
    """Ворота реальных рядов: М17 dev F3 и S3, max t⁺ ≤ 2021-12-30, вложение, нет запрещённых входов, сверка с диагностикой (G6)."""
    m, n, bad = R["meta"].iloc[0], R["nest"], []
    if abs(m["M17_dev_F3"] - M17_F3_DEV) > 5e-7 or abs(m["M17_dev_S3"] - run.M17_S3) > 5e-7:
        bad.append("М17 dev F3 / S3 ≠ 0,526468 / 0,500606")
    if pd.Timestamp(m["max_t+"]) > CUT - pd.Timedelta(days=1):
        bad.append("max t⁺ > 2021-12-30")
    if m["S3_против_файла_H22A_max_ln"] != 0.0:
        bad.append("S3 ≠ ряд листа H22A")
    if any(n[k] != 0.0 for k in ("cap_beta_inf", "cal_gamma0", "s4_off", "ens_w0", "early_cap")) or n["cap_relative_drift"] > 1e-12:
        bad.append(f"вложение: {n}")
    if any(b in f for f in R["reads"]["file"] for b in BANNED):
        bad.append("в списке входов запрещённый путь")
    st = R["stages"]
    s4 = st[st["id"] == "S4"].iloc[0]["эффект_%"]
    if abs(s4 - render.DIAG["S4"][0]) > render.G6_TOL:
        bad.append("G6: эффект S4 к S3 вне ±0,3 п. п. от диагностики — разбор причины обязателен")
    return bad


def check(R: dict, doc_dir=DOC, data_dir=DATA, reg=REG, real: bool = True) -> list:
    """Список расхождений (пусто = OK); ничего не пишет. real=False — без ворот реальных рядов (синтетика в тестах)."""
    doc_dir, data_dir, bad = Path(doc_dir), Path(data_dir), (cards_ok(reg) if real else [])
    for fn, key in CSV.items():
        p = doc_dir / fn
        if not p.exists():
            bad.append(f"{fn}: нет файла")
            continue
        old, new = pd.read_csv(p), pd.read_csv(pd.io.common.StringIO(_csv_text(R[key])))
        if list(old.columns) != list(new.columns) or len(old) != len(new):
            bad.append(f"{fn}: форма")
        else:
            bad += [f"{fn}:{c}" for c in _num_diff(old, new)]
    md = doc_dir / "H22C_DEV.md"
    if not md.exists() or md.read_text() != render.render(R):
        bad.append("H22C_DEV.md: расхождение с пересборкой")
    for n, df in run.series_frames(R).items():
        p = _series_path(data_dir, n)
        if not p.exists() or not same_series(pd.read_parquet(p), df):
            bad.append(f"ряд {p.name}: нет или иной")
    return bad + (real_gates(R) if real else [])
