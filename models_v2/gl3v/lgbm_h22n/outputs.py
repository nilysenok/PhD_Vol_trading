"""Запись результатов листа и сверка `--check` (ничего не пишет). Повторная запись ряда с иным содержимым — отказ. Карточки — sha и время по REGISTR.md."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22n import run, store

DOC = run.REPO / "docs/plany/lgbm/rezultat/H22N"
CARDS_DIR = run.REPO / "docs/plany/lgbm/gipotezy_h22_r5"
CSV = {"H22N_DEV.csv": "rows", "H22N_VERDICT.csv": "verdict", "H22N_META.csv": "meta", "H22N_READ.csv": "reads"}
BANNED = ("full", "fwd", "OTL", "PROTOKOL_OTLOZH", "ZHURNAL", "vorota", "VOROTA", "itog", "srav", "t19", "H22KF", "div_", "K1", "dividend")
FMT = "%.6f"


def _csv(df: pd.DataFrame) -> str:
    return df.to_csv(index=False, float_format=FMT)


def _series_path(d: Path, n: str) -> Path:
    return Path(d) / f"{n}.h22.dev.parquet"


def same(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    return len(a) == len(b) and bool((a["date"].to_numpy() == b["date"].to_numpy()).all() and (a["ticker"].to_numpy() == b["ticker"].to_numpy()).all()
                                     and np.array_equal(a["f"].to_numpy(), b["f"].to_numpy()))


def md(R: dict) -> str:
    """H22N_DEV.md: основные столбцы таблицы (числа — только из `rows`)."""
    cols = ["id", "M17_ряд_члена", "корр_ошибок_с_ENS_до_слоёв", "M17_ансамбль", "эффект_%", "лет_лучше", "худший_год_%", "бумаг_лучше", "p_DM", "без_2020-02…04_%", "без_2020_%",
            "контроль_копия_MON_%", "сверх_контроля_п.п.", "условия", "итог"]
    r = R["rows"]
    cols = [c for c in cols if c in r.columns]
    head = "# H22N_DEV — три члена как третий член ансамбля (dev, «потолок»)\n\nМ17 ENS = 0,434459 (F3 × MON ½ под слоями). Числа — `H22N_DEV.csv`.\n\n"
    body = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, x in r.iterrows():
        body.append("| " + " | ".join(f"{x[c]:.4f}" if isinstance(x[c], float) and pd.notna(x[c]) else str(x[c]) for c in cols) + " |")
    return head + "\n".join(body) + "\n"


def write(R: dict, doc=DOC, data_dir=store.OUT) -> list:
    """Ряды (отказ, если файл есть с иным содержимым), csv и md."""
    doc, data_dir, out = Path(doc), Path(data_dir), []
    fr = run.series_frames(R)
    for n, df in fr.items():
        p = _series_path(data_dir, n)
        if p.exists() and not same(pd.read_parquet(p), df):
            raise SystemExit(f"отказ: {p.name} уже записан с иным содержимым (повторная запись запрещена)")
    data_dir.mkdir(parents=True, exist_ok=True)
    doc.mkdir(parents=True, exist_ok=True)
    for n, df in fr.items():
        if not _series_path(data_dir, n).exists():
            df.to_parquet(_series_path(data_dir, n), index=False)
            out.append(_series_path(data_dir, n))
    for fn, key in CSV.items():
        (doc / fn).write_text(_csv(R[key]))
        out.append(doc / fn)
    (doc / "H22N_DEV.md").write_text(md(R))
    return out + [doc / "H22N_DEV.md"]


def num_diff(old: pd.DataFrame, new: pd.DataFrame) -> list:
    bad = []
    for c in old.columns:
        if pd.api.types.is_numeric_dtype(old[c]) and pd.api.types.is_numeric_dtype(new[c]):
            if not np.allclose(old[c].to_numpy(float), new[c].to_numpy(float), rtol=0, atol=2e-6, equal_nan=True):
                bad.append(c)
        elif not (old[c].fillna("").astype(str) == new[c].fillna("").astype(str)).all():
            bad.append(c)
    return bad


def cards_ok(reg: Path = CARDS_DIR / "REGISTR.md", cards: Path = CARDS_DIR) -> list:
    """sha256 карточек против REGISTR.md; время регистрации раньше записи любого ряда нового члена."""
    text, bad = Path(reg).read_text(), []
    reg_time = pd.Timestamp(re.search(r"\| (\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) MSK", text).group(1), tz="Europe/Moscow").timestamp()  # время в REGISTR.md — МСК
    for cid in ("H22-29", "H22-30", "H22-31", "H22-29_ADD1"):
        m = re.search(rf"\| {cid} \|[^|]*\| ([0-9a-f]{{64}}) \|", text)
        if m is None or hashlib.sha256((Path(cards) / f"{cid}.md").read_bytes()).hexdigest() != m.group(1):
            bad.append(f"карточка {cid} изменена или не зарегистрирована")
    for p in Path(store.OUT).glob("H2*.h22.s*.y*.parquet") if Path(store.OUT).exists() else []:
        if p.stat().st_mtime - 1.0 < reg_time:
            bad.append(f"{p.name}: записан раньше регистрации карточек")
    return bad


def check(R: dict, doc=DOC, data_dir=store.OUT, real: bool = True) -> list:
    """Список расхождений (пусто = OK); ничего не пишет."""
    doc, data_dir, bad = Path(doc), Path(data_dir), cards_ok() if real else []
    for fn, key in CSV.items():
        p = doc / fn
        if not p.exists():
            bad.append(f"{fn}: нет файла")
            continue
        old, new = pd.read_csv(p), pd.read_csv(pd.io.common.StringIO(_csv(R[key])))
        if list(old.columns) != list(new.columns) or len(old) != len(new):
            bad.append(f"{fn}: форма")
        else:
            bad += [f"{fn}:{c}" for c in num_diff(old, new)]
    if not (doc / "H22N_DEV.md").exists() or (doc / "H22N_DEV.md").read_text() != md(R):
        bad.append("H22N_DEV.md: расхождение с пересборкой")
    for n, df in run.series_frames(R).items():
        p = _series_path(data_dir, n)
        if not p.exists() or not same(pd.read_parquet(p), df):
            bad.append(f"ряд {p.name}: нет или иной")
    n = R["nest"]
    if n["w0_pre_max_abs"] != 0.0 or n["ens_vs_saved_max_abs"] != 0.0 or (real and abs(n["m17_ens"] - run.M17_ENS) > 5e-7):
        bad.append(f"вложение: {n}")
    if real and (R["reads"]["file"].str.contains("|".join(BANNED[:12])).any() or R["e"].D["tp"].max() > pd.Timestamp("2021-12-30")):
        bad.append("запрещённый вход или t⁺ после 2021-12-30")
    return bad
