"""Запись результатов листа и сверка `--check` (ничего не пишет). Повторная запись ряда с иным содержимым — отказ. Карточки — sha и время по REGISTR.md."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22h import store

DOC = store.REPO / "docs/plany/lgbm/gipotezy_h22_r8"
CSV = {"H22H_DEV.csv": "rows", "H22H_VERDICT.csv": "verdict", "H22H_META.csv": "meta", "H22H_READ.csv": "reads"}
BANNED = ("full", "fwd", "OTL", "PROTOKOL_OTLOZH", "ZHURNAL", "VOROTA", "itog", "srav", "H22KF", "_add_", "div_", "K1", "dividend")
FMT = "%.6f"
CARD_IDS = ("H22-45", "H22-46", "H22-47", "H22-48", "PORYADOK")


def _csv(df: pd.DataFrame) -> str:
    return df.to_csv(index=False, float_format=FMT)


def series_names(R: dict) -> list:
    return [k for k in R["S"] if k.endswith((".solo", ".member", ".memx")) or k == "ENS.Kx"]


def same(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    return len(a) == len(b) and bool((a["date"].to_numpy() == b["date"].to_numpy()).all() and (a["ticker"].to_numpy() == b["ticker"].to_numpy()).all()
                                     and np.array_equal(a["f"].to_numpy(), b["f"].to_numpy()))


def frames(R: dict) -> dict:
    D = R["e"].D
    return {n: D[["date", "ticker", "rv"]].assign(f=R["S"][n]) for n in series_names(R)}


def md(R: dict) -> str:
    """H22H_DEV.md: основные столбцы таблицы (числа — только из `rows`)."""
    cols = ["id", "база", "M17", "эффект_%", "лет_лучше", "худший_год_%", "бумаг_лучше", "p_DM", "без_2020-02…04_%", "без_2020_%", "контроли_%", "к_аналогу_без_опоры_%", "условия", "итог"]
    r = R["rows"]
    cols = [c for c in cols if c in r.columns]
    head = "# H22H_DEV — HAR-опора (init_score) h22, dev, «потолок / диагностика»\n\nБаза ENS.K М17 dev 0,434424. Эффект — к ENS.K, плюс = лучше. Числа — `H22H_DEV.csv`.\n\n"
    body = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, x in r.iterrows():
        body.append("| " + " | ".join(f"{x[c]:.4f}" if isinstance(x[c], float) and pd.notna(x[c]) else ("" if pd.isna(x[c]) else str(x[c])) for c in cols) + " |")
    return head + "\n".join(body) + "\n"


def write(R: dict, doc=DOC, data_dir=store.OUT) -> list:
    """Ряды (отказ, если файл есть с иным содержимым), csv и md."""
    doc, data_dir, out = Path(doc), Path(data_dir), []
    fr = frames(R)
    for n, df in fr.items():
        p = data_dir / f"{n}.h22.dev.parquet"
        if p.exists() and not same(pd.read_parquet(p), df):
            raise SystemExit(f"отказ: {p.name} уже записан с иным содержимым (повторная запись запрещена)")
    data_dir.mkdir(parents=True, exist_ok=True)
    for n, df in fr.items():
        p = data_dir / f"{n}.h22.dev.parquet"
        if not p.exists():
            df.to_parquet(p, index=False)
            out.append(p)
    for fn, key in CSV.items():
        (doc / fn).write_text(_csv(R[key]))
        out.append(doc / fn)
    (doc / "H22H_DEV.md").write_text(md(R))
    return out + [doc / "H22H_DEV.md"]


def num_diff(old: pd.DataFrame, new: pd.DataFrame) -> list:
    bad = []
    for c in old.columns:
        if pd.api.types.is_numeric_dtype(old[c]) and pd.api.types.is_numeric_dtype(new[c]):
            if not np.allclose(old[c].to_numpy(float), new[c].to_numpy(float), rtol=0, atol=2e-6, equal_nan=True):
                bad.append(c)
        elif not (old[c].fillna("").astype(str) == new[c].fillna("").astype(str)).all():
            bad.append(c)
    return bad


def cards_ok(reg: Path = DOC / "REGISTR.md", cards: Path = DOC, series_dir: Path | None = None) -> list:
    """sha256 карточек и PORYADOK против REGISTR.md; время регистрации раньше mtime любого ряда в `data/regen/gl3v_lgbm/h22h/`."""
    text, bad = Path(reg).read_text(), []
    reg_time = pd.Timestamp(re.search(r"\| (\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) MSK", text).group(1), tz="Europe/Moscow").timestamp()
    for cid in CARD_IDS:
        m = re.search(rf"\| {cid} \|[^|]*\| ([0-9a-f]{{64}}) \|", text)
        if m is None or hashlib.sha256((Path(cards) / f"{cid}.md").read_bytes()).hexdigest() != m.group(1):
            bad.append(f"{cid}: изменён или не зарегистрирован")
    sd = Path(series_dir) if series_dir else store.OUT
    for p in sd.glob("*.h22.s*.y*.parquet") if sd.exists() else []:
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
    if not (doc / "H22H_DEV.md").exists() or (doc / "H22H_DEV.md").read_text() != md(R):
        bad.append("H22H_DEV.md: расхождение с пересборкой")
    for n, df in frames(R).items():
        p = data_dir / f"{n}.h22.dev.parquet"
        if not p.exists() or not same(pd.read_parquet(p), df):
            bad.append(f"ряд {p.name}: нет или иной")
    if real:
        names = R["reads"]["file"].astype(str)
        if names.str.contains("|".join(BANNED[:10]), regex=True).any() or R["e"].D["tp"].max() > pd.Timestamp("2021-12-30"):
            bad.append("запрещённый вход или t⁺ после 2021-12-30")
    return bad
