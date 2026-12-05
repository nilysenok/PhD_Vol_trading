"""Таблицы круга 5: ступени (метрики и условия (i)–(vii)), контроли, бумаги, годы (риск для full), сложность, чтения. Запись — `write`, сверка — `check` (ничего не пишет).

Кадры: базовый ряд — B0 (GF175) → КЛ1 → срез = `H5-7.SREZ`; кандидат и контроли — те же слои над своим сырым рядом. Только dev; файлы, не относящиеся к чтению, не открываются.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h5b import judge, spec, train

FILES = {"STUPENI.csv": "stupeni", "KONTROLI.csv": "kontroli", "BUMAGI.csv": "bumagi", "GODY_RISK.csv": "gody", "SLOZHNOST.csv": "slozhnost", "READS.csv": "reads"}
FMT = "%.6f"


def build(paths: spec.Paths) -> dict:
    log: list = []
    P, A = judge.base_world(paths, log)
    base = judge.staged_frames(train.load_config("B0", paths)[0], P, A)
    st, ko, bu, gy, sl, p_dm = [], [], [], [], [], {}
    for stage in spec.STAGES:
        cand_raw, meta = train.load_config(stage, paths)
        cand = judge.staged_frames(cand_raw, P, A)
        ctrl = {}
        for tag, name in (("S", "сдвиг"), ("C", "константа")):
            cr, _ = train.load_config(f"{stage}.{tag}", paths)
            ctrl[name] = judge.control_effect(base, judge.staged_frames(cr, P, A))
        b, c = judge.seed_pairs(base, cand)
        m = judge.metrics(b, c)
        cond = judge.conditions(m, ctrl)
        p_dm[stage] = m["p DM"]
        st.append({"ступень": stage, "входов": meta[0]["n_inputs"], "деревьев": meta[0]["n_trees"], "листьев на модель": meta[0]["leaves"], "пустых ячеек входов": meta[0]["n_nan"], **m,
                   **{f"условие {k}": bool(v) for k, v in cond.items()}, "вердикт": judge.verdict(cond)})
        ko += [{"ступень": stage, "контроль": n, "эффект к H5-7, %": v, "порог (половина эффекта), %": spec.HALF * m["эффект dev, %"], "меньше половины": bool(m["эффект dev, %"] > 0 and v < spec.HALF * m["эффект dev, %"])} for n, v in ctrl.items()]
        bu.append(judge.by_ticker(b, c, stage))
        gy.append(judge.by_year(b, c, stage))
        sl += [{"ступень": stage, **{k: mm[k] for k in ("anchor", "seed", "n_fit", "n_trees", "leaves", "n_inputs", "max_tp_fit", "fit_sec")}} for mm in meta]
    ps = sorted(p_dm.items(), key=lambda kv: kv[1])
    holm, run = {}, 0.0
    for i, (k, v) in enumerate(ps):
        run = max(run, min(1.0, (len(ps) - i) * v))
        holm[k] = run
    stu = pd.DataFrame(st)
    stu["p DM, Холм на 2 (справочно)"] = [holm[s] for s in stu["ступень"]]
    reads = pd.DataFrame(log).drop_duplicates().sort_values("file").reset_index(drop=True)
    return {"stupeni": stu, "kontroli": pd.DataFrame(ko), "bumagi": pd.concat(bu, ignore_index=True), "gody": pd.concat(gy, ignore_index=True), "slozhnost": pd.DataFrame(sl), "reads": reads}


def _csv(df: pd.DataFrame) -> str:
    return df.to_csv(index=False, float_format=FMT)


def write(T: dict, tables: Path = spec.TABLES) -> list:
    Path(tables).mkdir(parents=True, exist_ok=True)
    out = []
    for fn, key in FILES.items():
        (Path(tables) / fn).write_text(_csv(T[key]))
        out.append(Path(tables) / fn)
    return out


def num_diff(old: pd.DataFrame, new: pd.DataFrame) -> list:
    bad = []
    for c in old.columns:
        if pd.api.types.is_numeric_dtype(old[c]) and pd.api.types.is_numeric_dtype(new[c]):
            if not np.allclose(old[c].to_numpy(float), new[c].to_numpy(float), rtol=0, atol=2e-6, equal_nan=True):
                bad.append(c)
        elif not (old[c].fillna("").astype(str) == new[c].fillna("").astype(str)).all():
            bad.append(c)
    return bad


def check(T: dict, tables: Path = spec.TABLES) -> list:
    """Список расхождений записанных csv с пересборкой (пусто = OK)."""
    bad = []
    for fn, key in FILES.items():
        p = Path(tables) / fn
        if not p.exists():
            bad.append(f"{fn}: нет файла")
            continue
        old, new = pd.read_csv(p), pd.read_csv(pd.io.common.StringIO(_csv(T[key])))
        if list(old.columns) != list(new.columns) or len(old) != len(new):
            bad.append(f"{fn}: форма")
        else:
            bad += [f"{fn}:{c}" for c in num_diff(old, new)]
    return bad


def accepted(stage: str, tables: Path = spec.TABLES) -> bool:
    """Принята ли ступень по записанной таблице вердиктов (нет файла — нет)."""
    p = Path(tables) / "STUPENI.csv"
    if not p.exists():
        return False
    d = pd.read_csv(p)
    return bool((d.loc[d["ступень"] == stage, "вердикт"] == "принята").any())
