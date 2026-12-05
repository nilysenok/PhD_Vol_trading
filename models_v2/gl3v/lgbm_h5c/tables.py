"""Таблицы листа: ступени (8 строк приёма и вердикты (i)–(vii)), контроли, базы (GF175, B0X, HAR), бумаги, годы (риск для full), сложность, признаки (пустые), чтения.

`build` считает всё из рядов обучения; `write` пишет csv; `check` сверяет записанное с пересборкой (ничего не пишет). Только dev.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h5b import judge, tables as T5t
from models_v2.gl3v.lgbm_h5c import fit, inputs, rows, spec

FILES = {"STUPENI.csv": "stupeni", "KONTROLI.csv": "kontroli", "BAZY.csv": "bazy", "BUMAGI.csv": "bumagi", "GODY_RISK.csv": "gody", "SLOZHNOST.csv": "slozhnost",
         "NAN_PRIZNAKI.csv": "nan", "READS.csv": "reads"}
FMT = "%.6f"


def nan_table(pr: pd.DataFrame, F: pd.DataFrame) -> pd.DataFrame:
    """Пустые значения признаков h1 на dev-парах: все пары и строки оценки (2017–2021); из них выходной день и будний (будний: у lx — < 42 баров основной сессии или нет баров)."""
    Z = inputs.H1F.attach(pr, F, list(spec.BOTH))
    wk = (pr["date"].dt.dayofweek >= 5).to_numpy()
    ev = (pr["date"].dt.year >= 2017).to_numpy()
    out = []
    for j, name in enumerate(spec.BOTH):
        na = np.isnan(Z[:, j])
        for label, sel in (("все пары dev", np.ones(len(pr), bool)), ("строки оценки 2017–2021", ev)):
            out.append({"признак": name, "выборка": label, "строк": int(sel.sum()), "пусто": int((na & sel).sum()), "доля пустых, %": 100.0 * float((na & sel).sum()) / int(sel.sum()),
                        "из них выходной день": int((na & sel & wk).sum()), "из них будний день": int((na & sel & ~wk).sum()), "строк выходных дней в выборке": int((wk & sel).sum())})
    return pd.DataFrame(out)


def build(paths) -> dict:
    log: list = []
    w = inputs.world(paths, log)
    inputs.defect_pairs(log)  # чтение PARY.csv — в журнал чтений
    P, A = judge.base_world(paths, log)
    base_raw = fit.load_raw("B0", paths)[0]
    base, base_x = rows.frames(base_raw, P, A), rows.frames(fit.load_raw("B0X", paths)[0], P, A)
    st, ko, bu, gy, sl, bz, pmin = [], [], [], [], [], [], {}
    for stage in spec.STAGES:
        cand_raw, meta = fit.load_raw(stage, paths)
        for row in rows.ROWS:
            raw = cand_raw if row == rows.ROWS[0] else rows.ens_raw(base_raw, cand_raw)
            craw = fit.load_raw(spec.control_id(stage), paths)[0]
            ctrl = craw if row == rows.ROWS[0] else rows.ens_raw(base_raw, craw)
            cand, cf = rows.frames(raw, P, A), rows.frames(ctrl, P, A)
            m, cond, verdict, ce, ex = rows.verdict_row(base, cand, cf, base_x)
            pmin[stage] = min(pmin.get(stage, 1.0), 1.0 if m["p DM"] != m["p DM"] else m["p DM"])
            st.append({"ступень": stage, "строка": row, "входов": meta[0]["n_inputs"], "моделей бустинга на шаг": meta[0]["n_models"], **m, "эффект к B0X, %": ex,
                       **{f"условие {k}": bool(v) for k, v in cond.items()}, "вердикт": verdict})
            ko.append({"ступень": stage, "строка": row, "контроль": spec.control_id(stage), "эффект к H5-7, %": ce, "порог (половина эффекта), %": spec.S5.HALF * m["эффект dev, %"],
                       "меньше половины": bool(m["эффект dev, %"] > 0 and ce < spec.S5.HALF * m["эффект dev, %"])})
            b, c = judge.seed_pairs(base, cand)
            bu.append(judge.by_ticker(b, c, f"{stage} {row}"))
            gy.append(judge.by_year(b, c, f"{stage} {row}"))
        sl += [{"ступень": stage, **{k: mm[k] for k in ("anchor", "seed", "n_fit", "n_excluded", "n_models", "n_trees", "leaves", "n_inputs", "max_tp_fit", "n_nan", "fit_sec")}} for mm in meta]
    h = rows.holm(pmin)
    stu = pd.DataFrame(st)
    stu["p DM, Холм на 4 (справочно)"] = [h[s] for s in stu["ступень"]]
    bz.append({"строка": "GF175 (воспроизведение, B0)", "М17 dev КЛ1": judge.m17(judge.losses(base, "F")), "М17 dev срез": judge.m17(judge.losses(base, "G"))})
    bz.append(rows.reference(base, base_x, "B0X: GF175 с исключением IRAO"))
    bz.append(rows.reference(base, rows.frames(fit.load_raw("HAR", paths)[0], P, A), "HAR-опора (МНК), справочно"))
    reads = pd.DataFrame(log).drop_duplicates().sort_values("file").reset_index(drop=True)
    return {"stupeni": stu, "kontroli": pd.DataFrame(ko), "bazy": pd.DataFrame(bz), "bumagi": pd.concat(bu, ignore_index=True), "gody": pd.concat(gy, ignore_index=True),
            "slozhnost": pd.DataFrame(sl), "nan": nan_table(w.pr, w.F), "reads": reads}


def _csv(df: pd.DataFrame) -> str:
    return df.to_csv(index=False, float_format=FMT)


def write(T: dict, tables: Path = spec.TABLES) -> list:
    Path(tables).mkdir(parents=True, exist_ok=True)
    for fn, key in FILES.items():
        (Path(tables) / fn).write_text(_csv(T[key]))
    return [Path(tables) / fn for fn in FILES]


def check(T: dict, tables: Path = spec.TABLES) -> list:
    """Расхождения записанных csv с пересборкой (пусто = OK)."""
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
            bad += [f"{fn}:{c}" for c in T5t.num_diff(old, new)]
    return bad


def accepted_list(tables: Path = spec.TABLES) -> list:
    """[(ступень, строка)] принятых по записанной STUPENI.csv (нет файла — пусто)."""
    p = Path(tables) / "STUPENI.csv"
    return rows.accepted_rows(pd.read_csv(p)) if p.exists() else []
