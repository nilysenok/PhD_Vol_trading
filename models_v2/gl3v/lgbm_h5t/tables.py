"""Таблицы листа: ступени (4 строки приёма и вердикты (i)–(vii)), контроли (сосед, сдвиг), базы (GF175, справка H5-41), бумаги, годы (риск для full), сложность, покрытие признаков, чтения.

`build` считает всё из рядов обучения; `write` пишет csv; `check` сверяет записанное с пересборкой (ничего не пишет).
Строки приёма: «сама» (КЛ1 → срез над рядом ступени) и «½ с GF175» (геометрическое среднее сырых прогнозов B0 и ступени того же зерна, затем КЛ1 → срез; вес не подбирается). Только dev.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h5b import judge, tables as T5t
from models_v2.gl3v.lgbm_h5c import rows as R5
from models_v2.gl3v.lgbm_h5t import feat, fit, spec

ROWS = R5.ROWS
FILES = {"STUPENI.csv": "stupeni", "KONTROLI.csv": "kontroli", "BAZY.csv": "bazy", "BUMAGI.csv": "bumagi", "GODY_RISK.csv": "gody", "SLOZHNOST.csv": "slozhnost", "READS.csv": "reads"}
FMT = "%.6f"


def row_raw(cand: list, row: str, base_raw: list) -> list:
    """Сырые ряды зёрен строки: ступень сама или её ½-ансамбль с GF175 (B0)."""
    return cand if row == ROWS[0] else R5.ens_raw(base_raw, cand)


def raw_row(cfg_id: str, row: str, paths) -> list:
    return row_raw(fit.load_raw(cfg_id, paths)[0], row, fit.load_raw("B0", paths)[0])


def h41_reference(log: list) -> dict:
    """Справка (без обучения): слой H5-41 над H5-7.SREZ из таблицы В17-H5T."""
    log.append({"file": str(spec.SLOI8), "bound": "справка H5-41, таблица слоёв В17-H5T", "rows": 1})
    r = pd.read_csv(spec.SLOI8).set_index("слой").loc["H5-41"]
    return {"строка": "справка: слой H5-41 над H5-7.SREZ (В17-H5T, без обучения)", "М17 dev срез": float(r["М17 dev"]), "эффект к H5-7, %": float(r["эффект dev, %"])}


def stage_rows(stage: str, base: list, base_raw: list, P, A, paths) -> tuple:
    """(строки ступеней, контролей, бумаг, годов, сложность) одной ступени."""
    cand_raw, meta = fit.load_raw(stage, paths)
    ctrl_raw = {k: fit.load_raw(c, paths)[0] for k, c in zip(("сосед", "сдвиг"), spec.CONTROLS[stage])}
    st, ko, bu, gy = [], [], [], []
    for row in ROWS:
        staged = lambda raw: judge.staged_frames(row_raw(raw, row, base_raw), P, A)  # noqa: E731
        cand, ctrl = staged(cand_raw), {k: staged(r) for k, r in ctrl_raw.items()}
        b, c = judge.seed_pairs(base, cand)
        m, ce = judge.metrics(b, c), {k: judge.control_effect(base, f) for k, f in ctrl.items()}
        cond = judge.conditions(m, ce)
        st.append({"ступень": stage, "строка": row, "входов": meta[0]["n_inputs"], "моделей бустинга на шаг": meta[0]["n_models"], **m, **{f"контроль {k}, %": v for k, v in ce.items()},
                   **{f"условие {k}": bool(v) for k, v in cond.items()}, "вердикт": judge.verdict(cond)})
        ko += [{"ступень": stage, "строка": row, "контроль": c_id, "эффект к H5-7, %": ce[k], "порог (половина эффекта), %": spec.S5.HALF * m["эффект dev, %"],
                "меньше половины": bool(m["эффект dev, %"] > 0 and ce[k] < spec.S5.HALF * m["эффект dev, %"])} for k, c_id in zip(ce, spec.CONTROLS[stage])]
        bu.append(judge.by_ticker(b, c, f"{stage} {row}"))
        gy.append(judge.by_year(b, c, f"{stage} {row}"))
    sl = [{"ступень": stage, **{k: mm[k] for k in ("anchor", "seed", "n_fit", "n_excluded", "n_models", "n_trees", "leaves", "n_inputs", "max_tp_fit", "n_nan", "fit_sec")}} for mm in meta]
    return st, ko, bu, gy, sl


def build(paths) -> dict:
    log: list = []
    P, A = judge.base_world(paths, log)
    base_raw = fit.load_raw("B0", paths)[0]
    base = judge.staged_frames(base_raw, P, A)
    st, ko, bu, gy, sl = [], [], [], [], []
    for stage in spec.STAGES:
        r = stage_rows(stage, base, base_raw, P, A, paths)
        for acc, x in zip((st, ko, bu, gy, sl), r):
            acc += x
    bz = [{"строка": spec.LABEL["B0"], "М17 dev КЛ1": judge.m17(judge.losses(base, "F")), "М17 dev срез": judge.m17(judge.losses(base, "G")), "ref КЛ1": spec.REF_DEV_BASE, "ref срез": spec.REF_DEV}, h41_reference(log)]
    stu = pd.DataFrame(st)
    pmin = stu.groupby("ступень")["p DM"].min().fillna(1.0).to_dict()
    h = R5.holm(pmin)
    stu["p DM, Холм на 2 (справочно)"] = [h[s] for s in stu["ступень"]]
    reads = pd.DataFrame(log).drop_duplicates().sort_values("file").reset_index(drop=True)
    return {"stupeni": stu, "kontroli": pd.DataFrame(ko), "bazy": pd.DataFrame(bz), "bumagi": pd.concat(bu, ignore_index=True), "gody": pd.concat(gy, ignore_index=True), "slozhnost": pd.DataFrame(sl), "reads": reads}


def cover_table(w: fit.World) -> pd.DataFrame:
    """Пустые значения признаков на парах dev, обучающих строках якорей и строках оценки по годам (раскрытие покрытия)."""
    from models_v2.gl3v.t3 import eng
    sp, out = fit.T5.gf_spec(), []
    for c in (f"zt_{n}" for n in spec.NAMES):
        na = np.isnan(feat.attach(w.pr, w.Z, [c])[:, 0])
        cuts = [("пары dev, все", np.ones(len(na), bool))]
        cuts += [(f"обучение якоря {A}", np.isin(np.arange(len(na)), eng.make_split(w.pr, A, sp)[0])) for A in spec.ANCHORS]
        cuts += [(f"оценка {y}", (w.pr["date"].dt.year == y).to_numpy()) for y in spec.YEARS]
        out += [{"признак": c, "срез": name, "строк": int(k.sum()), "пусто": int((na & k).sum()), "доля пустых, %": 100.0 * float((na & k).sum()) / max(1, int(k.sum()))} for name, k in cuts]
    return pd.DataFrame(out)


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
    return R5.accepted_rows(pd.read_csv(p)) if p.exists() else []


def run(mode: str, paths) -> int:
    from models_v2.gl3v.lgbm_h5t import checks
    T = build(paths)
    if mode == "--check-reads":
        bad = checks.reads_problems(T["reads"].to_dict("records"))
        print(f"reads: чтений {len(T['reads'])}; " + ("OK" if not bad else f"РАСХОЖДЕНИЕ {bad}"))
        return 1 if bad else 0
    cols = ["ступень", "строка", "эффект dev, %", "лет лучше из 5", "худший год, %", "бумаг лучше из 17", "p DM", "эффект без хвоста 2019, %", "эффект без MTLR, %", "контроль сосед, %", "контроль сдвиг, %", "вердикт"]
    print(T["stupeni"][cols].to_string())
    print(T["kontroli"].to_string())
    print(T["bazy"].to_string())
    if mode == "--judge":
        print("write:", *[p.name for p in write(T)])
        return 0
    bad = check(T)
    print("check: OK" if not bad else f"check: РАСХОЖДЕНИЕ {bad}")
    return 1 if bad else 0
