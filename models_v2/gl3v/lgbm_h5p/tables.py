"""Таблицы листа: ступени (строки приёма и вердикты (i)–(vii)), контроли, база (GF175), бумаги, годы (риск для full), сложность, вес a (H5-61), чтения.

`build` считает всё из рядов (H5-65 — обучение, H5-61 — смесь без обучения); `write` пишет csv; `check` сверяет записанное с пересборкой (ничего не пишет). Только dev.
Кадры строк: H5-65 — `lgbm_h5l.frames.row_frames` (сама / ½ с GF175, с КЛ1), H5-61 — `blend.mix_frames` (смесь PIT; контроль — h1 соседней бумаги).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h5b import judge, tables as T5t
from models_v2.gl3v.lgbm_h5c import rows as R5
from models_v2.gl3v.lgbm_h5l import frames as LFR
from models_v2.gl3v.lgbm_h5p import blend, fit, spec

FILES = {"STUPENI.csv": "stupeni", "KONTROLI.csv": "kontroli", "BAZY.csv": "bazy", "BUMAGI.csv": "bumagi", "GODY_RISK.csv": "gody", "SLOZHNOST.csv": "slozhnost", "WEIGHT_A.csv": "weight", "READS.csv": "reads"}
FMT = "%.6f"
META_KEYS = ("anchor", "seed", "n_fit", "n_dropped_closure", "edge", "max_tp_target", "n_trees", "leaves", "n_inputs", "horizons", "n_nan", "fit_sec")


def row_def(stage: str, label: str) -> bool:
    """Ансамбль с GF175 (строка «½») по метке строки приёма."""
    for lab, ens in spec.ROWS[stage]:
        if lab == label:
            return ens
    raise KeyError(f"{stage}: нет строки {label!r}")


def verdict_row(stage: str, label: str, base: list, cand: list, ctrl: list, extra: dict) -> tuple:
    """(строка ступени, строка контроля, бумаги, годы) одной строки приёма: кадры cand / ctrl уже после `staged`."""
    b, c = judge.seed_pairs(base, cand)
    m, ce = judge.metrics(b, c), judge.control_effect(base, ctrl)
    cond = judge.conditions(m, {"контроль": ce})
    name, Lb, Lc = f"{stage} {label}", judge.losses(b, "F"), judge.losses(c, "G")
    n20 = (Lb["date"].dt.year != 2020).to_numpy()  # справочно: эффект без года 2020 (смена режима); в вердикт не входит
    st = {"ступень": stage, "строка": label, **m, "эффект без 2020 года (справочно), %": judge.eff(judge.m17(Lc[n20]), judge.m17(Lb[n20])), "контроль, %": ce,
          **{f"условие {k}": bool(v) for k, v in cond.items()}, "вердикт": judge.verdict(cond), **extra}
    ko = {"ступень": stage, "строка": label, "контроль": spec.CONTROLS[stage], "эффект к H5-7, %": ce, "порог (половина эффекта), %": spec.S5.HALF * m["эффект dev, %"],
          "меньше половины": bool(m["эффект dev, %"] > 0 and ce < spec.S5.HALF * m["эффект dev, %"])}
    return st, ko, judge.by_ticker(b, c, name), judge.by_year(b, c, name)


def weight_rows(stage: str, label: str, frs: list) -> list:
    """Среднее a по годам dev (H5-61): по зёрнам усреднённое среднее a года."""
    yr = frs[0]["date"].dt.year.to_numpy()
    return [{"ступень": stage, "строка": label, "год": y, "среднее a": float(np.mean([f["a"].to_numpy()[yr == y].mean() for f in frs]))} for y in spec.YEARS]


def stage61(base_raw: list, base: list, P, A, log: list) -> tuple:
    """(строка приёма H5-61: ступень, контроль, бумаги, годы; строки веса a): смесь PIT и контроль «h1 соседней бумаги». Обучений нет."""
    h1 = blend.load_h1(log)
    (cand, miss), (ctrl, _) = blend.mix_frames(base_raw, h1, P, A), blend.mix_frames(base_raw, h1, P, A, shift=1)
    ex = {"среднее a": float(np.mean([f["a"].mean() for f in cand])), "среднее a контроль": float(np.mean([f["a"].mean() for f in ctrl])), "строк без h1 (зерно 42)": miss[0]}
    wt = weight_rows("H5-61", spec.ROW_MIX, cand) + weight_rows("H5-61 контроль", spec.ROW_MIX, ctrl)
    return verdict_row("H5-61", spec.ROW_MIX, base, cand, ctrl, ex), wt


def stage65(base_raw: list, base: list, P, A, paths) -> tuple:
    """(строки приёма H5-65 (сама, ½): кортежи verdict_row; мета шагов)."""
    cand_raw, meta = fit.load_raw("H5-65", paths)
    ctrl_raw = fit.load_raw(spec.CONTROLS["H5-65"], paths)[0]
    rows = []
    for label, ens in spec.ROWS["H5-65"]:
        cand, ctrl = (LFR.row_frames(r, base_raw, P, A, ens, True, base) for r in (cand_raw, ctrl_raw))
        rows.append(verdict_row("H5-65", label, base, cand, ctrl, {}))
    return rows, [{"ступень": "H5-65", **{k: mm.get(k) for k in META_KEYS}} for mm in meta]


def build(paths, only61: bool = False) -> dict:
    """Все таблицы; only61 — только H5-61 (до готовности обучений H5-65), без Холма и записи."""
    log: list = []
    P, A = judge.base_world(paths, log)
    base_raw = fit.load_raw("B0", paths)[0]
    base = judge.staged_frames(base_raw, P, A)
    rows, sl = ([], []) if only61 else stage65(base_raw, base, P, A, paths)
    r61, wt = stage61(base_raw, base, P, A, log)
    rows.append(r61)
    st, ko, bu, gy = ([r[i] for r in rows] for i in range(4))
    stu = pd.DataFrame(st)
    stu["p DM, Холм на 2 (справочно)"] = stu["ступень"].map(R5.holm(stu.groupby("ступень")["p DM"].min().fillna(1.0).to_dict()))
    bz = [{"строка": spec.LABEL["B0"], "М17 dev КЛ1": judge.m17(judge.losses(base, "F")), "М17 dev срез": judge.m17(judge.losses(base, "G")), "ref КЛ1": spec.REF_DEV_BASE, "ref срез": spec.REF_DEV}]
    reads = pd.DataFrame(log).drop_duplicates().sort_values("file").reset_index(drop=True)
    return {"stupeni": stu, "kontroli": pd.DataFrame(ko), "bazy": pd.DataFrame(bz), "bumagi": pd.concat(bu, ignore_index=True), "gody": pd.concat(gy, ignore_index=True), "slozhnost": pd.DataFrame(sl),
            "weight": pd.DataFrame(wt), "reads": reads}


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


def h61_known(T: dict) -> tuple:
    """(ok, строка): эффект H5-61 к H5-7.SREZ сходится с диагностикой В19-SV5 (+0,224 %) в пределах 0,02 п. п."""
    e = float(T["stupeni"].query("ступень == 'H5-61'")["эффект dev, %"].iloc[0])
    return abs(e - spec.REF_H61_PIT) <= spec.H61_TOL, f"H5-61 эффект {e:+.4f} % (диагностика В19-SV5 {spec.REF_H61_PIT:+.3f} %, допуск {spec.H61_TOL})"


def run(mode: str, paths) -> int:
    from models_v2.gl3v.lgbm_h5p import checks
    T = build(paths, only61=(mode == "--h61"))
    if mode == "--check-reads":
        bad = checks.reads_problems(T["reads"].to_dict("records"))
        print(f"reads: чтений {len(T['reads'])}; " + ("OK" if not bad else f"РАСХОЖДЕНИЕ {bad}"))
        return 1 if bad else 0
    cols = ["ступень", "строка", "эффект dev, %", "лет лучше из 5", "худший год, %", "бумаг лучше из 17", "p DM", "эффект без хвоста 2019, %", "эффект без MTLR, %", "эффект без 2020 года (справочно), %", "контроль, %", "вердикт"]
    pd.set_option("display.width", 250)
    print(T["stupeni"][cols].to_string())
    print(T["kontroli"].to_string())
    ok, line = h61_known(T)
    print("known:", line, "OK" if ok else "РАСХОЖДЕНИЕ — разбор до причины")
    if mode == "--h61":  # только H5-61 (до обучений H5-65): печать без записи
        print(T["weight"].to_string())
        return 0 if ok else 1
    if mode == "--judge":
        print("write:", *[p.name for p in write(T)])
        return 0 if ok else 1
    bad = check(T)
    print("check: OK" if not bad else f"check: РАСХОЖДЕНИЕ {bad}")
    return 1 if bad else 0
