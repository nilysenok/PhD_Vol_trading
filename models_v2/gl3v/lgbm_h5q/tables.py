"""Таблицы листа: ступени (строки приёма и вердикты (i)–(vii)), контроли, базы (GF175, B0.L, B0.N), бумаги, годы (риск для full), сложность, диагностика, чтения.

`build` считает всё из рядов обучения; `write` пишет csv; `check` сверяет записанное с пересборкой (ничего не пишет). Строки приёма — `spec.ROWS` («сама», «½ с GF175»; обе — КЛ1 → срез); кадры — `lgbm_h5l.frames.row_frames`.
Справочно (в вердикт не входят): эффект без 2020 года; контроль к B0.N; эффект H5-72 «сама» к B0.L («равное с равным») и B0.L к H5-7.SREZ. Диагностика — `diagnostics`.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h5b import judge, tables as T5t
from models_v2.gl3v.lgbm_h5c import rows as R5
from models_v2.gl3v.lgbm_h5l import frames
from models_v2.gl3v.lgbm_h5n import tables as TN
from models_v2.gl3v.lgbm_h5q import fit, spec

FILES = {"STUPENI.csv": "stupeni", "KONTROLI.csv": "kontroli", "BAZY.csv": "bazy", "BUMAGI.csv": "bumagi", "GODY_RISK.csv": "gody", "SLOZHNOST.csv": "slozhnost", "DIAG.csv": "diag", "READS.csv": "reads"}
FMT = "%.6f"
META_KEYS = ("anchor", "seed", "n_fit", "n_excluded", "n_clipped_hi", "n_out_hi", "n_out_lo", "n_eval", "n_linear_leaves", "max_abs_coef", "median_abs_coef", "n_extra", "ln", "n_trees", "leaves", "n_inputs",
             "max_tp_fit", "n_nan", "fit_sec")
row_def, ref_effect = TN.row_def, TN.ref_effect


def mean_dln(a: list, b: list) -> float:
    """Среднее |ln f_a − ln f_b| по строкам и зёрнам (сырые ряды до слоёв); ключи (дата, бумага) обязаны совпасть."""
    out = []
    for x, y in zip(a, b):
        assert x[["date", "ticker"]].equals(y[["date", "ticker"]]), "ключи рядов не совпадают"
        out.append(np.abs(np.log(x["f"].to_numpy(float)) - np.log(y["f"].to_numpy(float))))
    return float(np.concatenate(out).mean())


def diagnostics(raws: dict, metas: dict) -> pd.DataFrame:
    """Строки диагностики: расхождение прогнозов (сырые ряды) и размер коэффициентов, выходы за диапазон обучения, срабатывания потолка (по метам шагов)."""
    pairs = (("H5-72", "B0.L"), ("H5-72", "B0"), ("B0.L", "B0"), ("H5-72.N", "B0.N"))
    rows = [{"что": f"среднее |Δ ln f|: {a} к {b}", "значение": mean_dln(raws[a], raws[b])} for a, b in pairs]
    for cid in ("H5-72", "H5-72.N", "B0.L"):
        ms = metas[cid]
        ev = sum(m["n_eval"] for m in ms)
        rows += [{"что": f"{cid}: макс |β| листьев", "значение": max(m["max_abs_coef"] for m in ms)}, {"что": f"{cid}: медиана |β| (по шагам, медиана)", "значение": float(np.median([m["median_abs_coef"] for m in ms]))},
                 {"что": f"{cid}: листьев с коэффициентами (сумма по 9 шагам)", "значение": sum(m["n_linear_leaves"] for m in ms)}, {"что": f"{cid}: прогнозов оценки выше диапазона обучения", "значение": sum(m["n_out_hi"] for m in ms)},
                 {"что": f"{cid}: прогнозов оценки ниже диапазона обучения", "значение": sum(m["n_out_lo"] for m in ms)}, {"что": f"{cid}: срабатываний потолка ln f ≤ 30", "значение": sum(m["n_clipped_hi"] for m in ms)},
                 {"что": f"{cid}: прогнозов оценки всего (9 шагов)", "значение": ev}]
    return pd.DataFrame(rows)


def stage_rows(stage: str, base: list, base_raw: list, P, A, paths, ref_raw: list, bl: list) -> tuple:
    """(строки ступени, контролей, бумаг, годов, сложность) одной ступени; bl — кадры B0.L после слоёв (вторая база)."""
    cand_raw, meta = fit.load_raw(stage, paths)
    ctrl_raw = fit.load_raw(spec.CONTROLS[stage], paths)[0]
    st, ko, bu, gy = [], [], [], []
    for label, ens in spec.ROWS:
        cand, ctrl, ref = (frames.row_frames(r, base_raw, P, A, ens, True, base) for r in (cand_raw, ctrl_raw, ref_raw))
        b, c = judge.seed_pairs(base, cand)
        m, ce = judge.metrics(b, c), judge.control_effect(base, ctrl)
        cond = judge.conditions(m, {"контроль": ce})
        name, Lb, Lc = f"{stage} {label}", judge.losses(b, "F"), judge.losses(c, "G")
        n20 = (Lb["date"].dt.year != 2020).to_numpy()  # справочно: эффект без года 2020 (смена режима); в вердикт не входит
        re_ = ref_effect(ctrl, ref)
        eb = judge.eff(judge.m17(Lc), judge.m17(judge.losses(bl, "G"))) if not ens else None  # справочно: «сама» к B0.L (равное с равным)
        st.append({"ступень": stage, "строка": label, **m, "эффект без 2020 года (справочно), %": judge.eff(judge.m17(Lc[n20]), judge.m17(Lb[n20])), "контроль, %": ce,
                   "настройка на чужих признаках к B0.N (справочно), %": re_, "эффект к B0.L (справочно, только «сама»), %": eb, **{f"условие {k}": bool(v) for k, v in cond.items()}, "вердикт": judge.verdict(cond)})
        ko.append({"ступень": stage, "строка": label, "контроль": spec.CONTROLS[stage], "эффект к H5-7, %": ce, "порог (половина эффекта), %": spec.S5.HALF * m["эффект dev, %"],
                   "меньше половины": bool(m["эффект dev, %"] > 0 and ce < spec.S5.HALF * m["эффект dev, %"]), "к B0.N (справочно), %": re_})
        bu.append(judge.by_ticker(b, c, name))
        gy.append(judge.by_year(b, c, name))
    sl = [{"ступень": stage, **{k: mm.get(k) for k in META_KEYS}} for mm in meta]
    return st, ko, bu, gy, sl


def build(paths) -> dict:
    log: list = []
    P, A = judge.base_world(paths, log)
    base_raw, ref_raw = fit.load_raw("B0", paths)[0], fit.load_raw(spec.REFERENCE, paths)[0]
    (bl_raw, bl_meta), base = fit.load_raw(spec.BASE_LN, paths), judge.staged_frames(base_raw, P, A)
    bl = judge.staged_frames(bl_raw, P, A)
    st, ko, bu, gy, sl = [], [], [], [], []
    for stage in spec.STAGES:
        for acc, x in zip((st, ko, bu, gy, sl), stage_rows(stage, base, base_raw, P, A, paths, ref_raw, bl)):
            acc += x
    cand_raw, cand_meta = fit.load_raw("H5-72", paths)
    ctrl_raw, ctrl_meta = fit.load_raw("H5-72.N", paths)
    sl += [{"ступень": c, **{k: mm.get(k) for k in META_KEYS}} for c, ms in ((spec.BASE_LN, bl_meta), ("H5-72.N", ctrl_meta)) for mm in ms]
    refs = judge.staged_frames(ref_raw, P, A)
    m_b, m_l, m_r = (judge.m17(judge.losses(x, "G")) for x in (base, bl, refs))
    bz = [{"строка": spec.LABEL["B0"], "М17 dev КЛ1": judge.m17(judge.losses(base, "F")), "М17 dev срез": m_b, "ref КЛ1": spec.REF_DEV_BASE, "ref срез": spec.REF_DEV, "эффект к H5-7, %": 0.0},
          {"строка": "B0.L: GF175 на ln-входах (вторая база)", "М17 dev КЛ1": judge.m17(judge.losses(bl, "F")), "М17 dev срез": m_l, "ref КЛ1": None, "ref срез": None, "эффект к H5-7, %": judge.eff(m_l, m_b)},
          {"строка": "B0.N: GF175 на признаках соседа (справочно)", "М17 dev КЛ1": judge.m17(judge.losses(refs, "F")), "М17 dev срез": m_r, "ref КЛ1": None, "ref срез": None, "эффект к H5-7, %": judge.eff(m_r, m_b)}]
    reads = pd.DataFrame(log).drop_duplicates().sort_values("file").reset_index(drop=True)
    raws = {"B0": base_raw, "B0.N": ref_raw, "B0.L": bl_raw, "H5-72": cand_raw, "H5-72.N": ctrl_raw}
    diag = diagnostics(raws, {"H5-72": cand_meta, "H5-72.N": ctrl_meta, "B0.L": bl_meta})
    return {"stupeni": pd.DataFrame(st), "kontroli": pd.DataFrame(ko), "bazy": pd.DataFrame(bz), "bumagi": pd.concat(bu, ignore_index=True), "gody": pd.concat(gy, ignore_index=True),
            "slozhnost": pd.DataFrame(sl), "diag": diag, "reads": reads}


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
    from models_v2.gl3v.lgbm_h5q import checks
    T = build(paths)
    if mode == "--check-reads":
        bad = checks.reads_problems(T["reads"].to_dict("records"))
        print(f"reads: чтений {len(T['reads'])}; " + ("OK" if not bad else f"РАСХОЖДЕНИЕ {bad}"))
        return 1 if bad else 0
    cols = ["ступень", "строка", "эффект dev, %", "лет лучше из 5", "худший год, %", "бумаг лучше из 17", "p DM", "эффект без хвоста 2019, %", "эффект без MTLR, %", "эффект без 2020 года (справочно), %", "контроль, %",
            "настройка на чужих признаках к B0.N (справочно), %", "эффект к B0.L (справочно, только «сама»), %", "вердикт"]
    pd.set_option("display.width", 250)
    print(T["stupeni"][cols].to_string())
    for k in ("kontroli", "bazy", "diag"):
        print(T[k].to_string())
    if mode == "--judge":
        print("write:", *[p.name for p in write(T)])
        return 0
    bad = check(T)
    print("check: OK" if not bad else f"check: РАСХОЖДЕНИЕ {bad}")
    return 1 if bad else 0
