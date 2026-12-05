"""Таблицы листа: ступени (строки приёма и вердикты (i)–(vii)), контроли, базы (GF175, B0.N), бумаги, годы (риск для full), сложность, чтения.

`build` считает всё из рядов обучения; `write` пишет csv; `check` сверяет записанное с пересборкой (ничего не пишет). Строки приёма — `spec.ROWS` («сама», «½ с GF175»; обе — КЛ1 → срез); кадры — `lgbm_h5l.frames.row_frames`.
Справочный столбец «эффект настройки на чужих признаках к B0.N» (в вердикт не входит): 100·(1 − М17 контроля / М17 B0.N), обе — под той же формулой строки.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from models_v2.gl3v.lgbm_h5b import judge, tables as T5t
from models_v2.gl3v.lgbm_h5c import rows as R5
from models_v2.gl3v.lgbm_h5l import frames
from models_v2.gl3v.lgbm_h5n import fit, spec

FILES = {"STUPENI.csv": "stupeni", "KONTROLI.csv": "kontroli", "BAZY.csv": "bazy", "BUMAGI.csv": "bumagi", "GODY_RISK.csv": "gody", "SLOZHNOST.csv": "slozhnost", "READS.csv": "reads"}
FMT = "%.6f"
META_KEYS = ("anchor", "seed", "n_fit", "n_excluded", "n_clipped_hi", "n_linear_leaves", "max_abs_coef", "n_extra", "n_trees", "leaves", "n_inputs", "max_tp_fit", "n_nan", "fit_sec")


def row_def(label: str) -> bool:
    """Ансамбль с GF175 (да / нет) строки приёма по метке."""
    for lab, ens in spec.ROWS:
        if lab == label:
            return ens
    raise KeyError(f"нет строки {label!r}")


def ref_effect(ctrl: list, ref: list) -> float:
    """Эффект настройки на чужих признаках к GF175 на чужих признаках (кадры после `staged_frames`, оба по G); плюс — настройка помогает и на чужих признаках."""
    return judge.eff(judge.m17(judge.losses(ctrl, "G")), judge.m17(judge.losses(ref, "G")))


def stage_rows(stage: str, base: list, base_raw: list, P, A, paths, ref_raw: list) -> tuple:
    """(строки ступени, контролей, бумаг, годов, сложность) одной ступени."""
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
        re = ref_effect(ctrl, ref)
        st.append({"ступень": stage, "строка": label, **m, "эффект без 2020 года (справочно), %": judge.eff(judge.m17(Lc[n20]), judge.m17(Lb[n20])), "контроль, %": ce,
                   "настройка на чужих признаках к B0.N (справочно), %": re, **{f"условие {k}": bool(v) for k, v in cond.items()}, "вердикт": judge.verdict(cond)})
        ko.append({"ступень": stage, "строка": label, "контроль": spec.CONTROLS[stage], "эффект к H5-7, %": ce, "порог (половина эффекта), %": spec.S5.HALF * m["эффект dev, %"],
                   "меньше половины": bool(m["эффект dev, %"] > 0 and ce < spec.S5.HALF * m["эффект dev, %"]), "к B0.N (справочно), %": re})
        bu.append(judge.by_ticker(b, c, name))
        gy.append(judge.by_year(b, c, name))
    sl = [{"ступень": stage, **{k: mm.get(k) for k in META_KEYS}} for mm in meta]
    return st, ko, bu, gy, sl


def build(paths) -> dict:
    log: list = []
    P, A = judge.base_world(paths, log)
    base_raw, ref_raw = fit.load_raw("B0", paths)[0], fit.load_raw(spec.REFERENCE, paths)[0]
    base = judge.staged_frames(base_raw, P, A)
    st, ko, bu, gy, sl = [], [], [], [], []
    for stage in spec.STAGES:
        for acc, x in zip((st, ko, bu, gy, sl), stage_rows(stage, base, base_raw, P, A, paths, ref_raw)):
            acc += x
    sl += [{"ступень": c, **{k: mm.get(k) for k in META_KEYS}} for c in (spec.REFERENCE,) + tuple(spec.CONTROLS.values()) for mm in fit.load_raw(c, paths)[1]]
    refs = judge.staged_frames(ref_raw, P, A)
    bz = [{"строка": spec.LABEL["B0"], "М17 dev КЛ1": judge.m17(judge.losses(base, "F")), "М17 dev срез": judge.m17(judge.losses(base, "G")), "ref КЛ1": spec.REF_DEV_BASE, "ref срез": spec.REF_DEV},
          {"строка": "B0.N: GF175 на признаках соседа (справочно)", "М17 dev КЛ1": judge.m17(judge.losses(refs, "F")), "М17 dev срез": judge.m17(judge.losses(refs, "G")), "ref КЛ1": None, "ref срез": None}]
    stu = pd.DataFrame(st)
    h = R5.holm(stu.groupby("ступень")["p DM"].min().fillna(1.0).to_dict())
    stu["p DM, Холм на 2 (справочно)"] = [h[s] for s in stu["ступень"]]
    reads = pd.DataFrame(log).drop_duplicates().sort_values("file").reset_index(drop=True)
    return {"stupeni": stu, "kontroli": pd.DataFrame(ko), "bazy": pd.DataFrame(bz), "bumagi": pd.concat(bu, ignore_index=True), "gody": pd.concat(gy, ignore_index=True), "slozhnost": pd.DataFrame(sl), "reads": reads}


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
    from models_v2.gl3v.lgbm_h5n import checks
    T = build(paths)
    if mode == "--check-reads":
        bad = checks.reads_problems(T["reads"].to_dict("records"))
        print(f"reads: чтений {len(T['reads'])}; " + ("OK" if not bad else f"РАСХОЖДЕНИЕ {bad}"))
        return 1 if bad else 0
    cols = ["ступень", "строка", "эффект dev, %", "лет лучше из 5", "худший год, %", "бумаг лучше из 17", "p DM", "эффект без хвоста 2019, %", "эффект без MTLR, %", "эффект без 2020 года (справочно), %", "контроль, %",
            "настройка на чужих признаках к B0.N (справочно), %", "вердикт"]
    pd.set_option("display.width", 250)
    print(T["stupeni"][cols].to_string())
    print(T["kontroli"].to_string())
    print(T["bazy"].to_string())
    if mode == "--judge":
        print("write:", *[p.name for p in write(T)])
        return 0
    bad = check(T)
    print("check: OK" if not bad else f"check: РАСХОЖДЕНИЕ {bad}")
    return 1 if bad else 0
