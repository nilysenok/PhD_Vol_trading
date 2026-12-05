"""Таблицы листа: ступени (4 строки приёма и вердикты (i)–(viii)), контроли, базы (GF175, B0X), бумаги, годы (риск для full), сложность, входы блоков (пустые, давность), чтения.

`build` считает всё из рядов обучения; `write` пишет csv; `check` сверяет записанное с пересборкой (ничего не пишет). (viii) — условие В16: плюс в «мире с исключением» (кандидат с исключением против базы с исключением).
Строки приёма: «сама» (КЛ1 → срез над рядом ступени) и «½ с GF175» (геометрическое среднее сырых прогнозов B0 и ступени того же зерна, затем КЛ1 → срез; вес не подбирается). Только dev.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h5b import judge, tables as T5t
from models_v2.gl3v.lgbm_h5c import rows as R5
from models_v2.gl3v.lgbm_h5v import ext, fit, spec

ROWS = R5.ROWS
FILES = {"STUPENI.csv": "stupeni", "KONTROLI.csv": "kontroli", "BAZY.csv": "bazy", "BUMAGI.csv": "bumagi", "GODY_RISK.csv": "gody", "SLOZHNOST.csv": "slozhnost", "BLOK.csv": "blok", "READS.csv": "reads"}
FMT = "%.6f"


def row_raw(cand: list, row: str, base_raw: list) -> list:
    """Сырые ряды зёрен строки: ступень сама или её ½-ансамбль с базой (B0 или B0X в мире с исключением)."""
    return cand if row == ROWS[0] else R5.ens_raw(base_raw, cand)


def raw_row(cfg_id: str, row: str, paths) -> list:
    return row_raw(fit.load_raw(cfg_id, paths)[0], row, fit.load_raw("B0", paths)[0])


def block_table(w: fit.World, log: list | None = None) -> pd.DataFrame:
    """Признаки блоков: источник, сдвиг, пустые на всех парах dev и на строках оценки 2017–2021, давность значения (сдвиг 1: календарных дней — максимум, доля больше 4 дней на строках оценки)."""
    R = {n: ext.read_series(n, log=log) for n in spec.SERIES}
    sf, ev, out = ext.source_features(R), (w.pr["date"].dt.year >= 2017).to_numpy(), []
    for f in spec.FEATS_ALL:
        src = spec.FEAT_SRC[f]
        Z = ext.attach(w.pr, w.T, (f,))[:, 0]
        na, shift = np.isnan(Z), spec.SERIES[src][3]
        st = ext.staleness(sf[f], pd.DatetimeIndex(w.pr["date"].to_numpy())) if shift == 1 else np.full(len(w.pr), np.nan)
        out.append({"признак": f, "источник": src, "сдвиг, сессий": shift, "блоки": "".join(b for b, v in spec.BLOCKS.items() if f in v), "строк пар dev": len(Z), "пусто": int(na.sum()),
                    "строк оценки 2017–2021": int(ev.sum()), "пусто в оценке": int((na & ev).sum()), "доля пустых в оценке, %": 100.0 * float((na & ev).sum()) / int(ev.sum()),
                    "давность макс, дн": float(np.nanmax(st[ev])) if shift == 1 else float("nan"), "доля давности > 4 дн в оценке, %": 100.0 * float(np.nanmean(st[ev] > 4)) if shift == 1 else float("nan")})
    return pd.DataFrame(out)


def build(paths) -> dict:
    log: list = []
    w = fit.World(paths, log)
    P, A = judge.base_world(paths, log)
    base_raw, bx_raw = fit.load_raw("B0", paths)[0], fit.load_raw("B0X", paths)[0]
    base, base_x = judge.staged_frames(base_raw, P, A), judge.staged_frames(bx_raw, P, A)
    st, ko, bu, gy, sl, pmin = [], [], [], [], [], {}
    for stage in spec.STAGES:
        cand_raw, meta = fit.load_raw(stage, paths)
        ctrl_raw, x_raw = fit.load_raw(spec.CONTROL[stage], paths)[0], fit.load_raw(spec.XWORLD[stage], paths)[0]
        for row in ROWS:
            cand, cf = (judge.staged_frames(row_raw(r, row, base_raw), P, A) for r in (cand_raw, ctrl_raw))
            cx = judge.staged_frames(row_raw(x_raw, row, bx_raw), P, A)
            b, c = judge.seed_pairs(base, cand)
            m, ce = judge.metrics(b, c), judge.control_effect(base, cf)
            bx, cxx = judge.seed_pairs(base_x, cx)
            ex = judge.metrics(bx, cxx)["эффект dev, %"]
            pmin[stage] = min(pmin.get(stage, 1.0), 1.0 if m["p DM"] != m["p DM"] else m["p DM"])
            cond = judge.conditions(m, {"контроль": ce}) | {"(viii)": bool(ex > 0)}
            st.append({"ступень": stage, "строка": row, "входов": meta[0]["n_inputs"], "моделей бустинга на шаг": meta[0]["n_models"], **m, "эффект в мире с исключением, %": ex,
                       **{f"условие {k}": bool(v) for k, v in cond.items()}, "вердикт": judge.verdict(cond)})
            ko.append({"ступень": stage, "строка": row, "контроль": spec.CONTROL[stage], "эффект к H5-7, %": ce, "порог (половина эффекта), %": spec.S5.HALF * m["эффект dev, %"],
                       "меньше половины": bool(m["эффект dev, %"] > 0 and ce < spec.S5.HALF * m["эффект dev, %"])})
            bu.append(judge.by_ticker(b, c, f"{stage} {row}"))
            gy.append(judge.by_year(b, c, f"{stage} {row}"))
        sl += [{"ступень": stage, **{k: mm[k] for k in ("anchor", "seed", "n_fit", "n_excluded", "n_models", "n_trees", "leaves", "n_inputs", "max_tp_fit", "n_nan", "fit_sec")}} for mm in meta]
    bz = [{"строка": spec.LABEL["B0"], "М17 dev КЛ1": judge.m17(judge.losses(base, "F")), "М17 dev срез": judge.m17(judge.losses(base, "G")), "ref КЛ1": spec.REF_DEV_BASE, "ref срез": spec.REF_DEV},
          {**R5.reference(base, base_x, spec.LABEL["B0X"]), "ref срез": spec.REF_DEV_BASE_X}]
    reads = pd.DataFrame(log).drop_duplicates().sort_values("file").reset_index(drop=True)
    stu, h = pd.DataFrame(st), R5.holm(pmin)
    stu["p DM, Холм на 2 (справочно)"] = [h[s] for s in stu["ступень"]]
    return {"stupeni": stu, "kontroli": pd.DataFrame(ko), "bazy": pd.DataFrame(bz), "bumagi": pd.concat(bu, ignore_index=True), "gody": pd.concat(gy, ignore_index=True),
            "slozhnost": pd.DataFrame(sl), "blok": block_table(w, log), "reads": reads}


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
    from models_v2.gl3v.lgbm_h5v import checks, tail
    if mode == "--tail":
        return tail.run(paths)
    if mode == "--nan":
        w = fit.World(paths)
        T = block_table(w)
        Path(spec.TABLES).mkdir(parents=True, exist_ok=True)
        (Path(spec.TABLES) / "BLOK.csv").write_text(_csv(T))
        print(T.to_string())
        print("nan: OK")
        return 0
    T = build(paths)
    if mode == "--check-reads":
        bad = checks.reads_problems(T["reads"].to_dict("records"))
        print(f"reads: чтений {len(T['reads'])}; " + ("OK" if not bad else f"РАСХОЖДЕНИЕ {bad}"))
        return 1 if bad else 0
    cols = ["ступень", "строка", "эффект dev, %", "лет лучше из 5", "худший год, %", "бумаг лучше из 17", "p DM", "эффект без хвоста 2019, %", "эффект без MTLR, %", "эффект в мире с исключением, %", "вердикт"]
    print(T["stupeni"][cols].to_string())
    print(T["kontroli"].to_string())
    print(T["bazy"].to_string())
    if mode == "--judge":
        print("write:", *[p.name for p in write(T)])
        return 0
    bad = check(T)
    print("check: OK" if not bad else f"check: РАСХОЖДЕНИЕ {bad}")
    return 1 if bad else 0
