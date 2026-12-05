"""Лист В16-S0b: счёт h5 на dev — известные ответы (GF175 0,369363; `H5-7.SREZ` 0,361472), строки «сама» (КЛ1 → срез над рядом S0-N) и «½ с GF175» (геометрическое среднее сырых прогнозов, затем КЛ1 → срез),
правило приёма (i)–(vii) `lgbm_h5b.judge` к `H5-7.SREZ`, справочно — к базе с исключением B0X; контроль (vii) — S0-2 той же строки. Тест 2019 (замороженный протокол) — только у принятой строки.

Ряды GF175 (B0, B0X) — `lgbm_h5c.fit.load_raw` (импорт без правки). Файлы — `docs/plany/lgbm/s0/S0_DEV_H5.csv`, `S0_USLOVIYA_H5.csv`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h5b import judge, spec as S5, t19 as T19
from models_v2.gl3v.lgbm_h5c import fit as HF, rows as HR, spec as HSP
from models_v2.gl3v.lgbm_s0 import fit, fit5

VARS = ("S0-1", "S0-2", "S0-3", "S0-0")
CTL = {"S0-1": "S0-2", "S0-3": "S0-2"}
NOTE = {"S0-0": "с утечкой, не кандидат", "S0-3": "условный: 20 признаков без доказанной даты", "S0-2": "контроль: только 23 собственных", "S0-1": "кандидат"}
DOC = fit.REPO / "docs/plany/lgbm/s0"


def world(root, log: list) -> tuple:
    """(paths h5c, панель P, якорь A, сырые ряды B0, кадры базы GF175 → КЛ1 → срез = H5-7.SREZ, кадры B0X)."""
    pa = HSP.mk_paths(root)
    P, A = judge.base_world(pa, log)
    b0, bx = HF.load_raw("B0", pa)[0], HF.load_raw("B0X", pa)[0]
    return pa, P, A, b0, HR.frames(b0, P, A), HR.frames(bx, P, A)


def known(root) -> dict:
    """Первая строка счёта h5: М17 dev GF175 под КЛ1 и `H5-7.SREZ` под срезом; справочно B0X."""
    _, _, _, _, base, bx = world(root, [])
    a, b, c = judge.m17(judge.losses(base, "F")), judge.m17(judge.losses(base, "G")), judge.m17(judge.losses(bx, "G"))
    ok = abs(a - S5.REF_DEV_BASE) <= S5.M17_TOL and abs(b - S5.REF_DEV) <= S5.M17_TOL
    return {"GF175 М17 dev (КЛ1)": a, "известный_ответ_GF175": S5.REF_DEV_BASE, "H5-7.SREZ М17 dev": b, "известный_ответ_H5-7": S5.REF_DEV, "B0X под срезом (справочно)": c, "совпало": bool(ok)}


def known_s0_printed(root) -> dict:
    """Печатный S0 h5 (матрица диссертации, 234 признака, схема D, без исключения, seed 42) тем же кодом обучения = `T3.S0.h5.s42` побитно; заодно — среднее ln(f/RV) по годам (0 — без смещения)."""
    from models_v2.gl3v.lgbm_h22a import load
    mat = fit.build_matrix(root, "S0-0", 5)
    ref = load.read_series(root, load.T3 + "T3.S0.h5.s42.parquet")
    parts = [fit.fit_step("S0-0", 5, mat, Y, 42, "D")["test"] for Y in fit.YEARS]
    d = pd.concat(parts, ignore_index=True).merge(ref, on=["date", "ticker"], suffixes=("", "_r"), validate="one_to_one")
    bias = d.assign(y=d["date"].dt.year, lr=np.log(d["f"] / d["rv"])).groupby("y")["lr"].mean()
    dl = float(np.abs(np.log(d["f"] / d["f_r"])).max())
    return {"строк": len(d), "из_печатного": len(ref), "max_dlnF": dl, "ср_ln(f/RV)_по_годам": {int(k): round(float(v), 3) for k, v in bias.items()}, "совпало": bool(dl < 1e-9 and len(d) == len(ref))}


def kind_raw(kind: str, cand: list, b0: list) -> list:
    return cand if kind == "сама" else HR.ens_raw(b0, cand)


def build(root, loader=fit5.load_raw) -> dict:
    """Таблицы h5: строка на (вариант, вид); loader — ряды основной схемы (окно GF175, `fit5`) или схемы карточек E1 (`fit5e`); нет шага обучения с текущим ключом — отказ."""
    log: list = []
    pa, P, A, b0, base, bx = world(root, log)
    raws = {v: loader(root, v)[0] for v in VARS}
    rows, verd, frames = [], [], {}
    for v in VARS:
        for kind in HR.ROWS:
            raw = kind_raw(kind, raws[v], b0)
            frames[v, kind] = HR.frames(raw, P, A)
    for v in VARS:
        for kind in HR.ROWS:
            cand = frames[v, kind]
            ctrl = frames[CTL[v], kind] if v in CTL else cand
            m, cond, verdict, ce, ex = HR.verdict_row(base, cand, ctrl, bx)
            lab = verdict if v in CTL else ("с утечкой, не кандидат" if v == "S0-0" else "контроль, не кандидат")
            rows.append({"вариант": v, "строка": kind, "примечание": NOTE[v], "М17 КЛ1": judge.m17(judge.losses(cand, "F")), **m, "эффект к B0X, %": ex, "контроль S0-2, %": ce if v in CTL else float("nan"),
                         **{f"условие {k}": bool(x) for k, x in cond.items()}, "вердикт": lab})
            verd += [{"вариант": v, "строка": kind, "условие": k, "выполнено": "да" if x else "нет"} for k, x in cond.items()]
    leak = {kind: judge.eff(judge.m17(judge.losses(frames["S0-0", kind], "G")), judge.m17(judge.losses(frames["S0-1", kind], "G"))) for kind in HR.ROWS}
    return {"rows": pd.DataFrame(rows), "verdict": pd.DataFrame(verd), "leak_gain_pct": leak, "raws": raws, "b0": b0, "P": P, "A": A, "base": base}


def raw_diag(raws: dict, b0: list) -> pd.DataFrame:
    """Сырые ряды (до слоёв): по году и варианту — QLIKE (среднее по зёрнам и строкам), средний ln(f/RV) (знак «+» — завышение прогноза), доля строк f > 3·RV; строка GF175 (B0) для сравнения."""
    out = []
    for v, frames in {**raws, "GF175 (B0)": b0}.items():
        d = pd.concat(frames, ignore_index=True)
        d = d[d["rv"] > 0]
        d["ql"], d["lr"] = d["rv"] / d["f"] - np.log(d["rv"] / d["f"]) - 1.0, np.log(d["f"] / d["rv"])
        g = d.groupby(d["date"].dt.year)
        out.append(pd.DataFrame({"вариант": v, "QLIKE сырой (среднее по строкам и зёрнам, не М17)": g["ql"].mean(), "ср. ln(f/RV)": g["lr"].mean(), "доля f > 3·RV": g["lr"].apply(lambda s: float((s > np.log(3)).mean()))}).reset_index().rename(columns={"date": "год"}))
    return pd.concat(out, ignore_index=True)


def t19_of_accepted(R: dict) -> list:
    """Тест 2019 замороженного протокола — только у строк с вердиктом «принята» (S0-1, S0-3); у прочих не считается."""
    out = []
    for _, r in R["rows"].iterrows():
        if r["вердикт"] == "принята":
            out.append({"вариант": r["вариант"], "строка": r["строка"], **T19.run_stage(r["вариант"], True, kind_raw(r["строка"], R["raws"][r["вариант"]], R["b0"]), R["P"], R["A"])})
    return out


def main(mode: str, o: dict, repo) -> int:
    root = o["root"]
    if mode == "--known-h5":
        k, s = known(root), known_s0_printed(root)
        print(k)
        print("печатный S0 h5:", s)
        return 0 if k["совпало"] and s["совпало"] else 1
    e1 = o["scheme"] == "E1"
    from models_v2.gl3v.lgbm_s0 import fit5e
    R = build(root, fit5e.load_raw if e1 else fit5.load_raw)
    DOC.mkdir(parents=True, exist_ok=True)
    sfx = "_E1" if e1 else ""
    R["rows"].to_csv(DOC / f"S0_DEV_H5{sfx}.csv", index=False, float_format="%.6f")
    R["verdict"].to_csv(DOC / f"S0_USLOVIYA_H5{sfx}.csv", index=False)
    dg = raw_diag(R["raws"], R["b0"])
    dg.to_csv(DOC / f"S0_SYROJ_H5{sfx}.csv", index=False, float_format="%.6f")
    print(R["rows"].iloc[:, :14].to_string())
    print(dg.to_string())
    print("утечка: S0-0 лучше S0-1 на, %:", R["leak_gain_pct"])
    t = t19_of_accepted(R)
    print("тест 2019 (только принятые):", t if t else "не считался: принятых нет")
    return 0
