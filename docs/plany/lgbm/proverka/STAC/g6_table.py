"""G5 / G6: известные ответы проб и таблица «вариант — шаг 2019 — шаг 2021 — деревья» (М17 члена на строках года шага, без слоёв; ансамбль ½ ln F3 + ½ ln MON до слоёв)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib as L  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import g4_diag as G4  # noqa: E402
import g5_probe as G5  # noqa: E402

NAMES = {"P0": "все 234 как есть (известный ответ)", "P1": "собственные + стационарные (моя сборка 271)", "P2": "P1 + индекс времени (272)", "P3": "собственные + 71 уровень как есть (94)",
         "P4": "собственные + 140 стационарных как есть (163)", "P5": "P1 с ранней остановкой по 2 последним годам обучения (модель остановки)", "P5_refit": "P1: пересчёт на всём обучении с n = лучшей итерации",
         "P1x": "матрица проверяемого листа 271 (сверка обучения)", "P9": "все 234 + 108 преобразованных (342)", "P10": "собственные + 140 + медленные преобразованные d66, dev252 (54)",
         "P11": "собственные + 140 + быстрые преобразованные d5, d22 (54)", "P6": "собственные + 108 преобразованных (131)", "P7": "собственные + 140 + 108, переставленные по датам (271, контроль)", "P8": "собственные + индекс времени (24)"}


def load(p: str, mem: str, Y: int):
    base, tag = (p.split("_")[0], "_refit") if p.endswith("_refit") else ((p.split("_")[0], "_w") if p.endswith("_w") else (p, ""))
    npy, js = G5.paths(base, mem, Y, tag)
    if not npy.exists():
        return None, None
    return np.load(npy), json.loads(js.read_text())


def main() -> None:
    pn = L.load_panel()
    pr, X, y, cols = L.own_matrix61(pn)
    pr["tp"] = pr["tp22"]
    out, ens_rows, rows = [], [], []
    tests = {Y: np.flatnonzero((pr["date"].dt.year == Y).to_numpy()) for Y in L.YEARS}
    # --- известные ответы
    for Y in L.YEARS:
        for mem in G5.MEMBERS:
            raw, _ = load("P0", mem, Y)
            saved = G4.actual_f(mem, Y, pr, tests[Y])
            mine = np.clip(np.exp(raw), 1e-10, None)
            print(f"известный ответ P0 {mem} шаг {Y}: строк {len(raw)}, max |f − сохранённый f| = {np.abs(mine - saved).max():.3e}, max |Δ ln F| = {np.abs(np.log(mine) - np.log(saved)).max():.3e}")
            raw1, _ = load("P1", mem, Y)
            fs = sorted(L.H22S.glob(f"H22-61.{mem}.y{Y}.s42.b00.*.npy"), key=lambda q: q.stat().st_mtime)
            if raw1 is None:
                rx, _ = load("P1x", mem, Y)
                print(f"известный ответ P1x {mem} шаг {Y}: max |Δ raw| = {np.abs(rx - np.load(fs[-1])).max():.3e}")
                continue
            print(f"известный ответ P1 {mem} шаг {Y}: моя сборка 271 против сохранённого H22-61 b00 s42: max |Δ raw| = {np.abs(raw1 - np.load(fs[-1])).max():.3e} (файлов {len(fs)})")
            rx, _ = load("P1x", mem, Y)
            if rx is not None:
                print(f"известный ответ P1x {mem} шаг {Y}: матрица проверяемого листа, моё обучение против сохранённого H22-61 b00 s42: max |Δ raw| = {np.abs(rx - np.load(fs[-1])).max():.3e}")
    # --- таблица
    ref = {}
    for st, tag in (("H22-61", "ряд_лист_61"), ("H22-63", "ряд_лист_63")):
        for Y in L.YEARS:
            for mem in G5.MEMBERS:
                fs = sorted(L.H22S.glob(f"{st}.{mem}.y{Y}.s42.b00.*.npy"), key=lambda q: q.stat().st_mtime)
                ref[(tag, mem, Y)] = np.load(fs[-1])
                js = json.loads(fs[-1].with_suffix(".json").read_text())
                ref[(tag, mem, Y, "n")] = js["n_trees"]
    probes = ["P0", "P1", "P1x", "P2", "P3", "P4", "P5", "P5_refit", "P6", "P7", "P8", "P9", "P10", "P11"]
    res = {}
    for p in probes:
        for Y in L.YEARS:
            lf = {}
            for mem in G5.MEMBERS:
                raw, js = load(p, mem, Y)
                if raw is None:
                    break
                lf[mem] = raw
                res[(p, mem, Y, "n")] = js["n_trees"]
            if len(lf) == 2:
                res[(p, Y)] = lf
    def m17(Y, raw):
        d = pr.loc[tests[Y], ["ticker", "y"]]
        return G4.m17(d["ticker"], G4.qlike(d["y"].to_numpy(), np.clip(np.exp(raw), 1e-10, None)))
    def mk(lf, Y):
        mk_ = (lf["F3"] + lf["MON"]) / 2
        d = G4.decomp(pr, tests[Y], mk_)
        return m17(Y, lf["F3"]), m17(Y, lf["MON"]), m17(Y, mk_), d
    for p in probes:
        r = {"проба": p, "вариант": NAMES[p]}
        for Y in L.YEARS:
            if (p, Y) not in res:
                continue
            f3, mon, en, d = mk(res[(p, Y)], Y)
            r.update({f"F3_{Y}": f3, f"MON_{Y}": mon, f"ENS_{Y}": en, f"деревья_F3/MON_{Y}": f"{res[(p, 'F3', Y, 'n')]}/{res[(p, 'MON', Y, 'n')]}",
                      f"sd_рынок_f_{Y}": d["sd_рынок_f"], f"corr_рынок_{Y}": d["corr_рынок(дата)"], f"смещение_{Y}": d["смещение_ln(y/f)"]})
        rows.append(r)
    for tag, nm in (("ряд_лист_61", "H22-61 сохранённый (b00, зерно 42)"), ("ряд_лист_63", "H22-63 сохранённый (23 собственных, b00, зерно 42)")):
        r = {"проба": tag, "вариант": nm}
        for Y in L.YEARS:
            lf = {m: ref[(tag, m, Y)] for m in G5.MEMBERS}
            f3, mon, en, d = mk(lf, Y)
            r.update({f"F3_{Y}": f3, f"MON_{Y}": mon, f"ENS_{Y}": en, f"деревья_F3/MON_{Y}": f"{ref[(tag, 'F3', Y, 'n')]}/{ref[(tag, 'MON', Y, 'n')]}",
                      f"sd_рынок_f_{Y}": d["sd_рынок_f"], f"corr_рынок_{Y}": d["corr_рынок(дата)"], f"смещение_{Y}": d["смещение_ln(y/f)"]})
        rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(L.OUT / "G6_probes.csv", index=False)
    cols_show = ["проба", "вариант"] + [f"{k}_{Y}" for Y in L.YEARS for k in ("F3", "MON", "ENS", "деревья_F3/MON", "sd_рынок_f", "corr_рынок")]
    with pd.option_context("display.width", 300, "display.max_columns", 40, "display.float_format", "{:.4f}".format, "display.max_colwidth", 70):
        print(t[cols_show].to_string(index=False))
    n_models = len(list(L.OUT.glob("probe.*.json")))
    (L.OUT / "G6_count.txt").write_text(f"файлов моделей проб (json): {n_models}\n")
    print(f"обученных моделей (json-мета проб; P5 = 2 на пару): {n_models}")


if __name__ == "__main__":
    main()
