"""Известные ответы (первая строка счёта), монотонность на реальной модели и сверка карточек с REGISTR.md.

`base`: ENS.K М17 dev 0,434424 (код слоёв `lgbm_h22bag.score`), H22-60.BAG 0,459742 и BAG8 0,459145 из сохранённых рядов членов; таблица H22-63 из сохранённых рядов `h22s` (код `lgbm_h22s`) —
строка `STAC_SVODKA.csv` текстом побитно.
`run`: при выключенных новых параметрах путь обучения даёт действующий член побитно (шаг 2017, зерно 42, весь набор): 234 столбца — `T3c3.NOES.h22.s42`, `T3c11.M22.h22.s42`; 23 столбца — ряды H22-63.
`mono_probe`: MON H22-91 (линейные листья + монотонность 7) на реальных строках: прогноз не убывает по каждому из 7 столбцов на сетке (шаг 2017, зерно 42; модель не сохраняется).
"""
from __future__ import annotations

import hashlib
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22a import load
from models_v2.gl3v.lgbm_h22bag import score as SB
from models_v2.gl3v.lgbm_h22n import ens, known as K, panel
from models_v2.gl3v.lgbm_h22r import define as D, store as ST, train
from models_v2.gl3v.lgbm_h22s import outputs as OS, store as S22
from models_v2.gl3v.lgbm_irao import probe as P
from models_v2.gl3v.t3c7 import fit as f7

REPO = Path(__file__).resolve().parents[3]
DOC = REPO / "docs/plany/lgbm/gipotezy_h22_r17"
DOC22 = REPO / "docs/plany/lgbm/gipotezy_h22_r11"
SAVED = {"F3": "T3c3.NOES.h22.s42.parquet", "MON": "T3c11.M22.h22.s42.parquet"}
M17_BAG, M17_BAG8 = 0.459742, 0.459145


def base(root) -> int:
    R = OS.compute(root, S22.Mats(root), ["H22-63"])
    w = R["w"]
    b = SB.base_line(w)
    m16, m8 = ens.own_m17(w["D"], w["S"]["BAG.ALL"]), ens.own_m17(w["D"], w["S"]["BAG8.ALL"])
    mine = OS.svodka(R).to_csv(index=False, float_format=OS.FMT).splitlines()[1]
    ref = next((ln for ln in (DOC22 / "STAC_SVODKA.csv").read_text().splitlines() if ln.startswith("H22-63,")), "")
    ok = abs(b["m17_ensk"] - SB.M17_ENSK) < SB.TOL and abs(m16 - M17_BAG) < SB.TOL and abs(m8 - M17_BAG8) < SB.TOL and b["dlnf_ens"] == 0.0 and mine == ref
    print(f"base: М17 ENS.K = {b['m17_ensk']:.6f} (ожидается {SB.M17_ENSK}); H22-60.BAG = {m16:.6f} (ожидается {M17_BAG}); BAG8 = {m8:.6f} (ожидается {M17_BAG8}); max |Δ ln F| слоёв: {b['dlnf_ens']}")
    print(f"base: таблица H22-63 из рядов h22s текстом = строка STAC_SVODKA.csv: {mine == ref}")
    if mine != ref:
        print("  моя :", mine, "\n  файл:", ref)
    print("base: OK" if ok else "base: НЕ СОШЛОСЬ — стоп")
    return 0 if ok else 1


def same_as_saved(pr, res, root, member: str) -> tuple:
    test = P.split(pr, 2017)[2]
    mine = pr.loc[test, ["date", "ticker"]].assign(rv=pr.loc[test, "y"].to_numpy(), f=P.f_of(res["raw"]))
    sv = load.read_series(root, load.T3 + SAVED[member])
    d, keys_ok, bit = K.diff(mine, sv[sv["date"].dt.year == 2017])
    return d, keys_ok, bit, len(mine)


def run(root) -> int:
    pr, X, y, cols = panel.build_matrix(root)
    ok = True
    for member in D.MEMBERS:
        res = train.fit_one("H22-90", member, pr, X, y, cols, 2017, 42, 0, on=False)
        d, keys_ok, bit, n = same_as_saved(pr, res, root, member)
        print(f"known: {member} H22-90 без новых параметров, 234 столбца, шаг 2017 s42: строк {n}, деревьев {res['meta']['n_trees']}, max |Δ ln F| к сохранённому ряду = {d}, ключи: {keys_ok}, побитно: {bit}")
        ok = ok and keys_ok and bit and d == 0.0
    m22 = S22.Mats(root)
    pr3, X3, y3, cols3, msha3 = m22.get("H22-63")
    dsha, code22 = panel.data_sha(root), S22.code_sha()
    for member in D.MEMBERS:
        res = train.fit_one("H22-91", member, pr3, X3, y3, cols3, 2017, 42, 0, on=False)
        ref = S22.load_raw("H22-63", member, 2017, 42, 0, dsha, msha3, code22)
        same = np.array_equal(res["raw"], ref)
        print(f"known: {member} H22-91 без новых параметров, 23 столбца, шаг 2017 s42: деревьев {res['meta']['n_trees']}, = ряд H22-63 побитно: {same}, max |Δ| = {float(np.abs(res['raw'] - ref).max())}")
        ok = ok and same
    print("known: DONE" if ok else "known: НЕ СОШЛОСЬ — стоп")
    return 0 if ok else 1


def mono_grid(model, X, cols, rows, n_grid: int = 25) -> tuple:
    """(сеток с нарушением неубывания, всего сеток) по 7 столбцам монотонности: значение столбца пробегает квантили 1…99 % обучающей матрицы при прочих признаках строки неизменных."""
    bad = tot = 0
    for c in f7.MONO:
        j = cols.index(c)
        grid = np.quantile(X[:, j], np.linspace(0.01, 0.99, n_grid))
        for r in rows:
            Z = np.tile(r, (n_grid, 1))
            Z[:, j] = grid
            bad, tot = bad + int((np.diff(model.predict(Z)) < -1e-12).any()), tot + 1
    return bad, tot


def mono_probe(root, n_rows: int = 40) -> int:
    """Совместимость монотонности MON с линейными листьями на реальной матрице H22-63 (шаг 2017, зерно 42, весь набор; диагностика, ряды не пишутся, качество не считается): модель с линейными листьями
    и монотонностью 7 против контроля без линейных листьев. Ожидание: контроль — 0 нарушений; с линейными листьями — нарушения есть (решение H22-91: MON без линейных листьев)."""
    pr, X, y, cols, _ = ST.Mats(root).get("H22-91")
    test = P.split(pr, 2017)[2]
    rows = X[np.random.default_rng(0).choice(test, n_rows, replace=False)]
    out = {}
    for name, over in (("MON + линейные листья", D.EXTRA["H22-91"]), ("MON (контроль, листья-константы)", {})):
        res = P.fit_model(pr, X, y, cols, 2017, 42, mono=True, **over)
        fl = train.model_flags(res["m"].booster_)
        out[name] = mono_grid(res["m"], X, cols, rows)
        print(f"mono-probe: {name}: деревьев {res['n_trees']}, линейных листьев {fl['lin_leaves']}, монотонность в модели {fl['monotone']} столбцов; нарушений на сетках: {out[name][0]} из {out[name][1]}")
    ok = out["MON (контроль, листья-константы)"][0] == 0
    print("mono-probe: контроль чист; линейные листья монотонность " + ("НЕ нарушили (совместимы)" if out["MON + линейные листья"][0] == 0 else "нарушили (несовместимы): MON ступени H22-91 — без линейных листьев"))
    return 0 if ok else 1


def mon_equal(root) -> int:
    """MON ступени H22-91 (без линейных листьев) = MON H22-63 побитно по всем 135 готовым рядам (самосогласованность: те же входы, схема, зёрна, b)."""
    mats, m22 = ST.Mats(root), S22.Mats(root)
    ms, m63 = mats.get("H22-91")[4], m22.get("H22-63")[4]
    dsha, code, code22, bad, n = panel.data_sha(root), ST.code_sha(), S22.code_sha(), 0, 0
    for (_, m, Y, s, b) in ST.jobs(("H22-91",)):
        if m == "MON":
            n += 1
            bad += int(not np.array_equal(ST.load_raw("H22-91", m, Y, s, b, dsha, ms, code), S22.load_raw("H22-63", m, Y, s, b, dsha, m63, code22)))
    print(f"mon-equal: MON H22-91 = MON H22-63 побитно: {n - bad} из {n} рядов; матрицы одинаковы: {ms == m63}")
    return 0 if bad == 0 and ms == m63 and n == 135 else 1


def cards_bad(doc: Path = DOC, data_dir: Path = ST.OUT) -> list:
    """Список расхождений (пусто — OK): sha файлов из REGISTR.md; ряды кандидата не старше регистрации."""
    reg = (Path(doc) / "REGISTR.md").read_text()
    bad = []
    for fid, rel, sha in re.findall(r"^\| (\S+) \| `([^`]+)` \| ([0-9a-f]{64}) \|", reg, re.M):
        p = REPO / rel
        if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != sha:
            bad.append(f"{fid}: sha не совпал")
    m = re.search(r"REGISTERED_AT: (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) MSK", reg)
    if not m:
        return bad + ["нет REGISTERED_AT"]
    t0 = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone(timedelta(hours=3))).timestamp()
    if Path(data_dir).exists():
        bad += [f"{p.name}: старше регистрации" for p in sorted(Path(data_dir).glob("H22-9*.json")) if p.stat().st_mtime < t0]
    return bad
