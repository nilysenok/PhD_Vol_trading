"""Одноразовые команды `--full` (ворота full вида, шаги 2017–2025) и `--t19` (тест 2019 вида). Условия — как у `lgbm_h1g.gate`; в листе на реальных данных не запускались.

Порядок: (1) последняя строка `VOROTA.csv` кандидата — «разрешено» и sha замыкания кода равен текущему; результата, ряда и записи об остановке нет; для `--full` есть отметка
`--dev-equal` и dev-ряд вида — всё ДО замка и ДО чтения данных; (2) замок-файл создаётся эксклюзивно; (3) чтение входов (предел дат 2026-02-03); (4) сверка базы F2f full ДО расчёта
(только full; сбой снимает замок); (5) опора выровнена и проверена на PIT; (6) расчёт; (7) сверка dev-части с dev-рядом вида побитно (full); (8) запись ряда и результата.
Любое исключение после замка пишет `GATE_ABORT.txt` и оставляет замок: повтор отказан. Тест 2019: обучение t⁺ ≤ 31.12.2017, 2018 — только остановка и K1p, дообучения на 2018 нет.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

from models_v2.gl3v.lgbm_h1a import metrics
from models_v2.gl3v.lgbm_h1f import devcmp, pipe, score, vorota
from models_v2.gl3v.lgbm_h1f.vorota import Refusal
from models_v2.gl3v.lgbm_nh1 import closure, design, dev, spec, steps, support
from models_v2.gl3v.lgbm_nht import guard as tguard
from models_v2.gl3v.lgbm_t19 import cut, score as t19score
from models_v2.gl3v.t3 import eng


def _gate_open(name: str, sha: str, p: dict, vorota_path, need_dev: bool) -> None:
    vorota.check_row(name, sha, Path(vorota_path or spec.VOROTA))
    have = [str(p[k]) for k in ("res_md", "res_csv", "series", "meta", "abort", "lock") if Path(p[k]).exists()]
    if have:
        raise Refusal(f"ворота уже открывались (есть {have}); повтор отказан")
    if need_dev:
        m = Path(p["mark"])
        if not m.is_file() or json.loads(m.read_text(encoding="utf-8")).get("ok") is not True:
            raise Refusal(f"нет успешной отметки --dev-equal {m}")
        if not Path(p["dev"]).is_file():
            raise Refusal(f"нет dev-ряда вида {p['dev']}")


def _lock(p: dict, sha: str):
    p["lock"].parent.mkdir(parents=True, exist_ok=True)
    try:
        f = open(p["lock"], "x", encoding="utf-8")
    except FileExistsError:
        raise Refusal("замок ворот уже существует")
    with f:
        f.write(f"ворота начаты {time.strftime('%Y-%m-%d %H:%M:%S')}; код {sha}\n")


def _guarded(p: dict, fn):
    try:
        return fn()
    except Refusal:
        raise
    except Exception as e:
        Path(p["abort"]).write_text(f"{type(e).__name__}: {e}\nзамок оставлен; ворота не открыты повторно\n", encoding="utf-8")
        raise


def full(vid: str, env, vorota_path=None, out=None, docs=None, threads: int = 3, sha: str | None = None) -> dict:
    name, sha, out, docs = spec.name(vid), sha or closure.code_sha(), Path(out or spec.OUT), Path(docs or spec.DOCS)
    p = spec.paths(vid, out, docs)
    _gate_open(name, sha, p, vorota_path, True)
    _lock(p, sha)
    return _guarded(p, lambda: _full(vid, env, p, sha, threads, time.time()))


def _full(vid: str, env, p: dict, sha: str, threads: int, t0: float) -> dict:
    inp, F = env.inputs(spec.BASE)
    base = env.base()
    try:
        score.check_base(base)
    except ValueError as e:
        Path(p["lock"]).unlink()  # число кандидата не считалось — замок снят
        raise Refusal(f"сверка базы не сошлась, кандидат не считался: {e}")
    pr = inp[0]
    al = env.support(pr)
    support.check_pit(al)
    inp_v, X = design.apply(vid, inp, pipe.matrix(spec.BASE, inp, F), al)
    mine = steps.run(inp_v, X, env.spec(), env.years, threads, True)
    saved = dev.load(p["dev"])
    dd = devcmp.diff(mine, saved, devcmp.dev_keys(pr))
    if not dd["ok"] or dd["max_dln_f"] != 0.0:
        raise RuntimeError(f"dev-часть расходится с dev-рядом вида: keys_equal={dd['keys_equal']}, bitwise={dd['bitwise']}")
    tp = pr[["date", "ticker", "tp"]]
    geo = metrics.geo(mine["ens"]).merge(tp, on=["date", "ticker"], how="left", validate="one_to_one")
    p["series"].parent.mkdir(parents=True, exist_ok=True)
    geo.to_parquet(p["series"])
    p["meta"].write_text(json.dumps({"candidate": p["series"].stem, "code_sha256": sha, "steps": mine["meta"], "dev_diff_parts": dd["parts"]}, indent=1, default=float), encoding="utf-8")
    c = spec.cand(vid, spec.GOAL_FULL, devcmp.m17_dev_of(saved["ens"]))
    res = score.evaluate(c, geo, base, score.series_sha(p["series"]), sha, time.time() - t0)
    if abs(res["m17_dev"] - c.m17_dev) > spec.TOL:
        raise RuntimeError("М17 dev ряда full не совпал с dev-рядом вида")
    p["res_csv"].parent.mkdir(parents=True, exist_ok=True)
    p["res_csv"].write_text(score.to_csv(res), encoding="utf-8")
    p["res_md"].write_text(score.to_md(res), encoding="utf-8")
    return res


def t19(vid: str, env, vorota_path=None, out=None, docs=None, threads: int = 3, sha: str | None = None) -> dict:
    name, sha, out, docs = spec.name(vid, True), sha or closure.code_sha(), Path(out or spec.OUT), Path(docs or spec.DOCS)
    p = spec.paths(vid, out, docs, True)
    _gate_open(name, sha, p, vorota_path, False)
    _lock(p, sha)
    return _guarded(p, lambda: _t19(vid, env, p, sha, threads, out))


def _t19(vid: str, env, p: dict, sha: str, threads: int, out: Path) -> dict:
    inp, X2 = env.inputs(spec.BASE)
    pr = inp[0]
    al = env.support(pr)
    support.check_pit(al)
    inp_v, X = design.apply(vid, inp, X2, al)
    sp = env.spec()
    fit = eng.make_split(pr, cut.Y_TEST, sp)[0]
    tguard.check_train(pr, fit[inp_v[4][fit]])  # ни одной обучающей пары с целью позже 31.12.2017
    mine = steps.run(inp_v, X, sp, spec.YEARS_T19, threads, False)
    tp = mine["tr_raw"][42][["date", "ticker", "tp"]].drop_duplicates(["date", "ticker"])
    ens = {s: f.drop(columns=[c for c in ("tp",) if c in f.columns]).merge(tp, on=["date", "ticker"], how="left", validate="one_to_one") for s, f in mine["ens"].items()}
    yr = lambda f: pd.to_datetime(f["date"]).dt.year  # noqa: E731
    test = [f[yr(f) == cut.Y_TEST].reset_index(drop=True) for f in ens.values()]
    val = [f[(yr(f) == 2018) & (pd.to_datetime(f["tp"]) <= tguard.VAL_LAST)].reset_index(drop=True) for f in ens.values()]
    m_test, _, n, _ = t19score.m17(t19score.loss_rows(test, "geo"))
    if n != cut.N_TEST:
        raise RuntimeError(f"строк теста {n} ≠ {cut.N_TEST}")
    m_val = t19score.m17(t19score.loss_rows(val, "geo"))[0]
    res = {"candidate": spec.name(vid, True), "m17_test": m_test, "m17_val2018": m_val, "goal": spec.GOAL_T19, "passed": "да" if m_test <= spec.GOAL_T19 else "нет", "n_test": n, "code_sha256": sha}
    p["res_csv"].parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([res]).to_csv(p["res_csv"], index=False)
    p["res_md"].write_text(f"# Тест 2019 {res['candidate']}: М17 {m_test:.6f} (цель ≤ {spec.GOAL_T19}); валидация 2018 (справка) {m_val:.6f}; строк {n}\n", encoding="utf-8")
    tguard.log_opening(out / "OPENINGS.jsonl", res["candidate"], m_test)
    return res
