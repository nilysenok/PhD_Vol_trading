"""T3, цикл 7 (Р4-T23S): LightGBM h22. Ступени MON (монотонность по уровню RV), WD (веса по возрасту), LV (num_leaves 46), S10 (10 зёрен).
Карточка `docs/otchety/gl3v/T3/C7/C7_CARD.md`. Основа — `T3c3.NOES` (gbdt, 234 признака, n = n_json, без остановки, очистка по t⁺; блок Y−1 не участвует).
Закрытые `t3/*`, `t3c3/*`, `t3c6/*` только импортируются. Расчёт дольше минуты — через `common.zapusk`. После регистрации этот файл не правится."""
from __future__ import annotations
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import hashlib
import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from models_v2.gl3v.common import reestr, wf
from models_v2.gl3v.t3 import c2core, c2final, core, eng, keys, post
from models_v2.gl3v.t3c3 import fit as f3

H, EPS = 22, core.EPS
OUT, DOC = core.OUT, core.ROOT / "docs/otchety/gl3v/T3/C7"
CARD = DOC / "C7_CARD.md"
S3, S10 = (42, 43, 44), tuple(range(45, 52))
MONO = ("rv", "rv_d", "rv_w", "rv_2w", "rv_m", "rv_q", "rv_annualized")  # +1: выше прошлая RV → выше прогноз
HALF_DAYS, LEAVES = 730, 46  # объявлены в карточке, не подбираются
CODE = eng.code_sha(__file__, f3.__file__, c2core.__file__, eng.__file__, core.__file__, post.__file__, c2final.__file__)
# ступень: (id рядов, id среднего, зёрна, области)
STEP = {"MON": ("T3c7.MON", "T3c7.MONav", S3, ("dev", "full")), "WD": ("T3c7.WD", "T3c7.WDav", S3, ("dev", "full")),
        "LV": ("T3c7.LV", "T3c7.LVav", S3, ("dev", "full")), "S10": ("T3c7.S10", "T3c7.S10av", S10, ("dev", "full"))}


def spec_of(step: str) -> dict:
    s = f3.noes_spec()
    return {**s, "hp": {**s["hp"], "num_leaves": LEAVES}} if step == "LV" else s


def key_of(step: str, scope: str) -> str:
    extra = {"MON": {"mono": list(MONO)}, "WD": {"half_days": HALF_DAYS}, "LV": {"leaves": LEAVES}, "S10": {"seeds": list(S10)}}[step]
    return eng.spec_sha({**spec_of(step), "_c7": step, "_scope": scope, **extra}, H, STEP[step][2])


def ids(scope: str) -> list:
    sfx = ".full" if scope == "full" else ""
    return [(i + sfx, st) for st, (a, b, _, sc) in STEP.items() if scope in sc for i in (a, b)]


def sha_file(p) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _check_steps(scope: str, steps: tuple) -> None:
    """Отказ до любой записи: неизвестная ступень; для full — ступень, не принятая на dev."""
    bad = [s for s in steps if s not in STEP]
    if bad:
        raise SystemExit(f"неизвестные ступени {bad}; допустимы {list(STEP)} — ничего не записано")
    if scope != "full":
        return
    from models_v2.gl3v.t3c7 import report
    try:
        acc = report.accepted()
    except Exception as e:
        raise SystemExit(f"full: принятые на dev ступени не определены ({type(e).__name__}) — ничего не записано")
    no = [s for s in steps if not acc.get(s)]
    if no:
        raise SystemExit(f"full: ступени {no} не приняты на dev — ничего не записано")


def register(scope: str, steps: tuple, path=reestr.REESTR) -> None:
    """Регистрация до расчёта (повтор — не ошибка); для full — только принятые."""
    _check_steps(scope, steps)
    have = {(r["id"], r["h"]) for r in reestr.read(path) if r["kind"] == "reg"}
    todo = [("T3c7.CARD", sha_file(CARD), "карточка цикла 7 (LightGBM h22); не конфигурация")] if scope == "dev" else []
    todo += [(i, key_of(st, scope) + ("av" if i.replace(".full", "").endswith("av") else ""), f"{st} {scope}") for i, st in ids(scope) if st in steps]
    for i, key, note in todo:
        if (i, str(H)) not in have:
            reestr.register(i, "T3", "7", scope if i != "T3c7.CARD" else "dev", CODE, key, note, path, h=H)


def registered(cfg: str, key: str, path=reestr.REESTR) -> None:
    r = [x for x in reestr.read(path) if x["kind"] == "reg" and x["id"] == cfg and x["h"] == str(H)]
    if not r or r[0]["params_sha"] != key or r[0]["code_sha"] != CODE:
        raise SystemExit(f"{cfg}: не зарегистрирован, ключ или код не совпал — расчёт не начат")


def mono_vector(cols) -> list:
    """Ограничения LightGBM по столбцам: +1 у уровней RV собственной бумаги (`MONO`), иначе 0."""
    return [1 if c in MONO else 0 for c in cols]


def age_weights(d: pd.Series) -> np.ndarray:
    """Вес = 0,5^(возраст / HALF_DAYS), возраст — календарные дни от последней даты fit-части (не от будущего): новее строка — вес больше."""
    return 0.5 ** ((d.max() - d).dt.days.to_numpy(float) / HALF_DAYS)


def fit_noes(pr, X, y, Y, spec, seed, cols, step: str) -> dict:
    """Одна модель на шаг без ранней остановки (как `t3c3.fit.fit_noes`), плюс ограничение монотонности (MON) или веса по возрасту (WD)."""
    fit, es, test, _ = eng.make_split(pr, Y, spec)
    (n,) = spec["ntrees"]
    p, w = eng._params(spec, H, seed, Y, n), None
    if step == "MON":
        p["monotone_constraints"] = mono_vector(cols)
    if step == "WD":
        w = age_weights(pr.loc[fit, "date"])
    m = lgb.LGBMRegressor(**p).fit(X[fit], y[fit], sample_weight=w)
    assert 1 <= m.booster_.num_trees() <= n, "число деревьев вне [1, n_json]"
    te = pr.loc[test, ["date", "ticker"]].assign(rv=pr.loc[test, "y"].to_numpy(), f=eng._pred(m, X, test))
    return {"test": te, "meta": {"year": Y, "n_fit": len(fit), "n_test": len(test), "n_trees": int(m.booster_.num_trees()), "n_max": int(n),
                                 "max_tp_fit": str(pr.loc[fit, "tp"].max().date()), "max_date_fit": str(pr.loc[fit, "date"].max().date())}}


def forecast(step: str, seed: int, scope: str, years=None):
    spec = spec_of(step)
    pr, X, y, off, valid, cols = c2core.matrix2(H, spec["feat"], "ln", scope)
    years = years or [Y for Y in wf.STEPS[scope] if Y <= 2025]
    parts = [fit_noes(pr, X, y, Y, spec, seed, cols, step) for Y in years]
    return pd.concat([q["test"] for q in parts], ignore_index=True), [q["meta"] for q in parts], len(cols)


def run_series(step: str, seed: int, scope: str) -> None:
    cfg = STEP[step][0] + (".full" if scope == "full" else "")
    pq, js = OUT / f"{cfg}.h{H}.s{seed}.parquet", OUT / f"{cfg}.h{H}.s{seed}.json"
    if seed not in STEP[step][2]:
        raise SystemExit(f"зерно {seed} не объявлено для {step}")
    keys.refuse_overwrite(pq, js)
    registered(cfg, key_of(step, scope))
    fc, steps, nf = forecast(step, seed, scope)
    assert np.isfinite(fc["f"]).all() and (fc["f"] > 0).all()
    meta = {"cfg": cfg, "h": H, "seed": seed, "step": step, "spec": spec_of(step), "scope": scope, "lightgbm": lgb.__version__, "n_features": nf,
            "code_sha": CODE, "data_sha": keys.data_sha(), "steps": steps}
    fc.to_parquet(pq)
    js.write_text(json.dumps(meta, indent=1, ensure_ascii=False, default=float))


def geo_avg(step: str, scope: str) -> None:
    """Геометрическое среднее зёрен ступени (S10: 3 зерна NOES + 7 новых — 10 зёрен)."""
    a, b, seeds, _ = STEP[step]
    sfx = ".full" if scope == "full" else ""
    registered(b + sfx, key_of(step, scope) + "av")
    p = OUT / f"{b + sfx}.h{H}.s0.parquet"
    keys.refuse_overwrite(p)
    fr = [pd.read_parquet(OUT / f"{a + sfx}.h{H}.s{s}.parquet") for s in seeds]
    if step == "S10":
        fr = [pd.read_parquet(OUT / f"T3c3.NOES{sfx}.h{H}.s{s}.parquet") for s in S3] + fr
        assert len(fr) == 10
    c2final.geo(fr).to_parquet(p)
    assert np.isfinite(pd.read_parquet(p)["f"]).all()
