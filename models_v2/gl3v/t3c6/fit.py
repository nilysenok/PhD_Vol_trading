"""T3, цикл 6 (Р4-T3C6): спецификации, ключи, регистрация и расчёт рядов. Карточка `docs/otchety/gl3v/T3/C6/C6_CARD.md`.

G22: NOES + gamma-цель (лог-связь); A22: NOES на 23 собственных признаках; T22: NOES, цель — ln среднего RV [t+1, t+22];
H1a/H1b: RG4 (K1p) на 23 признаках (H1b — не более 8 листьев); U5s (h5): U5 с вдвое меньшим числом листьев.
Закрытые `t3/*`, `t3c3/*`, `t3c5/*` только импортируются. Расчёт дольше минуты — через `common.zapusk`. После регистрации этот файл не правится.
"""
from __future__ import annotations
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import hashlib
import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from models_v2.gl3v.common import data, reestr, wf
from models_v2.gl3v.t3 import c2core, c2final, core, eng, fstage, keys, post, s4
from models_v2.gl3v.t3c3 import fit as f3
from models_v2.gl3v.t3c5 import fit as f5

SEEDS, EPS = (42, 43, 44), core.EPS
OUT, DOC = core.OUT, core.ROOT / "docs/otchety/gl3v/T3/C6"
CARD, CH1 = DOC / "C6_CARD.md", core.ROOT / "docs/otchety/gl3v/T3/C2/chain_h1.json"
CODE = eng.code_sha(__file__, f3.__file__, f5.__file__, c2core.__file__, eng.__file__, core.__file__, post.__file__, s4.__file__, fstage.__file__, c2final.__file__)
# ступень: (серии по зёрнам, среднее, h, области, база по зёрнам (dev), база-среднее (dev))
STEP = {"G22": ("T3c6.G22", "T3c6.G22av", 22, ("dev", "full")), "A22": ("T3c6.A22", "T3c6.A22av", 22, ("dev", "full")),
        "T22": ("T3c6.T22", "T3c6.T22av", 22, ("dev", "full")), "H1a": ("T3c6.H1a", "T3c6.H1aav", 1, ("dev", "full")),
        "H1b": ("T3c6.H1b", "T3c6.H1bav", 1, ("dev", "full")), "U5s": ("T3c6.U5s", None, 5, ("dev", "full"))}
CAND = ("U5s",)  # кандидат без вердикта: full считается безусловно


def _leaves(spec: dict, h: int, fn) -> dict:
    spec = json.loads(json.dumps(spec))
    base = int(core.load_params(h)["num_leaves"])
    for k, e in spec["hp_by_year"].items():
        e["num_leaves"] = int(fn(int(e.get("num_leaves", base))))
    return spec


def spec_of(step: str, scope: str) -> dict:
    if step in ("G22", "A22", "T22"):
        return f3.noes_spec()
    if step == "U5s":
        return _leaves(f5.spec_of("U5", scope), 5, lambda n: max(4, round(n / 2)))
    s = f5.hp_ext(json.loads(CH1.read_text())["spec"]) if scope == "full" else json.loads(CH1.read_text())["spec"]
    return _leaves(s, 1, lambda n: min(n, 8)) if step == "H1b" else s


def own_idx(cols: list) -> list:
    want = (set(data.OWN_FEATURES) - {"rv"}) | ({"rv_pit"} if "rv_pit" in cols else {"rv"})
    idx = [i for i, c in enumerate(cols) if c in want]
    assert len(idx) == 23 == len(want), f"собственных признаков {len(idx)}, ожидалось 23"
    return idx


def key_of(step: str, scope: str) -> str:
    return eng.spec_sha({**spec_of(step, scope), "_c6": step, "_scope": scope}, STEP[step][2], SEEDS)


def ids(scope: str) -> list:
    sfx = ".full" if scope == "full" else ""
    out = []
    for st, (a, b, h, sc) in STEP.items():
        if scope in sc:
            out += [(a + sfx, st, h)] + ([(b + sfx, st, h)] if b else [])
    return out


def sha_file(p) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _check_steps(scope: str, steps: tuple) -> None:
    """Отказ до любой записи: неизвестная ступень; для full — ступень (не кандидат), не принятая на dev."""
    bad = [s for s in steps if s not in STEP]
    if bad:
        raise SystemExit(f"неизвестные ступени {bad}; допустимы {list(STEP)} — ничего не записано")
    if scope != "full":
        return
    from models_v2.gl3v.t3c6 import report  # отложенный импорт: report импортирует fit
    try:
        acc = report.accepted()
    except Exception as e:
        raise SystemExit(f"full: принятые на dev ступени не определены ({type(e).__name__}) — ничего не записано")
    no = [s for s in steps if s not in CAND and not acc.get(s)]
    if no:
        raise SystemExit(f"full: ступени {no} не приняты на dev — ничего не записано")


def register(scope: str, steps: tuple) -> None:
    """Регистрация до расчёта (повтор — не ошибка); для full — только перечисленные (принятые или кандидат)."""
    _check_steps(scope, steps)
    have = {(r["id"], r["h"]) for r in reestr.read() if r["kind"] == "reg"}
    todo = [("T3c6.CARD", sha_file(CARD), "карточка цикла 6 (LightGBM); не конфигурация", 22)] if scope == "dev" else []
    todo += [(i, key_of(st, scope) + ("av" if i.replace(".full", "").endswith("av") else ""), f"{st} {scope}", h) for i, st, h in ids(scope) if st in steps]
    for i, key, note, h in todo:
        if (i, str(h)) not in have:
            reestr.register(i, "T3", "6", scope if i != "T3c6.CARD" else "dev", CODE, key, note, h=h)


def registered(cfg: str, h: int, key: str) -> None:
    r = [x for x in reestr.read() if x["kind"] == "reg" and x["id"] == cfg and x["h"] == str(h)]
    if not r or r[0]["params_sha"] != key or r[0]["code_sha"] != CODE:
        raise SystemExit(f"{cfg}: не зарегистрирован, ключ или код не совпал — расчёт не начат")


def fit_noes(pr, X, ytr, Y, spec, seed, h=22, gamma=False) -> dict:
    """Одна модель на шаг без ранней остановки (как `t3c3.fit.fit_noes`); gamma — объектив с лог-связью, прогноз exp(raw)."""
    fit, es, test, _ = eng.make_split(pr, Y, spec)
    (n,) = spec["ntrees"]
    p = eng._params(spec, h, seed, Y, n)
    if gamma:
        p["objective"] = "gamma"
    m = lgb.LGBMRegressor(**p).fit(X[fit], ytr[fit])
    assert 1 <= m.booster_.num_trees() <= n, "число деревьев вне [1, n_json]"
    f = np.clip(np.exp(m.predict(X[test], raw_score=True)), EPS, None)
    te = pr.loc[test, ["date", "ticker"]].assign(rv=pr.loc[test, "y"].to_numpy(), f=f)
    return {"test": te, "meta": {"year": Y, "n_fit": len(fit), "n_test": len(test), "n_trees": int(m.booster_.num_trees()), "n_max": int(n),
                                 "max_tp_fit": str(pr.loc[fit, "tp"].max().date())}}


def forecast(step: str, seed: int, scope: str, years=None):
    """(прогноз, метаданные шагов, число признаков). years — только для проверки на малом (по умолчанию все шаги scope)."""
    spec, h = spec_of(step, scope), STEP[step][2]
    years = years or wf.STEPS[scope]
    cat = lambda parts: pd.concat([q["test"] for q in parts], ignore_index=True)  # noqa: E731
    if step == "U5s":
        pr, X, y, cols = eng.matrix(5, spec["feat"], scope)
        idx = own_idx(cols)
        parts = [eng.fit_one(pr, X[:, idx], y, Y, spec, 5, seed) for Y in years]
        return cat(parts), [q["meta"] for q in parts], len(idx)
    pr, X, y, off, valid, cols = c2core.matrix2(h, spec["feat"], "ln", scope)
    if step in ("H1a", "H1b"):
        idx = own_idx(cols)
        parts = [c2core.fit_one(pr, X[:, idx], y, off, valid, Y, spec, 1, seed) for Y in years]
        fc = post.apply_k("K1p", cat(parts), pd.concat([q["es"] for q in parts], ignore_index=True))
        return fc, [q["meta"] for q in parts], len(idx)
    idx = own_idx(cols) if step == "A22" else list(range(X.shape[1]))
    if step == "T22":
        ytr = np.log(pr["yc22"].to_numpy(float) + EPS)  # метка — среднее RV [t+1, t+22], заканчивается в t⁺: очистка по t⁺ та же
        assert np.isfinite(ytr).all()
    elif step == "G22":
        ytr = np.maximum(pr["y"].to_numpy(float), EPS)
    else:
        ytr = y
    parts = [fit_noes(pr, X[:, idx], ytr, Y, spec, seed, 22, gamma=step == "G22") for Y in years]
    return cat(parts), [q["meta"] for q in parts], len(idx)


def run_series(step: str, seed: int, scope: str) -> None:
    cfg, h = STEP[step][0] + (".full" if scope == "full" else ""), STEP[step][2]
    pq, js = OUT / f"{cfg}.h{h}.s{seed}.parquet", OUT / f"{cfg}.h{h}.s{seed}.json"
    keys.refuse_overwrite(pq, js)
    registered(cfg, h, key_of(step, scope))
    fc, steps, nf = forecast(step, seed, scope)
    assert np.isfinite(fc["f"]).all() and (fc["f"] > 0).all()
    meta = {"cfg": cfg, "h": h, "seed": seed, "step": step, "spec": spec_of(step, scope), "scope": scope, "lightgbm": lgb.__version__, "n_features": nf,
            "code_sha": CODE, "data_sha": keys.data_sha(), "steps": steps}
    fc.to_parquet(pq)
    js.write_text(json.dumps(meta, indent=1, ensure_ascii=False, default=float))


def geo_avg(step: str, scope: str) -> None:
    a, b, h, _ = STEP[step]
    sfx = ".full" if scope == "full" else ""
    registered(b + sfx, h, key_of(step, scope) + "av")
    p = OUT / f"{b + sfx}.h{h}.s0.parquet"
    keys.refuse_overwrite(p)
    c2final.geo([pd.read_parquet(OUT / f"{a + sfx}.h{h}.s{s}.parquet") for s in SEEDS]).to_parquet(p)
    assert np.isfinite(pd.read_parquet(p)["f"]).all()
