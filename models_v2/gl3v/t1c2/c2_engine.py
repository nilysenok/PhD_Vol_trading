"""T1 цикл 2: скользящий контроль на dev (шаги 2016 прогрев, 2017–2021, режим diss, частота Y). Повторяет цикл engine цикла 1
с тремя отличиями: признаки t1c2.c2_feat, оценка по QLIKE (est='qlike'), контроль F=const по пулу 2016 (k3='c2016').
t1.engine не правится (используются cfg_full-подобные помощники, split-правила окна и apply_k3 цикла 1)."""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data, wf
from models_v2.gl3v.t1 import engine, fit
from models_v2.gl3v.t1c2 import c2_bns, c2_feat, c2_fit

OUT = engine.OUT
DEF2 = {**engine.DEF, "minp": False, "est": "ols", "shift_blk": False, "stale": False}
_BASE: dict = {}
_SHARE: dict = {}


def cfg_full(cfg: dict) -> dict:
    out = {**DEF2, **cfg}
    return {k: out[k] for k in sorted(out)}


PKGS = ("models_v2.gl3v.t1", "models_v2.gl3v.t1c2")


def _pkg_dirs() -> dict:
    return {PKGS[0]: Path(engine.__file__).parent, PKGS[1]: Path(__file__).parent}


def _imports(path: Path) -> set:
    """(пакет, модуль) из пакетов t1 и t1c2, которые импортирует файл (`from пакет import модуль`, `import пакет.модуль`)."""
    out = set()
    for n in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(n, ast.ImportFrom) and n.module in PKGS:
            out.update((n.module, a.name) for a in n.names)
        elif isinstance(n, ast.Import):
            out.update(tuple(a.name.rsplit(".", 1)) for a in n.names if a.name.rsplit(".", 1)[0] in PKGS)
    return out


def closure() -> list:
    """Модули t1 и t1c2, достижимые импортами от c2_engine: расчёт ряда. Отчёты, проверки, запуск, runner и цикл — не расчёт (Н4-3)."""
    dirs, seen, todo = _pkg_dirs(), set(), [(PKGS[1], "c2_engine")]
    while todo:
        pkg, mod = todo.pop()
        f = dirs[pkg] / f"{mod}.py"
        if (pkg, mod) in seen or not f.exists():
            continue
        seen.add((pkg, mod))
        todo.extend(_imports(f))
    return sorted(seen)


def code_sha() -> str:
    """Хэш расчётного кода цикла 2: замыкание импортов c2_engine внутри пакетов t1 и t1c2 (имя модуля + байты)."""
    h, dirs = hashlib.sha256(), _pkg_dirs()
    for pkg, mod in closure():
        h.update(f"{pkg}.{mod}".encode() + (dirs[pkg] / f"{mod}.py").read_bytes())
    return h.hexdigest()


def params_sha(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg_full(cfg), sort_keys=True, default=str).encode()).hexdigest()


def data_sha() -> str:
    """Входы: как цикл 1 + M10-бары (размер и mtime файлов; Д5: хэш содержимого — в ключе кэша цикла 1 тоже не используется)."""
    parts = [engine.data_sha()]
    for p in sorted(c2_bns.BARS.glob("*.parquet")):
        if p.stem in data.TICKERS:
            parts.append(f"{p.name}:{p.stat().st_size}:{int(p.stat().st_mtime)}")
    return hashlib.sha256("|".join(parts).encode()).hexdigest()


def shares(scope: str = "dev") -> np.ndarray:
    if scope not in _SHARE:
        _SHARE[scope] = c2_bns.share_for_panel(engine.panel(scope))
    return _SHARE[scope]


def base_forecast(cfg: dict, h: int, scope: str = "dev") -> pd.DataFrame:
    """Прогнозы ln ŷ всех шагов, включая прогрев 2016. Столбцы: date, ticker, step, tp, y, lnf, n_train."""
    cfg = cfg_full(cfg)
    key = (json.dumps({k: v for k, v in cfg.items() if k != "k3"}, default=str), h, scope)
    if key in _BASE:
        return _BASE[key]
    assert scope in ("dev", "full") and cfg["rule"] == "diss" and cfg["freq"] == "Y"  # full — упрощение (U), толкование (15)
    p = engine.panel(scope)
    X, ok = c2_feat.build(p, cfg, shares(scope) if cfg["jump"] == "k6c" else None)
    pr = data.pairs(p, h)
    tk = p["ticker"].to_numpy()
    rows = []
    for y in [2016] + list(wf.STEPS[scope]):
        st = wf.split(pr, y, 0, cfg["rule"], cfg["freq"], None if cfg["stale"] else cfg["window"], 0)
        if not len(st.test):
            continue
        tr, t_end = engine._train_idx(cfg, st, pr, None, y)
        tr = tr[ok[tr]]
        if cfg["stale"] and len(tr) < 1000:
            continue  # устаревшее окно ещё не покрыто данными: шаг контроля пропущен (как цикл 1)
        yt = np.log(pr.loc[tr, "y"].to_numpy() + 1e-10)
        w = None
        if cfg["hl"]:
            w = 2.0 ** (-((t_end - pr.loc[tr, "date"]).dt.days.to_numpy() / 365.25) / cfg["hl"])
        if cfg["est"] == "qlike":
            assert w is None and cfg["het"] == "fe", "QLIKE-оценка определена для К5a без весов"
            mod = c2_fit.fit_qlike(X[tr], yt, tk[tr])
        elif cfg["het"] == "fe" and w is not None:  # исправление: t1.fit.fit('fe') игнорирует веса (первый расчёт EW над К5a был без весов)
            mod = c2_fit.fit_fe_weighted(X[tr], yt, tk[tr], w)
        else:
            mod = fit.fit(X[tr], yt, tk[tr], cfg["het"], w)
        te = st.test
        assert ok[te].all(), "в тесте есть строки с неполными окнами"
        rows.append(pd.DataFrame({"date": pr.loc[te, "date"].to_numpy(), "ticker": tk[te], "step": y,
                                  "tp": pr.loc[te, "tp"].to_numpy(), "y": pr.loc[te, "y"].to_numpy(),
                                  "lnf": fit.predict(mod, X[te], tk[te]), "n_train": len(tr)}))
    out = pd.concat(rows, ignore_index=True)
    _BASE[key] = out
    return out


def f_const_2016(fr: pd.DataFrame) -> float:
    """F = exp(s²/2): s² (ddof=1) остатков ln RV − ln ŷ прогнозов шага 2016 с t⁺ <= 31.12.2016 (PIT-константа контроля)."""
    pool = (fr["date"].dt.year == 2016) & (fr["tp"] <= pd.Timestamp(2016, 12, 31))
    e = np.log(fr.loc[pool, "y"].to_numpy() + 1e-10) - fr.loc[pool, "lnf"].to_numpy()
    return float(np.exp(0.5 * np.var(e, ddof=1)))


def apply_k3(fr: pd.DataFrame, var) -> pd.DataFrame:
    if var != "c2016":
        return engine.apply_k3(fr, var)
    fr = fr.copy()
    F = np.where(fr["date"].dt.year >= 2017, f_const_2016(fr), 1.0)
    fr["F"], fr["s2"], fr["n_pool"] = F, 0.0, 0
    fr["f"] = np.clip(np.exp(fr["lnf"].to_numpy()) * F, 1e-10, None)
    return fr


def forecast(cfg: dict, h: int, scope: str = "dev") -> pd.DataFrame:
    cfg = cfg_full(cfg)
    return apply_k3(base_forecast(cfg, h, scope), cfg["k3"]).rename(columns={"tp": "t_plus"})
