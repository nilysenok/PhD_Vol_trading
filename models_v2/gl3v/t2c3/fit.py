"""T2, цикл 3, h = 1: ряд ансамбля зёрен F = exp(среднее ln F зёрен). Обучения нет: читаются готовые ряды итога T2.

Карточка `docs/otchety/gl3v/T2/C3/C3_CARD.md`. Закрытые `t2/*` не меняются (читаются `store`, `rule`). Регистрация — до расчёта;
готовый ряд не перезаписывается; full — только если ступень принята на dev (`decide.accepted`).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq, reestr
from models_v2.gl3v.t2 import store
from models_v2.gl3v.t2.spec import SEEDS

H = 1
OUT = store.OUT
DOC = reestr.ROOT / "docs/otchety/gl3v/T2/C3"
CARD = DOC / "C3_CARD.md"
BASE = {"dev": "T2-X2a", "full": "T2-FULL"}
ENS = {"dev": "T2-C3-ENS", "full": "T2-C3-ENS.full"}
YEARS = {"dev": tuple(range(2017, 2022)), "full": tuple(range(2017, 2026))}
CLOSED = sorted(Path(store.__file__).parent.glob("*.py"))  # закрытый пакет t2/*
JENSEN_TOL = 1e-12


def _sha(*parts) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(Path(p).read_bytes() if isinstance(p, Path) else str(p).encode())
    return h.hexdigest()


CODE = _sha(Path(__file__), Path(store.__file__))


def closed_sha() -> dict:
    return {p.name: _sha(p) for p in CLOSED}


def inputs_sha(scope: str) -> dict:
    return {str(s): _sha(store.path(BASE[scope], H, s)) for s in SEEDS}


def key_of(scope: str) -> str:
    spec = {"agg": "exp(mean ln F), float64", "base": BASE[scope], "h": H, "seeds": list(SEEDS), "scope": scope, "trees": "min по зёрнам"}
    return hashlib.sha256(json.dumps({"spec": spec, "inputs": inputs_sha(scope)}, sort_keys=True).encode()).hexdigest()


def seed_frames(scope: str) -> dict:
    """Ряды зёрен итога T2 (date, ticker, rv, f, step, trees); dev — только даты ≤ 2021."""
    fr = {s: store.load(BASE[scope], H, s) for s in SEEDS}
    if scope == "dev" and any(d["date"].dt.year.max() > 2021 for d in fr.values()):
        raise SystemExit("в dev-ряде есть даты ≥ 2022")
    return fr


def geo(fr: dict) -> pd.DataFrame:
    """exp(среднее ln F зёрен) по строкам; ключи и цель обязаны совпасть; формат T2 (date, ticker, step, y, F, trees, seed)."""
    ds = [d.sort_values(["date", "ticker"]).reset_index(drop=True) for d in fr.values()]
    a = ds[0]
    for d in ds[1:]:
        if not (a[["date", "ticker", "step"]].equals(d[["date", "ticker", "step"]]) and np.array_equal(a["rv"].to_numpy(), d["rv"].to_numpy())):
            raise SystemExit("ключи или цель зёрен не совпали")
    lf = np.mean([np.log(d["f"].to_numpy(dtype="float64")) for d in ds], axis=0)
    assert np.isfinite(lf).all(), "ln F не конечен"
    return pd.DataFrame({"date": a["date"], "ticker": a["ticker"], "step": a["step"], "y": a["rv"], "F": np.exp(lf),
                         "trees": np.min([d["trees"].to_numpy() for d in ds], axis=0), "seed": 0})


def _gate(scope: str) -> None:
    if scope == "full":
        from models_v2.gl3v.t2c3 import decide
        if not decide.accepted():
            raise SystemExit("full не считается: ступень не принята на dev")


def _reg_rows(i: str) -> list:
    return [r for r in reestr.read() if r["kind"] == "reg" and r["id"] == i and r["h"] == str(H)]


def register(scope: str) -> None:
    """Регистрация до расчёта: dev — карточка и ряд; full — ряд (после accept на dev). Повтор — без дублей."""
    _gate(scope)
    todo = [(ENS[scope], key_of(scope), f"ансамбль зёрен {BASE[scope]}: геометрическое среднее 3 зёрен, {scope}")]
    if scope == "dev":
        todo.insert(0, ("T2-C3-CARD", _sha(CARD), "карточка цикла 3 T2 h = 1; не конфигурация (+1 к N)"))
    for i, key, note in todo:
        if not _reg_rows(i):
            reestr.register(i, "T2", "3", scope, CODE, key, note, h=H)


def compute(scope: str) -> None:
    _gate(scope)
    pq = store.path(ENS[scope], H, 0)
    if pq.exists():
        raise FileExistsError(f"ряд уже записан, перезапись отказана: {pq.name}")
    reg = _reg_rows(ENS[scope])
    if not reg or reg[0]["params_sha"] != key_of(scope) or reg[0]["code_sha"] != CODE:
        raise SystemExit(f"{ENS[scope]}: не зарегистрирован или ключ/код не совпал — расчёт не начат")
    fr = seed_frames(scope)
    df = geo(fr)
    L = evalq.align({**{f"s{s}": d for s, d in fr.items()}, "ens": df.rename(columns={"y": "rv", "F": "f"})})
    gain = L[[f"s{s}" for s in SEEDS]].mean(axis=1) - L["ens"]
    if float(gain.min()) < -JENSEN_TOL:
        raise SystemExit(f"нарушено неравенство Йенсена: min {gain.min():.3e}")
    df.to_parquet(pq)
    meta = {"id": ENS[scope], "h": H, "scope": scope, "base": BASE[scope], "seeds": list(SEEDS), "code_sha": CODE, "key": key_of(scope),
            "inputs_sha": inputs_sha(scope), "closed_sha": closed_sha(), "n_rows": len(df), "jensen_min_row_gain": float(gain.min())}
    store.meta_path(ENS[scope], H).write_text(json.dumps(meta, indent=1, sort_keys=True))


def finish(scope: str) -> None:
    """Результат в реестр: D1 ряда ансамбля (dev 2017–2021, full 2017–2025); один раз."""
    if any(r["kind"] == "res" and r["id"] == ENS[scope] and r["h"] == str(H) for r in reestr.read()):
        return
    e = store.load(ENS[scope], H, 0)
    reestr.record(ENS[scope], float(evalq.d1(evalq.align({"x": e}), ["x"], years=YEARS[scope])["x"]), h=H)
