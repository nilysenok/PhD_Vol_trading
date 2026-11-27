"""T1 цикл 3: проверки разработчика (ворота GATES_C3). --known (синтетика, без данных проекта), --nest (копия цикла расчёта
воспроизводит ряды цикла 2), --card (sha карточки и порядок «регистрация → расчёт»), --real (dev строго, 17 бумаг). Ничего не пишет."""
from __future__ import annotations

import hashlib
import io
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t1 import engine
from models_v2.gl3v.t1c2 import c2_feat, c2_spec
from models_v2.gl3v.t1c3 import c3_engine, c3_feat, c3_runner, c3_spec

CARD = engine.ROOT / "docs/otchety/gl3v/T1/C3/C3_CARD.md"
RUN = (c3_spec.PFX + "HARC", c3_spec.PFX + "C-HARC-sh")


def synth(n: int = 80, jump_scale: float = 0.3, seed: int = 7) -> pd.DataFrame:
    """Две бумаги: rv > 0, jump в [0, scale·rv] (J <= RV, как в панели)."""
    rng, rows = np.random.default_rng(seed), []
    for t in ("AAA", "BBB"):
        rv = np.exp(rng.normal(-8, 0.5, n))
        J = rv * jump_scale * rng.random(n) * (rng.random(n) < 0.5)
        rows.append(pd.DataFrame({"ticker": t, "date": pd.date_range("2015-01-01", periods=n, freq="B"), "rv": rv, "jump": J}))
    return pd.concat(rows, ignore_index=True)


def _eq(a: np.ndarray, b: np.ndarray) -> bool:
    return a.shape == b.shape and bool(np.array_equal(a, b))


def known() -> list:
    """Список провалов известного ответа; пусто = ok."""
    bad, cfg_h, cfg_c = [], c3_spec.HARC, c3_spec.CTRL
    p0 = synth(jump_scale=0.0)
    X, ok = c3_feat.build(p0, cfg_h)
    K6, ok6 = c2_feat.build(p0, {**c2_spec.B0, "jump": "none"})
    bad += [] if _eq(X[ok], K6[ok6]) and _eq(ok, ok6) else ["при J ≡ 0 HAR-C ≠ K6x0"]
    Xc, _ = c3_feat.build(p0, cfg_c)
    bad += [] if _eq(Xc[ok], K6[ok6]) else ["при J ≡ 0 контроль ≠ K6x0"]
    p = synth()  # известный ответ: C_d = RV − J; C_w, C_m — средние 5 и 22 строк бумаги
    X, ok = c3_feat.build(p, cfg_h)
    a = p[p["ticker"] == "AAA"].reset_index(drop=True)
    C = (a["rv"] - a["jump"]).to_numpy()
    i = 40
    want = np.log(np.array([C[i], C[i - 4:i + 1].mean(), C[i - 21:i + 1].mean()]))
    bad += [] if np.allclose(X[i], want, rtol=1e-12, atol=0) else ["ln C_d, C_w, C_m не равны ручному расчёту"]
    bad += [] if not ok[:21].any() and ok[21:80].all() else ["маска неполных окон: первые 21 строка бумаги должны быть не ok"]
    Xs, _ = c3_feat.build(p, cfg_c)
    R = c3_feat.rv_cols(p)
    Dh, Ds = (X - R)[:80], (Xs - R)[:80]  # бумага AAA: строки 0..79
    close = lambda a, b: a.shape == b.shape and bool(np.allclose(a, b, rtol=0, atol=1e-12))  # (R + D) − R ≠ D побитно: ошибка округления ≤ 1e-15
    bad += [] if close(np.sort(Dh, axis=0), np.sort(Ds, axis=0)) else ["контроль не сохраняет множество значений поправки D"]
    bad += [] if close(Ds, np.roll(Dh, 22, axis=0)) else ["контроль не равен D, сдвинутой на 22 строки внутри бумаги"]
    bad += [] if np.abs(Dh).max() > 1e-3 else ["поправка D на синтетике нулевая: проверка контроля слепа"]
    bad += [] if not _eq(Xs, X) else ["контроль совпал с HAR-C при D ≠ 0"]
    old = c2_feat.SHIFT
    try:
        c2_feat.SHIFT = 0  # мутант «сдвиг 0»: контроль обязан совпасть с HAR-C, чтобы ловиться
        bad += [] if close(c3_feat.build(p, cfg_c)[0], X) else ["мутант «сдвиг 0» не даёт HAR-C (проверка слепа)"]
    finally:
        c2_feat.SHIFT = old
    bad += [] if c3_spec.SHIFT == c2_feat.SHIFT else ["SHIFT цикла 3 ≠ цикла 2"]
    q = p.copy()  # PIT: подмена панели после даты t не меняет признаки до t
    t = q["date"].sort_values().iloc[60]
    late = q["date"] > t
    q.loc[late, ["rv", "jump"]] = q.loc[late, ["rv", "jump"]].to_numpy() * 7.0
    Xq, _ = c3_feat.build(q, cfg_h)
    bad += [] if _eq(Xq[~late.to_numpy()], X[~late.to_numpy()]) else ["PIT: признаки зависят от строк после даты t"]
    bad += _refusal()
    return bad


def _refusal() -> list:
    """Незарегистрированная пара: расчёт отказан до начала (подмена движка не вызывается, файла нет)."""
    calls, orig = [], c3_engine.forecast
    path = engine.OUT / "T1-C3-NOT-REGISTERED_h5.parquet"
    c3_engine.forecast = lambda *a, **k: calls.append(1)
    try:
        c3_runner.run("T1-C3-NOT-REGISTERED", c3_spec.HARC, 5)
        return ["незарегистрированная пара не отказана"]
    except RuntimeError:
        return ["расчёт начат до отказа"] if calls or path.exists() else []
    finally:
        c3_engine.forecast = orig


def nest() -> list:
    """Копия цикла расчёта воспроизводит B0 и K6x0 цикла 2 побитно (h = 5, 22)."""
    bad = []
    for sfx, cfg in (("B0", c2_spec.B0), ("K6x0", {**c2_spec.B0, "jump": "none"})):
        for h in c3_spec.H2:
            buf = io.BytesIO()
            c3_engine.forecast(cfg, h).to_parquet(buf)
            old = pd.read_parquet(engine.OUT / f"T1-C2-{sfx}_h{h}.parquet")
            bad += [] if pd.read_parquet(buf).equals(old) else [f"{sfx} h={h}: не побитно"]
    return bad


def card() -> list:
    bad = []
    sha = hashlib.sha256(CARD.read_bytes()).hexdigest()
    bad += [] if sha == c3_runner.CARD_SHA else [f"sha карточки {sha[:8]} ≠ c3_runner {c3_runner.CARD_SHA[:8]}"]
    rows = [r for r in reestr.read() if r["team"] == "T1" and r["cycle"] == c3_runner.CYCLE and r["kind"] == "reg"]
    for r in rows:
        bad += [] if f"card={sha[:8]}" in r["note"] else [f"{r['id']} h={r['h']}: нет card=sha в note"]
        f = Path(engine.OUT / f"{r['id']}_h{r['h']}.parquet")
        if f.exists() and datetime.fromtimestamp(f.stat().st_mtime) < datetime.fromisoformat(r["time"]):
            bad.append(f"{r['id']} h={r['h']}: ряд записан раньше регистрации")
    return bad


def real() -> list:
    """Четыре ряда dev: t_plus ≤ 31.12.2021, шаги 2016–2021, 17 бумаг, нет ряда без регистрации."""
    bad = []
    for i in RUN:
        for h in c3_spec.H2:
            f = engine.OUT / f"{i}_h{h}.parquet"
            if not f.exists():
                bad.append(f"{f.name}: нет файла")
                continue
            d = pd.read_parquet(f)
            ok = d["t_plus"].max() <= pd.Timestamp(2021, 12, 31) and set(d["step"]) <= set(range(2016, 2022)) and d["ticker"].nunique() == 17
            bad += [] if ok and c3_runner.is_registered(i, h) else [f"{f.name}: dev не строго, не 17 бумаг или нет регистрации"]
    return bad


def main(argv: list) -> int:
    fns = {"--known": known, "--nest": nest, "--card": card, "--real": real}
    if not argv or any(a not in fns for a in argv):
        print("флаги:", *fns)
        return 2
    rc = 0
    for a in argv:
        bad = fns[a]()
        print(a, "ok" if not bad else "ПРОВАЛ: " + "; ".join(bad))
        rc |= bool(bad)
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
