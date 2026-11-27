"""Спецификация M7-R: константы, пути, sha для реестра (см. M7_CARD.md разд. 2–3 и ↺ 26.11 22:3x)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data/regen/gl3v/M7"
CARD = ROOT / "docs/otchety/gl3v/M7/M7_CARD.md"
BARS = ROOT / "data/iss_check/bars_10m_full"
MODELS = ("GJR", "LSTM", "GRU")
HORIZONS = (1, 5, 22)
EPOCHS = 50          # ↺ 26.11: как 04_train_neural.py (карточка: было 100)
PATIENCE = 10
SEEDS = (42, 43, 44)
SEQ = 22
NHAT_SESSIONS = 5    # n̂ — медиана числа баров последних 5 сессий
FC = ["rv", "rv_d0", "rv_w0", "rv_m0", "bv", "jump", "rsv_pos", "rsv_neg", "rskew", "rkurt", "rv_morning",
      "rv_midday", "rv_evening", "rv_IMOEX", "rv_RVI", "vix", "sp500", "brent", "gold", "key_rate_cbr", "fed_rate"]
CUTS = {"dev": pd.Timestamp("2021-12-31"), "full": pd.Timestamp("2026-02-27")}
STEPS = {"dev": tuple(range(2017, 2022)), "full": tuple(range(2017, 2027))}
NOTE = "исследовательский результат Ж-311; модели без выбора; заменяет M7.* (без результатов)"


def series_id(model: str, scope: str) -> str:
    return f"M7b.{model}.{scope}"  # M7.* — первая регистрация, заменена до счёта (↺ карточки: артефакт IRAO, IGARCH)


def code_sha() -> str:
    h = hashlib.sha256()
    for f in sorted(Path(__file__).parent.glob("*.py")):
        if f.name not in ("report.py", "repro.py"):  # таблицы и сверка печатного ряда не влияют на прогнозы
            h.update(f.read_bytes())
    return h.hexdigest()


def params(model: str, scope: str) -> dict:
    base = {"model": model, "scope": scope, "scale": "O", "steps": STEPS[scope], "window": "expanding",
            "pairs": "t+ <= 31.12.(Y-1)", "bars": "bars_10m_full, все бары, ночной разрыв оставлен"}
    if model == "GJR":
        return {**base, "spec": "GJR(1,1,1) normal zero-mean, fit once per step", "nhat": f"median {NHAT_SESSIONS} sessions",
                "forecast": "analytic multistep, bars N+(h-1)n+1..N+hn"}
    return {**base, "features": FC, "seq": SEQ, "layers": 2, "hidden": 64, "dropout": 0.2, "batch": 32, "lr": 1e-3,
            "epochs": EPOCHS, "patience": PATIENCE, "seeds": SEEDS, "target": "ln RV std", "avg": "exp(mean yhat)",
            "train": "t+ <= 31.12.(Y-2)", "val": "year Y-1, t+ <= 31.12.(Y-1)"}


def params_sha(model: str, scope: str) -> str:
    card = hashlib.sha256(CARD.read_bytes()).hexdigest()
    body = json.dumps(params(model, scope), sort_keys=True, default=str)
    return hashlib.sha256((card + body).encode()).hexdigest()
