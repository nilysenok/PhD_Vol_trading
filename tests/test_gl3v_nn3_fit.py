"""Р3-NN: ширина сети, побитное совпадение с основным кэшем при hidden = 64, ключ кэша и регистрация до счёта. Тест в сеть не ходит; обучает один шаг (≈ 20 с)."""
from __future__ import annotations

import models_v2.s14  # noqa: F401  № 152: torch на 1 поток до любых вычислений torch (lightgbm/xgboost в том же процессе)

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import data as D
from models_v2.gl3v.common import reestr
from models_v2.gl3v.m7 import spec
from models_v2.gl3v.m7z import nn3_fit as NF
from models_v2.gl3v.m7z import nn3_train as TR


def _step(hidden):
    P = D.load("dev")
    g = P[P["ticker"] == "SBER"].sort_values("date").reset_index(drop=True)
    return NF.run_step(g, 1, 2019, "gru", hidden)


def test_hidden_64_equals_main_cache_bitwise_and_default_32_differs():
    c = pd.read_parquet(spec.OUT / "cache" / "gru_SBER_h1_2019.parquet")
    r64 = _step(64)
    assert all(np.array_equal(r64[f"yh{s}"].to_numpy(), c[f"yh{s}"].to_numpy()) for s in spec.SEEDS)
    r32 = _step(NF.HIDDEN)  # мутант «ширина не передана»: основной ряд не совпал бы с простым
    assert not any(np.array_equal(r32[f"yh{s}"].to_numpy(), c[f"yh{s}"].to_numpy()) for s in spec.SEEDS)


def test_width_32_has_fewer_parameters_and_is_in_params_sha(monkeypatch):
    n = lambda w: sum(p.numel() for p in NF.Net("lstm", 21, w).parameters())  # noqa: E731
    assert NF.HIDDEN == 32 and n(32) < n(64) and TR.params("lstm", "dev")["hidden"] == 32
    before = TR.params_sha("lstm", "dev")
    monkeypatch.setattr(NF, "HIDDEN", 64)  # мутант: ширина другая — ключ кэша обязан смениться
    assert TR.params_sha("lstm", "dev") != before


def test_cache_dir_is_not_the_main_cache():
    assert TR.CACHE != spec.OUT / "cache" and TR.cache_path("lstm", "SBER", 1, 2019).parent.name == "cache_nn3"


def test_read_cache_refuses_foreign_sha_and_missing_file(monkeypatch, tmp_path):
    monkeypatch.setattr(TR, "CACHE", tmp_path)
    with pytest.raises(SystemExit):
        TR.read_cache("lstm", "SBER", 1, 2019, "dev")
    ok = pd.DataFrame({"date": [1], "calc_sha": [TR.calc_sha()], "params_sha": [TR.params_sha("lstm", "dev")]})
    ok.to_parquet(TR.cache_path("lstm", "SBER", 1, 2019))
    assert len(TR.read_cache("lstm", "SBER", 1, 2019, "dev")) == 1
    for col in ("calc_sha", "params_sha"):  # мутант: файл от другого кода или другой спецификации
        ok.assign(**{col: "чужой"}).to_parquet(TR.cache_path("lstm", "SBER", 1, 2019))
        with pytest.raises(SystemExit):
            TR.read_cache("lstm", "SBER", 1, 2019, "dev")


def test_guard_refuses_unregistered_and_changed_code(monkeypatch):
    sid = TR.IDS["lstm"]["dev"]
    reg = [{"kind": "reg", "id": sid, "h": str(h), "code_sha": TR.calc_sha(), "params_sha": TR.params_sha("lstm", "dev")} for h in spec.HORIZONS]
    monkeypatch.setattr(reestr, "read", lambda *a, **k: [])
    with pytest.raises(SystemExit):
        TR.guard("lstm", "dev")
    monkeypatch.setattr(reestr, "read", lambda *a, **k: reg)
    TR.guard("lstm", "dev")
    monkeypatch.setattr(reestr, "read", lambda *a, **k: [dict(r, code_sha="старый") for r in reg])
    with pytest.raises(SystemExit):
        TR.guard("lstm", "dev")
    monkeypatch.setattr(reestr, "read", lambda *a, **k: [dict(r, params_sha="другая спецификация") for r in reg])
    with pytest.raises(SystemExit):
        TR.guard("lstm", "dev")
    monkeypatch.setattr(reestr, "read", lambda *a, **k: reg[:2])  # не на все h
    with pytest.raises(SystemExit):
        TR.guard("lstm", "dev")
