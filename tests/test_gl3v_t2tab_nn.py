"""Таблица 2.9: число параметров по архитектуре (известный ответ), сверка с SLOZHNOST, отклонения от docx."""
from __future__ import annotations

import csv

from models_v2.gl3v.t2tab import src, t_nn


def test_n_params_known_answer_tiny_net():
    # LSTM n_in=1, hid=1, 1 слой: 4*1*(1+1) + 2*4*1 = 16, + Linear(1,1) = 2 → 18; GRU: 3*2 + 2*3 = 12 + 2 = 14
    assert t_nn.n_params("LSTM", 1, 1, 1) == 18 and t_nn.n_params("GRU", 1, 1, 1) == 14
    assert t_nn.n_params("LSTM", 1, 1, 2) == 18 + 4 * 1 * 2 + 8 and t_nn.n_params("LSTM", 3, 2, 1) == 4 * 2 * 5 + 16 + 3


def test_architecture_params_equal_slozhnost():
    f = t_nn.facts()
    with open(src.SLOZHNOST, newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["model"] in ("LSTM", "GRU")]
    assert rows
    for r in rows:
        assert int(r["params"]) == t_nn.n_params(r["model"], len(f["features"]), f["hidden"], f["layers"])


def test_deviations_flagged_and_gru_has_no_scheduler_or_clipping():
    slo = list(csv.DictReader(open(src.SLOZHNOST, newline="", encoding="utf-8")))
    rows = {r["parameter"]: r for r in t_nn.t29(slo)}
    assert rows["epochs (max)"]["differs"] == "да" and rows["epochs (max)"]["lstm_orig"] == "100"
    assert rows["epochs (max)"]["lstm_fact"] == str(t_nn.facts()["epochs"]) or rows["epochs (max)"]["lstm_fact"] == t_nn.facts()["epochs"]
    for p in ("hidden_size", "num_layers", "dropout", "batch_size", "learning_rate", "Gradient clipping"):
        assert rows[p]["differs"] == "нет", p
    assert rows["LR scheduler"]["gru_fact"] == "нет" and rows["Gradient clipping"]["gru_fact"] == "нет"


def test_same_comparison_rules():
    assert t_nn._same(22, "22 дня") and not t_nn._same(50, "100") and t_nn._same("нет", "-") and not t_nn._same("Adam", "-")
    assert t_nn._same("ReduceLROnPlateau(patience=5)", "ReduceLROnPlateau") and not t_nn._same("Linear(32 → 1)", "Linear(64 → 1)")
