"""Р5-TAB2, таблица 2.5: состав коэффициентов HAR-J (25 и 20) и HAR-C (20); арифметика состава сходится с n_inputs; мутант — подменённая карточка."""
from __future__ import annotations

import csv
import re

from models_v2.gl3v.t2tab import src, t_feat

PARTS = r"(\d+) (?:наклон|скач|свободн)"


def _sum(text: str) -> int:
    return sum(int(x) for x in re.findall(PARTS, text))


def _models() -> list:
    with open(src.OUT / "2_5_modeli.csv", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_known_answer_composition_text_and_arithmetic():
    c = t_feat.harj_composition()
    assert _sum(c[25]) == 25 and _sum(c[20]) == 20
    assert "5 скачков" in c[25] and "5 скачков" not in c[20]


def test_real_rows_composition_matches_n_inputs():
    rows = _models()
    harj = [r for r in rows if r["model"] == "HAR-J"]
    assert harj and all(r["composition"].startswith(f"{r['features_fact']} коэффициентов") for r in harj)
    for r in harj:
        if r["features_fact"] in ("25", "20"):
            assert _sum(r["composition"]) == int(r["features_fact"])
    harc = next(r for r in rows if r["model"] == "HAR-C")
    assert "наклонов 3" in harc["composition"] and "17 бумаг" in harc["composition"]


def test_mutation_tampered_card_breaks_arithmetic(tmp_path, monkeypatch):
    text = src.G.joinpath("T1/S/S_CARD.md").read_text(encoding="utf-8").replace("5 скачков", "6 скачков")
    p = tmp_path / "S_CARD.md"
    p.write_text(text, encoding="utf-8")
    monkeypatch.setattr(t_feat, "S_CARD", p)
    assert _sum(t_feat.harj_composition()[25]) == 26  # арифметический тест в реальной таблице это увидит


def test_missing_composition_is_marked_no_source(tmp_path, monkeypatch):
    p = tmp_path / "S_CARD.md"
    p.write_text("пусто", encoding="utf-8")
    monkeypatch.setattr(t_feat, "S_CARD", p)
    v = {"model": "HAR-J", "n_inputs": 25.0}
    assert t_feat._composition(v, t_feat.harj_composition()).startswith("нет источника")
