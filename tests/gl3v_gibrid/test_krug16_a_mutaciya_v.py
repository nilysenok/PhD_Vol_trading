"""Круг 16, часть А (Z29, К19): мутация (в) — в p̂ входят исходы, ещё не известные на d — ловится проверкой утечки на настоящих рядах (дата 24.04.2019): подмена исходов событий, решение по которым после d, меняет прогноз на строках до d."""
from __future__ import annotations

import numpy as np

from models_v2.gl3v.gibrid import krug16_a as G, krug16_a_utechka as U, pravila_dr as DR


def test_mutaciya_v_neizvestnye_iskhody_v_phat_lovitsya_na_nastoyashchih_ryadah(monkeypatch):
    dfs, cols = U.okno("2019-04-24")
    with monkeypatch.context() as mp:
        mp.setattr(DR, "iskhody_izvestny", lambda X, d: np.ones(len(d), bool))
        assert U.utechka(dfs, cols, G.kontekst16(), "2019-04-24")["utechka"] > 0  # без мутации — 0 (`test_krug16_a_utechka_2019`)
