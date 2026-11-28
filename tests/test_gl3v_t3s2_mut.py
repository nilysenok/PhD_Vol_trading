"""Р5-SIMPLGB: мутанты. (1) калибровка кандидата берёт кадры чужого ряда; (2) группа признаков выбрана по важности (код читает важность,
состав групп расходится с карточкой); (3) порядок цепочки: накопленное состояние не включает отклонённое. Боевой реестр и данные не меняются."""
from __future__ import annotations

import ast

import pytest

from models_v2.gl3v.kal import calc as kcalc
from models_v2.gl3v.t3s2 import chain, sel, spec as S

BANNED = {"feature_importances_", "feature_importance", "importance_type", "shap", "plot_importance"}


def scan_banned(src: str) -> list:
    """Имена и атрибуты, связанные с важностью признаков."""
    hit = []
    for n in ast.walk(ast.parse(src)):
        names = [n.attr] if isinstance(n, ast.Attribute) else [n.id] if isinstance(n, ast.Name) else [n.module or ""] if isinstance(n, ast.ImportFrom) else [a.name for a in n.names] if isinstance(n, ast.Import) else []
        hit += [x for x in names if any(b in x.lower() for b in BANNED)]
    return hit


def test_no_importance_in_module_code_and_scanner_catches_mutant():
    from pathlib import Path
    for f in sorted(Path(S.__file__).parent.glob("*.py")):
        assert scan_banned(f.read_text()) == [], f.name
    assert scan_banned("w = model.feature_importances_\nnames = cols[w.argsort()[-8:]]")
    assert scan_banned("import shap")


def test_groups_in_card_are_nested_sized_and_equal_code_view():
    g = S.groups_from_card()
    assert {k: len(v) for k, v in g.items()} == {"G5": 5, "G8": 8, "G12": 12}
    assert set(g["G5"]) < set(g["G8"]) < set(g["G12"]) and len(set(g["G12"])) == 12
    ids = {c[2] for c in S.CHAIN if c[1] == "feat"}
    assert ids == set(g)


def test_card_sha_and_group_list_enter_registration_key(tmp_path, monkeypatch):
    base = S.params_sha("F8", S.state_dict({"feat": "G8"}), "dev")
    text = S.CARD.read_text()
    alt = tmp_path / "S2_CARD.md"
    alt.write_text(text.replace("`G8 = rv_pit, rv_w, rv_m, rv_q, jump, jump_lag1, jump_lag5, jump_lag22`", "`G8 = rv_pit, rv_w, rv_m, rv_q, jump, jump_lag1, jump_lag5, volume`"))
    monkeypatch.setattr(S, "CARD", alt)
    assert S.groups_from_card()["G8"][-1] == "volume"
    assert S.params_sha("F8", S.state_dict({"feat": "G8"}), "dev") != base, "изменённая группа или карточка не меняет ключ регистрации"


def test_calibration_uses_only_own_series_and_mutant_is_caught(monkeypatch):
    seen = []
    monkeypatch.setattr(sel, "raw_frames", lambda k, window="dev": [f"frames:{k}"])
    monkeypatch.setattr(kcalc, "calibrate", lambda x, v, c: seen.append((x, c.label)) or x)
    sel.calibrated("F12", "KL1")
    assert seen == [("frames:F12", "T3S2.F12")]

    def mutant(k, variant, window="dev"):  # чужой ряд: база вместо кандидата
        return [kcalc.calibrate(x, variant, sel.cell_of(k)) for x in sel.raw_frames(S.BASE_ID, window)]
    seen.clear()
    mutant("F12", "KL1")
    with pytest.raises(AssertionError):
        assert seen == [("frames:F12", "T3S2.F12")]


def _frames(f):
    import numpy as np
    import pandas as pd
    d = pd.DataFrame([(pd.Timestamp(y, 1, 3) + pd.Timedelta(days=i), f"T{t:02d}", 1.0, f) for y in range(2017, 2022) for i in range(10) for t in range(17)], columns=["date", "ticker", "rv", "f"])
    return [d.assign(tp=d["date"])]


def test_robust_counts_years_and_tickers_where_candidate_not_worse(monkeypatch):
    from models_v2.gl3v.kal import evalu
    monkeypatch.setattr(evalu, "window", lambda L, h, w: L)
    better, worse = _frames(1.1), _frames(2.0)
    assert sel.robust(better, worse) == {"years_ok": 5, "years_n": 5, "tickers_ok": 17, "tickers_n": 17}
    assert sel.robust(worse, better) == {"years_ok": 0, "years_n": 5, "tickers_ok": 0, "tickers_n": 17}, "аргументы перепутаны: кандидат и база меняются местами"


def _dec(k, ok):
    return {"id": k, "dim": next(c[1] for c in S.CHAIN if c[0] == k), "accepted": ok, "time": "2026-11-28T22:00:00", "dev": {"M17": 0.4}}


def test_chain_state_stacks_accepted_and_skips_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "DECISIONS", tmp_path / "D.json")
    chain._save([_dec("KL0", False), _dec("F12", True), _dec("F8", False)])
    st = {r["id"]: r for r in chain.status()}
    assert st["F5"]["status"] == "после остановки измерения не считался"
    assert st["T100"]["status"] == "не считался" and st["T100"]["state"]["feat"] == "G12" and st["T100"]["state"]["trees"] == 100
    assert chain.next_candidate()["id"] == "T100" and chain.accepted_state()["feat"] == "G12"
    assert st["T50"]["status"] == "ждёт решения предыдущего" and chain.simplest_id() == "F12"


def test_rejected_candidate_never_enters_state(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "DECISIONS", tmp_path / "D.json")
    chain._save([_dec("KL0", False), _dec("F12", False), _dec("T100", False)])
    st = {r["id"]: r for r in chain.status()}
    assert st["M250"]["state"]["feat"] is None and st["M250"]["state"]["trees"] is None and st["M250"]["status"] == "не считался"
    assert chain.simplest_id() == S.BASE_ID
