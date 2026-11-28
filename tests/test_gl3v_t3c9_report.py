"""T3, цикл 9 (h22): p по перестановкам контроля к2, поправка мощности, условие (е) и отказ неизвестного флага отчёта — синтетика во временном каталоге."""
from __future__ import annotations

import json
from statistics import NormalDist

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import evalq
from models_v2.gl3v.t3c9 import fit, report, report_ctrl as rc


def _cand(scale=1.0):
    d = pd.bdate_range("2017-01-02", "2021-12-31")
    rng = np.random.default_rng(0)
    df = pd.concat([pd.DataFrame({"date": d, "ticker": t, "rv": np.exp(rng.normal(0, 0.3, len(d)))}) for t in ("A", "B")], ignore_index=True)
    return df.assign(f=df["rv"] * scale)


def _ctrl_files(tmp_path, monkeypatch, scale):
    c = _cand()
    big = pd.concat([c.assign(f=c["rv"] * scale, lag=g) for g in range(252, 272)], ignore_index=True)
    monkeypatch.setattr(fit, "OUT", tmp_path)
    nm = fit.CTRL["LV"]
    big.to_parquet(tmp_path / f"{nm}.h22.s42.parquet")
    (tmp_path / f"{nm}.h22.s42.json").write_text(json.dumps({"lags": list(range(252, 272))}))
    return c


def test_ctrl_p_known_answers_direction_and_ties(tmp_path, monkeypatch):
    cand = _ctrl_files(tmp_path, monkeypatch, 2.0)  # реализации хуже кандидата (кандидат идеален): k = 0
    assert rc.p_ctrl("LV", cand) == (0, 1 / 21)
    cand2 = _ctrl_files(tmp_path, monkeypatch, 1.0)  # реализации равны кандидату: равенство засчитывается «не хуже» → k = 20, p = 1
    assert rc.p_ctrl("LV", cand2) == (20, 1.0)
    cand3 = _cand(3.0)  # кандидат хуже всех реализаций (f = 2·rv лучше, чем 3·rv): k = 20
    assert rc.p_ctrl("LV", cand3) == (20, 1.0)
    cand = _ctrl_files(tmp_path, monkeypatch, 2.0)
    lg, d1k, d1c = rc.ctrl_d1("LV", cand)
    assert len(lg) == 20 and d1c == pytest.approx(0.0, abs=1e-12) and min(d1k) > 0


def test_ctrl_requires_same_rows_as_candidate(tmp_path, monkeypatch):
    cand = _ctrl_files(tmp_path, monkeypatch, 2.0)
    with pytest.raises(evalq.KeyMismatch):
        rc.p_ctrl("LV", cand.iloc[:-5])


def test_power_line_known_answer_and_unidentifiable_p():
    m = {"gain_pct": 4.0, "dm_nw_p1": 0.10}
    se = 4.0 / NormalDist().inv_cdf(0.9)
    assert f"SE ≈ {se:.1f} %" in rc.power_line(m) and f"MDE ≈ {2.12 * se:.1f} %" in rc.power_line(m)
    assert "SE ≈ 3.1 %" in rc.power_line(m) and "MDE ≈ 6.6 %" in rc.power_line(m)
    assert "SE ≈ 3.1" in rc.power_line({"gain_pct": -4.0, "dm_nw_p1": 0.90})  # знак эффекта и p зеркальны: тот же SE
    assert "не восстанавливается" in rc.power_line({"gain_pct": 0.3, "dm_nw_p1": 0.5})


def test_condition_e_gates_acceptance_in_decide(monkeypatch):
    """Принятие требует (е): ступень, проходящая R2, при p по перестановкам ≥ 0,10 отклоняется (мутация «принятие без (е)»)."""
    fr = {f"B{s}": pd.DataFrame() for s in fit.SEEDS} | {f"C{s}": pd.DataFrame() for s in fit.SEEDS} | {"C42": pd.DataFrame()}
    good = {"gain_pct": 5.0, "years_better": 5, "worst_year_pct": 1.0, "tickers_better": 17, "dm_nw_p1": 0.01, "seeds_all_better": True}
    monkeypatch.setattr(report.post, "compare", lambda *a, **k: good)
    monkeypatch.setattr(report.rc, "p_ctrl", lambda st, c: (3, 4 / 21))
    m, ok, conds = report.decide("LV", fr)
    assert not ok and conds[-1][0].startswith("(е)") and not conds[-1][2] and all(c[2] for c in conds[:-1])
    monkeypatch.setattr(report.rc, "p_ctrl", lambda st, c: (0, 1 / 21))
    assert report.decide("LV", fr)[1] is True
    monkeypatch.setattr(report.post, "compare", lambda *a, **k: {**good, "dm_nw_p1": 0.2})  # (г) не выполнено при хорошем (е)
    assert report.decide("LV", fr)[1] is False


def test_report_unknown_flag_refuses_without_write(tmp_path, monkeypatch):
    monkeypatch.setitem(report.PATH, "dev", tmp_path / "C9_DEV.md")
    assert report.main(["--help"]) == 2 and report.main(["--chek", "dev"]) == 2 and report.main(["--write", "x"]) == 2 and report.main([]) == 2
    assert not (tmp_path / "C9_DEV.md").exists()
