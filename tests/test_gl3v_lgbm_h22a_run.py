"""Лист В2-H22A: сквозной прогон на синтетическом мире в tmp_path — PIT от порчи после d, защита окна dev, запись и `--check`, CLI, (д) по каждому зерну, контроль соседа.

Боевые пути `docs/` и `data/regen` не пишутся: все записи — в tmp_path. Мутанты печатают MUTANT-CAUGHT.
"""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import test_gl3v_lgbm_h22a_world as W
from models_v2.gl3v.lgbm_h22a import __main__ as cli, anchors, layers, load, outputs, report, stages, tables, verdict

D0 = 1300  # порча RV с этой сессии: строки с датой раньше обязаны остаться прежними


@pytest.fixture(scope="module")
def honest(tmp_path_factory):
    root = W.write_world(tmp_path_factory.mktemp("honest"))
    return root, report.build(root)


@pytest.fixture(scope="module")
def corrupted(tmp_path_factory):
    return W.write_world(tmp_path_factory.mktemp("corrupt"), corrupt_from=D0)


def _upto(R: dict) -> dict:
    rows = (R["D"]["date"] < W.DATES[D0]).to_numpy()
    return {k: v[rows] for k, v in R["S"].items() if k.split(".")[0] in ("F3", "MON", "S10") and ".c." not in k}


def _differs(A: dict, B: dict) -> bool:
    return any(not np.array_equal(A[k], B[k]) for k in A)


def test_nesting_and_market_part_in_pipeline(honest):
    n = honest[1]["nest"]
    assert n["w0_floor0"] == 0.0 and n["pit_early"] == 0.0 and n["market"] <= 1e-12 and n["early_rows"] > 0


def test_corruption_of_rv_after_d_does_not_change_forecast_of_day_d_and_mutants_are_caught(honest, corrupted, monkeypatch):
    base = _upto(honest[1])
    assert not _differs(base, _upto(report.build(corrupted)))
    with monkeypatch.context() as m:  # мутант 1: d ≤ D вместо t⁺ ≤ D в выборе w, κ
        m.setattr(layers, "closed_index", lambda date, tp: (np.argsort(date, kind="stable"), np.searchsorted(np.sort(date), date, side="right")))
        assert _differs(base, _upto(report.build(corrupted)))
        print("MUTANT-CAUGHT: d ≤ D вместо t⁺ ≤ D (сквозной прогон)")
    real = anchors.roll_anchors
    with monkeypatch.context() as m:  # мутант 2: окно якоря включает день d+1
        def plus1(P, **kw):
            R = real(P, **kw)
            R[["am", "ag"]] = R.groupby("ticker", sort=False)[["am", "ag"]].shift(-1)
            return R
        m.setattr(anchors, "roll_anchors", plus1)
        assert _differs(base, _upto(report.build(corrupted)))
        print("MUTANT-CAUGHT: окно якоря с днём d+1 / порча RV после d меняет F дня d (сквозной прогон)")


def test_guard_refuses_row_after_2021_and_missing_target(tmp_path):
    with pytest.raises(SystemExit, match="отказ"):
        report.build(W.write_world(tmp_path / "a", extra_row_2022=True))
    bad = pd.DataFrame({"date": pd.to_datetime(["2021-12-30"]), "tp": pd.to_datetime(["2022-01-20"])})
    with pytest.raises(SystemExit, match="отказ"):
        load.guard_dev(bad, "x")
    with pytest.raises(SystemExit, match="отказ"):
        load.guard_dev(bad.assign(tp=pd.NaT, date=pd.to_datetime(["2021-12-30"])), "x")
    with pytest.raises(SystemExit, match="отказ"):
        load.src(tmp_path, "data/regen/gl3v/T3/T3c3.NOES.full.h22.s42.parquet")
    print("GUARD-OK: строка 2022, t⁺ > 2021, цель без даты, вход full — отказ")


def test_max_tplus_in_world_is_before_cut(honest):
    assert honest[1]["D"]["tp"].max() <= pd.Timestamp("2021-12-30")


def test_write_check_roundtrip_refusal_and_check_writes_nothing(honest, tmp_path):
    R = honest[1]
    doc, data = tmp_path / "doc", tmp_path / "data"
    outputs.write(R, doc, data)
    assert outputs.check(R, doc, data, real=False) == []
    assert "nan" not in (doc / "H22A_DEV.md").read_text().lower()
    snap = sorted((str(p), p.stat().st_mtime_ns) for p in tmp_path.rglob("*") if p.is_file())
    outputs.check(R, doc, data, real=False)
    assert snap == sorted((str(p), p.stat().st_mtime_ns) for p in tmp_path.rglob("*") if p.is_file())  # --check ничего не пишет
    R2 = dict(R, S=dict(R["S"], **{"F3.S3": R["S"]["F3.S3"] * 1.0001}))
    with pytest.raises(SystemExit, match="иным содержимым"):
        outputs.write(R2, doc, data)
    assert outputs.check(R, doc, data, real=False) == []  # отказ ничего не испортил
    (doc / "H22A_DEV.md").write_text("tamper")
    assert any("H22A_DEV.md" in b for b in outputs.check(R, doc, data, real=False))


def test_check_detects_substituted_number_and_series(honest, tmp_path):
    R = honest[1]
    doc, data = tmp_path / "doc", tmp_path / "data"
    outputs.write(R, doc, data)
    df = pd.read_csv(doc / "H22A_DEV.csv")
    df.loc[2, "эффект_%"] += 0.5
    df.to_csv(doc / "H22A_DEV.csv", index=False, float_format="%.6f")
    assert any("H22A_DEV.csv:эффект_%" in b for b in outputs.check(R, doc, data, real=False))
    p = data / "F3_S3.h22.dev.parquet"
    s = pd.read_parquet(p)
    s.loc[5, "f"] *= 1.0000001
    s.to_parquet(p, index=False)
    assert any("F3_S3" in b for b in outputs.check(R, doc, data, real=False))


def test_cli_refuses_unknown_flag_full_and_missing_mode_without_writing(capsys):
    def listing():
        return sorted(str(p) for d in (outputs.DOC, outputs.DATA) for p in Path(d).rglob("*") if p.is_file()) if outputs.DOC.exists() or outputs.DATA.exists() else []
    before = listing()
    for a in (["--bogus"], ["--check", "--bogus", "--data-root", "x"], ["--full", "--data-root", "x"], ["--write", "--full"], ["--data-root", "x"], ["--check", "--write", "--data-root", "x"], []):
        assert cli.main(a) == 2, a
    assert listing() == before
    assert "--full" in capsys.readouterr().out


def test_cards_unchanged_and_tampered_card_detected(tmp_path):
    assert outputs.cards_ok() == []
    reg = tmp_path / "reg.csv"
    rows = outputs.REG.read_text().splitlines()
    reg.write_text("\n".join(rows[:1] + [r.replace(r.split("|")[3], "0" * 64) if r.startswith("H22-2|") else r for r in rows[1:]]))
    assert outputs.cards_ok(reg) == ["карточка H22-2 изменена"]


def _rvframe():
    """Кадр 2017–2021 (все будни) × 17 бумаг; прогноз rv·e^k: потеря QLIKE растёт с |k| (k = 0 — точное попадание)."""
    dates = pd.bdate_range("2017-01-02", "2021-12-30")
    rv = np.exp(np.random.default_rng(1).normal(-8, 0.5, len(dates) * 17))
    return pd.DataFrame({"date": np.repeat(dates, 17), "ticker": list(load.TICKERS) * len(dates), "rv": rv}), rv


def _seed_case():
    """Слой лучше базы на зёрнах 42 и 43 и в целом; на зерне 44 — хуже (ошибка 0,6 против 0,2)."""
    D, rv = _rvframe()
    f = lambda k: rv * np.exp(k)  # noqa: E731
    return D, {"b42": f(0.6), "c42": f(0.1), "b43": f(0.6), "c43": f(0.1), "b44": f(0.2), "c44": f(0.6), "b": f(0.6), "c": f(0.1)}


def test_condition_d_is_per_every_seed_and_mutant_one_seed_is_caught(monkeypatch):
    D, S = _seed_case()
    pairs = (("b42", "c42"), ("b43", "c43"), ("b44", "c44"))
    m = verdict.metrics(D, S, "b", "c", pairs)
    assert m["seeds_all_better"] is False and verdict.conditions(m)["д"] is False and m["seed_gains"][2] < 0 < m["seed_gains"][0]
    ok, why = verdict.verdict(m, True)
    assert not ok and "(д)" in why
    monkeypatch.setattr(verdict, "seeds_ok", lambda gains: bool(gains[0] > 0))  # мутант: (д) по одному зерну
    assert verdict.metrics(D, S, "b", "c", pairs)["seeds_all_better"] is True
    print("MUTANT-CAUGHT: (д) по одному зерну")


def test_metrics_known_answer_and_sign():
    D, rv = _rvframe()
    S = {"w": rv * 2.0, "g": rv * 1.5}
    m = verdict.metrics(D, S, "w", "g")
    q = lambda r: r - np.log(r) - 1  # noqa: E731
    assert abs(m["gain_pct"] - 100 * (1 - q(1 / 1.5) / q(1 / 2.0))) < 1e-9 and m["tickers_better"] == 17
    assert verdict.metrics(D, S, "g", "w")["gain_pct"] < 0  # знак: кандидат хуже базы — минус


def test_neighbor_control_is_shifted_and_mutant_shift_zero_is_caught(honest, monkeypatch):
    D = honest[1]["D"]
    nb = stages.neighbor(D, "am")
    own = D["am"].to_numpy()
    first = D["date"] == D["date"].iloc[-1]
    assert (nb[first.to_numpy()] != own[first.to_numpy()]).all()
    spec = tables.SPECS[2]  # S3
    assert tables.row(D, honest[1]["S"], spec)["контроль"] == "да"
    C = stages.Ctx(D)
    with monkeypatch.context() as m:
        m.setattr(stages, "SHIFT", 0)
        S0 = stages.compute_all(C)[0]
        assert tables.row(D, S0, spec)["контроль"] == "нет"
    print("MUTANT-CAUGHT: контроль соседней бумаги без сдвига (сдвиг 0)")


def test_modules_fit_size_limits():
    """Файл ≤ 200 строк, функция ≤ 40 строк (код листа и его тесты)."""
    root = Path(report.HERE)
    for p in list(root.glob("*.py")) + list(Path(__file__).parent.glob("test_gl3v_lgbm_h22a*.py")):
        src = p.read_text()
        assert len(src.splitlines()) <= 200, p.name
        for n in ast.walk(ast.parse(src)):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                assert n.end_lineno - n.lineno + 1 <= 40 or "xtask: длинная" in src.splitlines()[n.lineno - 1], f"{p.name}:{n.name}"
