"""В4-H1F: результат ворот (М17 full, граница «≤»), известный ответ, `--check` не пишет (№ 123) и ловит подмену числа / ряда / кода. Синтетика.

Мутанты: порог строгий «<» вместо «≤»; перепутанный знак прогноза (f = 2·rv вместо rv/2); `check`, пишущий файл; подменённое число в `.csv`.
"""
import hashlib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_gl3v_lgbm_h1f_syn import NAME, FakeEnv, geo_with_tp, mutant, setup_gate, world  # noqa: F401

from models_v2.gl3v.common import data
from models_v2.gl3v.lgbm_h1f import gate, score, spec


def const_ratio_frame(ratio: float) -> pd.DataFrame:
    d = pd.to_datetime(["2018-03-01", "2018-03-02", "2018-03-05"])
    rv = np.exp(np.random.default_rng(3).normal(-9, 0.3, 51))
    return pd.DataFrame({"date": list(d) * 17, "ticker": np.repeat(list(data.TICKERS), 3), "rv": rv, "f": rv / ratio})


def test_m17_known_answer_and_sign():
    q = lambda r: r - np.log(r) - 1.0  # noqa: E731 — QLIKE при rv/f = r (формула протокола)
    assert score.m17_full(score.build_L(const_ratio_frame(2.0))) == pytest.approx(q(2.0), abs=1e-12)
    assert score.m17_full(score.build_L(const_ratio_frame(0.5))) == pytest.approx(q(0.5), abs=1e-12)
    assert abs(q(2.0) - q(0.5)) > 0.1  # перепутанный знак (f = 2 rv вместо rv / 2) даёт другое число


def test_passed_is_non_strict_at_goal_and_mutant_is_caught():
    assert score.passed(0.37, 0.37) and score.passed(0.3699999, 0.37) and not score.passed(0.3700001, 0.37)
    bad = mutant("models_v2.gl3v.lgbm_h1f.score", ("return bool(m17 <= goal)", "return bool(m17 < goal)"))
    assert not bad.passed(0.37, 0.37), "мутант «<» отличим на границе — честный «≤» даёт пройдено"


def test_gate_exactly_at_goal_is_passed_and_epsilon_below_is_not(world, tmp_path, monkeypatch):
    m = score.m17_full(score.build_L(geo_with_tp(world)))
    s = setup_gate(tmp_path / "eq", monkeypatch, world, goal=m)
    r = gate.gate(NAME, FakeEnv(world), **s)
    assert r["m17_full"] == m and r["passed"] == "да"
    assert "ПРОЙДЕНЫ" in Path(s["docs"] / NAME / "VOROTA_REZULTAT.md").read_text(encoding="utf-8")
    s2 = setup_gate(tmp_path / "lt", monkeypatch, world, goal=np.nextafter(m, 0.0))
    assert gate.gate(NAME, FakeEnv(world), **s2)["passed"] == "нет"


def snap(root: Path) -> dict:
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.rglob("*")) if p.is_file()}


@pytest.fixture(scope="module")
def opened(world, tmp_path_factory):
    tp = tmp_path_factory.mktemp("opened")
    with pytest.MonkeyPatch.context() as mp:
        s = setup_gate(tp, mp, world, goal=0.0)
        gate.gate(NAME, FakeEnv(world), **s)
    return tp, s


def paths(s):
    return spec.paths(spec.CANDS[NAME], s["out"], s["docs"])


def run_check(world, s, monkeypatch, g=gate, **kw):
    monkeypatch.setattr(spec, "BASE_M17_FULL", world["base_m17"])
    monkeypatch.setitem(spec.CANDS, NAME, replace(world["c"], goal=0.0, m17_dev=score.m17_dev(geo_with_tp(world))))  # как в `setup_gate`
    return g.check(NAME, FakeEnv(world), out=s["out"], docs=s["docs"], sha=s["sha"], **kw)


def test_check_is_clean_and_writes_nothing(world, opened, monkeypatch):
    tp, s = opened
    before = snap(tp)
    assert run_check(world, s, monkeypatch) == []
    assert snap(tp) == before


def test_mutant_check_that_writes_is_caught(world, opened, monkeypatch):
    tp, s = opened
    bad = mutant("models_v2.gl3v.lgbm_h1f.gate", ('    frame = pd.read_parquet(p["series"])\n', '    frame = pd.read_parquet(p["series"])\n    Path(p["abort"]).write_text("x")\n'))
    before = snap(tp)
    run_check(world, s, monkeypatch, g=bad)
    assert snap(tp) != before, "мутант пишет файл — сверка снимка это видит"
    paths(s)["abort"].unlink()
    assert snap(tp) == before


def test_check_catches_tampered_number_series_md_and_code(world, opened, monkeypatch, tmp_path):
    tp, s = opened
    p = paths(s)
    saved = {k: Path(p[k]).read_bytes() for k in ("res_csv", "res_md", "series")}
    try:
        txt = saved["res_csv"].decode()
        head, row = txt.splitlines()
        cells = row.split(",")
        cells[2] = repr(float(cells[2]) - 0.01)
        Path(p["res_csv"]).write_text(head + "\n" + ",".join(cells) + "\n", encoding="utf-8")
        assert any("m17_full" in x for x in run_check(world, s, monkeypatch))
        Path(p["res_csv"]).write_bytes(saved["res_csv"])
        Path(p["res_md"]).write_text(saved["res_md"].decode().replace("М17 full", "М17 full!"), encoding="utf-8")
        assert any("md" in x for x in run_check(world, s, monkeypatch))
        Path(p["res_md"]).write_bytes(saved["res_md"])
        df = pd.read_parquet(p["series"])
        df.loc[df.index[0], "f"] *= 1.5
        df.to_parquet(p["series"])
        assert any("series_sha256" in x or "m17" in x for x in run_check(world, s, monkeypatch))
    finally:
        for k, b in saved.items():
            Path(p[k]).write_bytes(b)
    assert run_check(world, s, monkeypatch) == []
    s2 = {**s, "sha": "z" * 64}
    assert any("код изменён" in x for x in run_check(world, s2, monkeypatch))


def test_check_without_files_reports_and_does_not_raise(world, tmp_path, monkeypatch):
    s = setup_gate(tmp_path, monkeypatch, world)
    assert any("нет файлов" in x for x in run_check(world, s, monkeypatch))
