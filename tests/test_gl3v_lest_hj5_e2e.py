"""LEST HJ5: сквозной прогон `run` → `check` во временных каталогах на ЗАМЕНАХ новых ступеней записанными спецификациями (`S.NEW` подменён): новые ступени этим тестом не считаются —
проверяется механика (запись рядов и реестра, пересборка выходов из рядов, отказы проверки). Построение один раз на модуль, каждый тест работает с копией."""
from __future__ import annotations

import os
import shutil
from datetime import datetime

import pandas as pd
import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.lest_hj5 import calc, ctrl, out, run, spec as S
from models_v2.gl3v.upr11 import spec as S11

MINE = {s.rid for s in S.NEW_IDS}


def patch(mp, root):
    mp.setattr(S, "REGISTRY", root / "REESTR.csv")
    mp.setattr(S, "OUT", root / "ряды")
    mp.setattr(S, "RESULT", root / "rezultat")
    mp.setattr(S, "inputs_sha", lambda: "f" * 64)
    mp.setattr(S, "NEW", {"L0a": S11.cfg_of(S.CELL, ["DJ"]), "L0b": S11.cfg_of(S.CELL, ["DW"]), "L1": S11.cfg_of(S.CELL, ["P1"]), "L2": S11.cfg_of(S.CELL, ["P4"]), "L3": S11.cfg_of(S.CELL, ["P3"])})
    mp.setattr(ctrl, "run_all", lambda eng: {"К1 метрика": "ok: заглушка контролей (проверяются отдельно)", "К2 S1 пересчитана": "ok: заглушка", "К2 L1 при k = 9 ≡ C1": "ok: заглушка"})


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root, mp = tmp_path_factory.mktemp("lest"), pytest.MonkeyPatch()
    patch(mp, root)
    try:
        run.register()
        picks = run.run()
    finally:
        mp.undo()
    return root, picks


@pytest.fixture
def done(built, tmp_path, monkeypatch):
    root, picks = built
    w = tmp_path / "w"
    shutil.copytree(root, w)
    patch(monkeypatch, w)
    return w, picks


def first_new():
    return next(s for s in S.LADDER if s.kind == "new")


def test_outputs_registry_and_clean_check(done):
    _, picks = done
    for f in run.OUTPUTS:
        assert (S.RESULT / f).exists()
    st, rs = out.read_csv(S.RESULT / "STUPENI.csv"), out.read_csv(S.RESULT / "RESHENIE.csv")
    assert len(st) == 24 and list(st["№"]) == list(range(1, 25)) and len(rs) == 4
    assert rs.iloc[0]["статус"] == "решает" and set(rs["статус"].iloc[1:]) == {"справочно"}
    assert (S.RESULT / "REZULTAT.md").read_text().splitlines()[0].startswith("Выбрана по В2: ")
    assert (S.RESULT / "STUPENI.csv").read_text().startswith("# статус:")
    res = [r for r in reestr.read(S.REGISTRY) if r["kind"] == "res"]
    assert len(res) == 13 and {r["id"] for r in res} == MINE
    assert picks["b2"] == (None if rs.iloc[0]["ступень"] == "нет" else rs.iloc[0]["ступень"])
    assert all(p.exists() for s in S.LADDER if s.kind not in ("base", "exact") for p in [S.series_path(s, "dev")])
    assert all(pd.read_parquet(p)["date"].max() <= pd.Timestamp(S.LAST_DATE) for p in S.OUT.glob("*.parquet"))
    assert run.check() == []


def test_second_run_is_refused_and_nothing_is_overwritten(done):
    before = {f: (S.RESULT / f).read_bytes() for f in run.OUTPUTS}
    with pytest.raises(SystemExit, match="выходы уже записаны"):
        run.run()
    assert before == {f: (S.RESULT / f).read_bytes() for f in run.OUTPUTS}


def test_check_catches_substituted_number_in_table_and_in_report(done):
    p = S.RESULT / "STUPENI.csv"
    p.write_text(p.read_text().replace("да", "нет", 1))
    assert any("STUPENI.csv" in b for b in run.check())
    p2 = S.RESULT / "REZULTAT.md"
    p2.write_text(p2.read_text().replace("Выбрана по В2", "Выбрана ПОДМЕНА", 1))
    assert any("REZULTAT.md" in b for b in run.check())


def test_check_catches_changed_series_and_series_before_registration(done):
    p = S.series_path(first_new(), "dev")
    fr = pd.read_parquet(p)
    fr["f"] = fr["f"] * 1.0001
    fr.to_parquet(p, index=False)
    assert any("расходится с пересборкой" in b for b in run.check())
    old = datetime.fromisoformat(min(r["time"] for r in reestr.read(S.REGISTRY))).timestamp() - 3600
    os.utime(p, (old, old))
    assert any("раньше регистрации" in b for b in run.check())


def test_reader_does_not_materialise_2026_rows(done):
    p = S.series_path(first_new(), "dev")
    fr = pd.read_parquet(p)
    fr.loc[fr.index[-1], "date"] = pd.Timestamp("2026-01-12")
    fr.to_parquet(p, index=False)
    got = calc.read_series(p)
    assert len(got) == len(fr) - 1 and got["date"].max() <= pd.Timestamp(S.LAST_DATE)
