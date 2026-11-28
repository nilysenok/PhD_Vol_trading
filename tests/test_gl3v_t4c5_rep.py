"""Р5-T4C5R: отчёты цикла 5 — таблица 2×2 (известный ответ), N на день регистрации, `--write`/`--check` по снимку, отказ на неизвестном флаге, подмена числа ловится. Реестр и каталог отчётов — в tmp_path.

Единицы dev строятся на синтетике (`run_unit.compute`, проверка (24) подменена) и кладутся в tmp; реальные отчёты сверяются только в тесте на реальных единицах (skip без них).
"""
import pickle

import numpy as np
import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4c5 import ladder as LD, rep, rep_full, rep_tab as T, run as RUN, run_unit as RU
from tests import gl3v_t4c5_run_helpers as W
from tests.test_gl3v_t4c5_run_lam import good


def test_grid_2x2_known_answer_and_contributions():
    sc = {"B0": {"m17": 0.50, "d1": 0.5}, "F": {"m17": 0.48, "d1": 0.5}, "L1.B0": {"m17": 0.49, "d1": 0.5}, "L1.F": {"m17": 0.4704, "d1": 0.5}}
    t = T.grid_2x2(sc, {"B0": "L1", "F": "L1"})
    assert list(t["cell"]) == ["B0", "Λ(B0)", "F", "Λ(F)"] and list(t["series"]) == ["B0", "L1.B0", "F", "L1.F"]
    c = t.attrs["contrib"]
    assert c["калибровка: Λ(B0) против B0"] == pytest.approx(-2.0) and c["архитектура: F против B0"] == pytest.approx(-4.0)
    assert c["собственная ценность гибрида = архитектура над одним Λ: Λ(F) против Λ(B0)"] == pytest.approx(100 * (0.4704 / 0.49 - 1)), "ценность — против Λ(B0), не против B0"
    z = T.grid_2x2(sc, {"B0": None, "F": None})
    assert list(z["series"]) == ["B0", "B0", "F", "F"] and z["vs_B0_pct"].tolist() == pytest.approx([0.0, 0.0, -4.0, -4.0]), "Λ0: ячейка Λ = свой ряд без слоя"


def test_n_registered_counts_up_to_last_own_row_and_ignores_later_registrations(monkeypatch):
    own = [{"kind": "reg", "id": i, "h": str(h), "scope": "dev"} for i, h in LD.all_registered()]
    before = [{"kind": "reg", "id": "OLD", "h": "1", "scope": "dev"}, {"kind": "reg", "id": "OLD2", "h": "5", "scope": "full"}]
    later = [{"kind": "reg", "id": "LATER", "h": "1", "scope": "dev"}]
    monkeypatch.setattr(T.reestr, "n_prior", lambda: 100)
    monkeypatch.setattr(T.reestr, "read", lambda *a, **k: before + own)
    n1 = T.n_registered()
    monkeypatch.setattr(T.reestr, "read", lambda *a, **k: before + own + later + [{"kind": "res", "id": "T4C5H1.B0", "h": "1", "scope": "dev"}])
    assert n1 == 100 + 2 + len(own) and T.n_registered() == n1, "проверка закрытого этапа не зависит от последующих записей (класс № 178/215)"


@pytest.fixture()
def units(tmp_path, monkeypatch):
    monkeypatch.setattr(RUN, "OUT", tmp_path / "out")
    (tmp_path / "out").mkdir()
    for h, c in ((1, W.ctx_h1(True)), (5, W.ctx_h5(True)), (22, W.ctx_h22("mid"))):
        with open(RUN.unit_path(h), "wb") as f:
            pickle.dump(RU.compute(c, strict=False, check=good), f)
    monkeypatch.setattr(T, "n_registered", lambda: 12345)
    monkeypatch.setattr(rep, "DOC", tmp_path / "doc")
    (tmp_path / "doc").mkdir()
    return tmp_path


def test_dev_report_text_follows_data_and_has_all_tables(units):
    out = rep.outputs()
    s = out["C5_DEV.md"]
    assert "принята цепочка M1" in s and "принята цепочка Z1" in s and s.count("Таблица 2×2") == 3 and "N программы на день регистрации: 12345" in s
    assert {"C5_R1.csv", "C5_LAMBDA.csv", "C5_2X2_DEV.csv"} <= set(out) and "ни одна ступень не принята" not in s.split("## h = 5")[0]
    assert s.count("M1o") >= 2 and "Z1t" in s and "Z1c" in s and "K1" in s


def test_write_then_check_ok_check_writes_nothing_and_substituted_number_is_caught(units, monkeypatch):
    monkeypatch.setattr(rep_full, "outputs", lambda: {})
    rep.main(["--write", "dev"])
    files = {p.name: p.read_bytes() for p in (units / "doc").iterdir()}
    assert "C5_DEV.md" in files
    rep.main(["--check", "dev"])
    assert {p.name: p.read_bytes() for p in (units / "doc").iterdir()} == files, "--check изменил файлы"
    p = units / "doc" / "C5_DEV.md"
    p.write_text(p.read_text(encoding="utf-8").replace("12345", "12346"), encoding="utf-8")
    with pytest.raises(SystemExit, match="расхождение"):
        rep.main(["--check", "dev"])
    with pytest.raises(SystemExit, match="расхождение"):
        rep.main(["--write", "dev"])
    assert "12345" not in p.read_text(encoding="utf-8"), "--write перезаписал иное содержимое"


def test_unknown_flags_and_arguments_refused_without_write(units):
    for a in ([], ["--chek"], ["--help"], ["--write", "--check"], ["--check", "x"], ["--write", "dev", "full"], ["dev"]):
        with pytest.raises(SystemExit):
            rep.main(a)
    assert not any((units / "doc").iterdir())


def test_full_report_for_accepted_requires_full_file(units, monkeypatch):
    from models_v2.gl3v.t4c2 import chan as C2
    u = T.dev_unit(1)
    assert rep_full.accepted(u) and not RUN.full_path(1).exists()
    monkeypatch.setattr(rep_full.RI, "load", lambda h, scope="dev": {**W.ctx_h1(True), "scope": scope})
    with pytest.raises(C2.NotFrozen, match="full не посчитан"):
        rep_full.inputs(1, u)


def test_real_reports_match_files():
    if not all(RUN.unit_path(h).exists() for h in LD.HS) or not (rep.DOC / "C5_DEV.md").exists() or not (rep.DOC / "C5_FULL.md").exists():
        pytest.skip("нет единиц или отчётов")
    before = {p.name: p.read_bytes() for p in rep.DOC.iterdir()}
    rep.main(["--check"])
    assert {p.name: p.read_bytes() for p in rep.DOC.iterdir()} == before and np.isfinite(len(before))
