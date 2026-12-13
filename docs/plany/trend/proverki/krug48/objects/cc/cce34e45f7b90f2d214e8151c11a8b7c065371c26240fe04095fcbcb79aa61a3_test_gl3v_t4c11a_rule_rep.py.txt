"""Р7-K11A, K11A-4/5: правило принятия карточки (`calc11a.decide`), к2 (p по формуле), отчёт dev (`rep11a`) — генератор, `--check` только читает, sha кода из записи регистрации, N Холма по своим строкам; full — только принятого (`full11a`).
Реестр и каталоги — в tmp_path; кадр синтетический. Мутанты: подмена числа, смена знака/слов, N Холма = строки, sha из живого модуля, запись в `--check` (A-M15, A-M17, A-M19)."""
from __future__ import annotations

import numpy as np
import pytest

from models_v2.gl3v.common import reestr, stats
from models_v2.gl3v.t4c11a import calc11a as CA, full11a as FU, io11a as IO, ladder11a as LD, reg11a as RG, rep11a as REP, repf11a as REPF, run11a as RUN, walk11a as W11
from models_v2.gl3v.t4c9 import rep9 as R9
from tests.gl3v_t4c9_helpers import no_real_registry_writes  # noqa: F401
from tests.test_gl3v_t4c11a_helpers import synth_frame

pytestmark = pytest.mark.usefixtures("no_real_registry_writes")


@pytest.fixture(autouse=True)
def small_grid(monkeypatch):
    monkeypatch.setattr(W11, "TREES", (10, 20))
    monkeypatch.setattr(LD, "N_PERM", 2)


@pytest.mark.parametrize("hg,a3,p,want", [(False, False, 0.01, None), (True, False, 0.5, "HGN"), (False, True, 0.5, "A3N"), (True, True, 0.099, "A3N"), (True, True, 0.101, "HGN"), (True, True, 0.10, "HGN")])
def test_decide_known_answers(hg, a3, p, want):
    rows = {"HGN": {"pass": hg}, "A3N": {"pass": a3}}
    assert CA.decide(rows, p) == want


def test_decide_mutation_a3n_without_dm_vs_hgn_caught():                         # A3N вместо HGN только при выигрыше по DM p < 0,10
    rows = {"HGN": {"pass": True}, "A3N": {"pass": True}}
    assert CA.decide(rows, 0.5) == "HGN" and CA.decide(rows, 0.01) == "A3N"


@pytest.fixture(scope="module")
def synth():
    return synth_frame(nt=17)


@pytest.fixture
def done(tmp_path, synth, monkeypatch):
    monkeypatch.setattr(W11, "TREES", (10, 20))
    monkeypatch.setattr(LD, "N_PERM", 2)
    path, out = tmp_path / "REESTR.csv", tmp_path / "out"
    out.mkdir()
    RG.register(path, dry=False, out=out)
    u = RUN.run(path, out, fr=synth, pin=False, log=lambda *_: None)
    for ch in LD.CHAINS:
        RUN.run_c2(ch, path, out, fr=synth, n=2, log=lambda *_: None)
    RUN.finish(path, out, log=lambda *_: None)
    return u, path, out


def test_rows_again_matches_runner_and_c2_formula(done):
    u, path, out = done
    rows = REP.rows_again(u)
    assert {k: v["pass"] for k, v in rows.items()} == {k: v["pass"] for k, v in u["rows"].items()}
    for ch in LD.CHAINS:
        c2 = IO.read_c2(ch, out)
        assert c2["p"] == pytest.approx((1 + sum(x <= u["scores"][ch]["m17"] for x in c2["m17_perm"])) / (c2["n"] + 1)) and c2["seeds"] == [1, 2]
    assert CA.c2_value({c: IO.read_c2(c, out) for c in LD.CHAINS}, u["f_name"]) == pytest.approx(float(np.mean(IO.read_c2(u["f_name"] if u["f_name"] in LD.CHAINS else "HGN", out)["d1_perm"])))


def test_rows_again_catches_decision_mutation(done, monkeypatch):
    u, path, out = done
    wrong = {**u, "f_name": "HGN" if u["f_name"] != "HGN" else "A3N"}
    with pytest.raises(RuntimeError):
        REP.rows_again(wrong)


def _outputs(path, out, monkeypatch):
    real = REP.n_cycle
    monkeypatch.setattr(REP, "n_cycle", lambda p=path: real(p))
    return REP.outputs(out)


def test_report_check_roundtrip_detects_substituted_number_and_missing_file(done, monkeypatch, tmp_path):
    u, path, out = done
    o = _outputs(path, out, monkeypatch)
    assert {"C11A_DEV.md", "C11A_R1.csv", "C11A_MECH.csv", "C11A_YEARS.csv", "C11A_TICK.csv", "C11A_SNAPS.csv", "C11A_C2.csv"} == set(o)
    doc = tmp_path / "doc"
    doc.mkdir()
    assert R9.sync(o, False, doc) == [] and R9.sync(o, True, doc) == []
    before = {p.name: p.read_bytes() for p in doc.iterdir()}
    assert R9.sync(o, True, doc) == [] and before == {p.name: p.read_bytes() for p in doc.iterdir()}          # --check ничего не пишет (A-M17)
    md = doc / "C11A_DEV.md"
    txt = md.read_text(encoding="utf-8")
    num = f"{u['scores']['B0']['m17']:.4f}"
    assert num in txt
    md.write_text(txt.replace(num, "0.2999", 1), encoding="utf-8")                        # подмена числа в отчёте
    assert R9.sync(o, True, doc) == ["C11A_DEV.md"]
    (doc / "C11A_R1.csv").unlink()
    assert "C11A_R1.csv" in R9.sync(o, True, doc)
    ro = dict(o)
    ro["C11A_MECH.csv"] = o["C11A_MECH.csv"].replace("A3", "AX", 1)                       # подмена в сгенерированной таблице при нетронутом файле
    assert "C11A_MECH.csv" in R9.sync(ro, True, doc)


def test_report_sha_from_registration_record_not_live_module(done, monkeypatch):
    u, path, out = done
    reg = next(r for r in reestr.read(path) if r["kind"] == "reg")
    monkeypatch.setattr(RG, "code_sha", lambda: "f" * 64)                                # живой модуль «изменился» после счёта (№ 230 а)
    o = _outputs(path, out, monkeypatch)
    head = o["C11A_DEV.md"]
    assert f"code_sha {reg['code_sha'][:12]}" in head and "f" * 12 not in head


def test_holm_n_is_own_rows_not_rows_of_table(done, monkeypatch):
    u, path, out = done
    n = REP.n_cycle(path)
    assert n["N"] == LD.n_comparisons() == 11 and n["всего"] == 14
    rows = REP.rows_again(u)
    t = REP.r1_table(u, rows, n["N"])
    assert np.allclose(t["p_holm_N"].to_numpy(), stats.holm(t["p_dm"].to_numpy(float), 11))     # Холм с m = 11 (по своим строкам), а не m = число строк таблицы
    assert stats.holm(np.array([0.01, 0.02]), 11).tolist() != stats.holm(np.array([0.01, 0.02]), 2).tolist()


def test_report_states_deviations_and_peeked_status(done, monkeypatch):
    u, path, out = done
    md = _outputs(path, out, monkeypatch)["C11A_DEV.md"]
    assert "↺ отступления" in md and "исследовательск" in md and "python3 - <<EOF" in md and "sed -i" in md
    assert "N Холма = 11" in md and ("F ≡ B0" in md or "принят F" in md)


def test_full_not_computed_when_nothing_accepted_and_report_says_so(done, monkeypatch):
    u, path, out = done
    monkeypatch.setattr(IO, "load_unit", lambda o=None: {**u, "f_name": "B0"})
    with pytest.raises(FU.NotAccepted):
        FU.accepted(out)
    with pytest.raises(FU.NotAccepted):
        FU.register(path, out)
    assert not FU.full_path(out).exists() and REPF.series_of(out) is None
    monkeypatch.setattr(REP, "n_cycle", lambda p=path: {"всего": 14, "N": 11})
    txt = REPF.md_of(None, None, None, "", "")
    assert "F ≡ B0" in txt and "не считался" in txt


def test_full_refuses_unknown_chain_and_unregistered(done, monkeypatch):
    u, path, out = done
    monkeypatch.setattr(IO, "load_unit", lambda o=None: {**u, "f_name": "HGNp"})
    with pytest.raises(FU.NotAccepted):
        FU.accepted(out)
    monkeypatch.setattr(IO, "load_unit", lambda o=None: {**u, "f_name": "HGN"})
    assert FU.accepted(out) == "HGN"
    with pytest.raises(FU.NotRegistered):
        FU.guard(path, out)
