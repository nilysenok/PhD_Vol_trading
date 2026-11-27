"""T4-T: статистика и отчёт цикла 1 — Холм (N ≠ числу строк, № 103), t*_N, знак DM, флаг `confirmed` (VERIFY З1),
`--check` не пишет (№ 123), N записи (№ 178). Реальные ряды и таблицы — только чтение."""
import shutil

import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps

from tests.gl3v_t4_helpers import ROOT, caught, mutant, real

FIN, REP, O = real("c1_final"), real("c1_rep"), real("c1_out")
N_PROG = 37290


def _rows():
    p = [1e-7, 1e-6, 0.01, 0.02, 0.2, 0.5, 0.7, 0.9, 1.0]
    t = [5.0, 3.0, 6.0, 2.0, 1.0, 0.5, 0.2, 0.1, 0.0]   # строка 0: p мал, t ≥ t*; 1: p мал, t < t*; 2: p Холма-9 ≥ 0,05, t ≥ t*
    return [dict(h=1, base="H", p1=pp, t_nw=tt) for pp, tt in zip(p, t)]


def _holm_known(F):
    rows = F.holm_rows(_rows(), N_PROG)
    r0 = rows[0]
    assert r0["p_holm9"] == pytest.approx(9e-7, rel=1e-12), "Холм по 9 гипотезам"
    assert r0["p_holm_N"] == pytest.approx(1e-7 * N_PROG, rel=1e-12), "Холм с N программы, не с числом строк (№ 103)"
    assert r0["N"] == N_PROG and r0["t_star_N"] == pytest.approx(4.171218908450031, abs=1e-9)
    assert [r["confirmed"] for r in rows[:3]] == [True, False, False], "confirmed = p Холма-9 < 0,05 И t ≥ t*_N"
    assert rows[2]["p_holm9"] >= 0.05, "третья по малости p: (9 − 2)·0,01 = 0,07"


def test_holm_rows_known_answers():
    _holm_known(FIN)


@pytest.mark.parametrize("tag,old,new", [
    ("n_equals_rows", "stats.holm(p, max(n_prog, len(p)))", "stats.holm(p, len(p))"),
    ("holm9_is_N", "stats.holm(p, 9 if len(p) <= 9 else len(p))", "stats.holm(p, max(n_prog, len(p)))"),
    ("confirmed_or", "bool(a < 0.05 and r[\"t_nw\"] >= ts)", "bool(a < 0.05 or r[\"t_nw\"] >= ts)"),
    ("confirmed_no_tstar", "bool(a < 0.05 and r[\"t_nw\"] >= ts)", "bool(a < 0.05)"),
])
def test_holm_rows_mutants_caught(tag, old, new):
    assert caught(_holm_known, mutant("c1_final", (old, new), tag="holm_" + tag)), tag


def _tstar(F):
    for n in (1000, N_PROG):
        want = (1 - 0.5772156649015329) * sps.norm.ppf(1 - 1 / n) + 0.5772156649015329 * sps.norm.ppf(1 - 1 / (n * np.e))
        assert F.tstar(n) == pytest.approx(want, abs=1e-12)
    assert F.tstar(N_PROG) > F.tstar(1000) > 3.0


def test_tstar_formula_and_mutant():
    _tstar(FIN)
    assert caught(_tstar, mutant("c1_final", ("(1 - EULER) * sps.norm.ppf(1 - 1.0 / n) + EULER", "EULER * sps.norm.ppf(1 - 1.0 / n) + (1 - EULER)"), tag="tstar_swapped"))


# ---------- знак DM и базы (MT4-18) ----------
def _fam(F):
    rng = np.random.default_rng(0)
    d = pd.bdate_range("2018-01-02", periods=400)
    fr = pd.DataFrame([(x, t) for x in d for t in ("A", "B", "C")], columns=["date", "ticker"])
    ly = rng.normal(-8, 0.5, len(fr))
    fr["y"] = np.exp(ly)
    f = ly + 0.03 * rng.normal(size=len(fr))
    ch = {k: ly + 0.5 * rng.normal(size=len(fr)) for k in "HXL"}
    rows = F.family(fr, f, ch, 1)
    assert [r["base"] for r in rows] == ["H", "X", "L"]
    for r in rows:
        assert r["mean_diff"] > 0 and r["t_nw"] > 5 and r["p1"] < 0.001, "F лучше канала: разность потерь канал − F > 0, p1 мал"
    rows_inv = F.family(fr, ch["H"], {"H": f, "X": f, "L": f}, 1)
    assert all(r["mean_diff"] < 0 and r["p1"] > 0.99 for r in rows_inv), "канал лучше F: p1 ≈ 1 (одностороннее «F лучше»)"


def test_family_sign_known_answer_and_swapped_mutant_caught():
    _fam(FIN)
    assert caught(_fam, mutant("c1_final", ("stats.dm(L, k, \"F\", h)", "stats.dm(L, \"F\", k, h)"), tag="dm_swapped"))


# ---------- таблица отчёта: знак и база процентов против сохранённого файла ----------
def _table_matches_file(R):
    t = R.tables(R.n_written())
    saved = pd.read_csv(O.DOC / "C1_TABLE.csv")
    num = t["main"].select_dtypes("number")
    assert np.allclose(saved[num.columns].to_numpy(float), num.to_numpy(float), equal_nan=True)


def test_report_table_sign_and_base_vs_saved_file():
    _table_matches_file(REP)
    swapped = ('dF_vs_H_pct=100 * (d1["F"] / d1["H"] - 1)', 'dF_vs_H_pct=100 * (d1["H"] / d1["F"] - 1)')
    other_base = ("dF_vs_bestML_pct=100 * (d1[\"F\"] / best_ml - 1)", "dF_vs_bestML_pct=100 * (d1[\"F\"] / d1[\"X\"] - 1)")
    assert caught(_table_matches_file, mutant("c1_rep", swapped, tag="pct_swapped"))
    assert caught(_table_matches_file, mutant("c1_rep", other_base, tag="pct_base_x"))


def test_saved_table_internal_consistency():
    m = pd.read_csv(O.DOC / "C1_TABLE.csv")
    assert np.allclose(m["dF_vs_H_pct"], 100 * (m["D1_F"] / m["D1_H"] - 1))
    assert np.allclose(m["dF_vs_bestML_pct"], 100 * (m["D1_F"] / m[["D1_X", "D1_L"]].min(axis=1) - 1))
    assert np.allclose(m["dF_vs_V1c_pct"], 100 * (m["D1_F"] / m["D1_V1c"] - 1))


@pytest.mark.xfail(strict=True, reason="VERIFY_C1 З1: в C1_STATS.csv confirmed = True у строк C h=5/L и C h=22/X, где цепочка пуста (F ≡ B0 = H): "
                                       "H лучше ML-канала — это не улучшение гибрида; колонка вводит в заблуждение")
def test_confirmed_never_true_when_chain_empty():
    st, tab = pd.read_csv(O.DOC / "C1_STATS.csv"), pd.read_csv(O.DOC / "C1_TABLE.csv")
    empty = {(r.scale, r.h) for r in tab.itertuples() if r.chain == "-"}
    bad = [(r.scale, r.h, r.base) for r in st.itertuples() if (r.scale, r.h) in empty and r.confirmed]
    assert not bad, f"confirmed=True при F ≡ B0: {bad}"


# ---------- `--check` не пишет; N записи ----------
def _snap(dirs):
    out = {}
    for d in dirs:
        for p in sorted(d.rglob("*")):
            if p.is_file():
                st = p.stat()
                out[str(p)] = (st.st_size, st.st_mtime_ns)
    return out


def _run_check(R):
    with pytest.raises(SystemExit) as e:
        R.main(["--check"])
    return e.value.code


def test_check_writes_nothing_on_real_files():
    dirs = [O.DOC, O.DATA, ROOT / "docs/otchety/gl3v"]
    before = _snap(dirs)
    assert _run_check(REP) == 0
    assert _snap(dirs) == before, "--check изменил файлы"


def test_check_writing_mutant_is_caught_by_snapshot(tmp_path, monkeypatch):
    for f in O.DOC.glob("C1_*"):
        shutil.copy(f, tmp_path / f.name)
    monkeypatch.setattr(O, "DOC", tmp_path)
    before = _snap([tmp_path])
    assert _run_check(REP) == 0 and _snap([tmp_path]) == before
    leak = mutant("c1_rep", ("        n_w = n_written()", "        n_w = n_written()\n        O.write_text_new('x', O.DOC / 'C1_LEAK.txt')"), tag="check_writes")
    _run_check(leak)
    assert _snap([tmp_path]) != before, "мутант «--check пишет» не заметен снимком"


def test_n_written_single_value_required(tmp_path, monkeypatch, capsys):
    p = tmp_path / "C1_STATS.csv"
    pd.DataFrame({"N": [1, 1, 1]}).to_csv(p, index=False)
    monkeypatch.setattr(O, "DOC", tmp_path)
    assert REP.n_written() == 1
    pd.DataFrame({"N": [1, 2]}).to_csv(p, index=False)
    with pytest.raises(SystemExit):
        REP.n_written()
