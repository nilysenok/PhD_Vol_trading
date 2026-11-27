"""Р2-T4F (п. 5–6): отчёт цикла 1 не вставляет sha ТЕКУЩЕГО кода и карточки (только записанные в реестре при регистрации);
`--check` сверяет и нечисловые столбцы, числа — с допуском 1e-12. Реальные ряды и таблицы — только чтение; запись — в tmp."""
import shutil

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import reestr
from tests.gl3v_t4_helpers import caught, mutant, real

REP, O = real("c1_rep"), real("c1_out")


@pytest.fixture(scope="module")
def tabs():
    return REP.tables(REP.n_written())


# ---------- п. 5: sha в тексте отчёта ----------
def _md_ignores_current_sha(R, t, mp):
    base = R.md(t)
    mp.setattr(O, "code_sha", lambda: "f" * 64)
    mp.setattr(O, "card_sha", lambda: "e" * 64)
    assert R.md(t) == base, "текст отчёта зависит от sha текущего кода/карточки"
    assert O.registered_code_sha() in base and O.registered_card_sha() in base


def test_report_text_independent_of_current_code_and_card_sha(tabs, monkeypatch):
    _md_ignores_current_sha(REP, tabs, monkeypatch)


def test_report_sha_mutants_caught(tabs, monkeypatch):
    for tag, old, new in (("code", "O.registered_code_sha()", "O.code_sha()[:16]"), ("card", "O.registered_card_sha()", "O.card_sha()[:8]")):
        m = mutant("c1_rep", (old, new), tag="md_current_" + tag)
        with monkeypatch.context() as mp:
            assert caught(_md_ignores_current_sha, m, tabs, mp), tag


def test_registered_sha_known_answer(monkeypatch):
    rows = [dict(kind="reg", team="T4", cycle="C1", code_sha="ab" * 32, note="role=select;card=1234abcd;scale=O"),
            dict(kind="reg", team="T4", cycle="C1", code_sha="ab" * 32, note="role=abl;card=1234abcd;scale=C"),
            dict(kind="res", team="T4", cycle="C1", code_sha="00" * 32, note=""),
            dict(kind="reg", team="T1", cycle="C1", code_sha="cd" * 32, note="card=ffffffff")]
    monkeypatch.setattr(reestr, "read", lambda path=None: rows)
    assert O.registered_code_sha() == "ab" * 8 and O.registered_card_sha() == "1234abcd"
    monkeypatch.setattr(reestr, "read", lambda path=None: [])
    with pytest.raises(SystemExit):
        O.registered_code_sha()


# ---------- п. 6: допуск и нечисловые столбцы ----------
def _frame():
    return pd.DataFrame({"scale": ["O", "C"], "h": [1, 5], "d1": [0.123456789012345, 0.5], "confirmed": [True, False], "accepted": [False, True],
                         "chain": ["-", "P1+D1"]})


def _same_known(R):
    a = _frame()
    assert R.same_table(a, a.copy())
    b = a.copy()
    b["d1"] += 1e-14
    assert R.same_table(a, b), "расхождение 1e-14 ≤ допуска 1e-12 принято"
    b["d1"] = a["d1"] + 1e-9
    assert not R.same_table(a, b), "расхождение 1e-9 > допуска 1e-12 обязано ловиться"
    for c, v in (("confirmed", False), ("accepted", False), ("chain", "P1"), ("scale", "C")):
        b = a.copy()
        b.loc[0 if c != "accepted" else 1, c] = v
        assert not R.same_table(a, b), f"нечисловой столбец {c} не сверен"
    c = a.copy()
    c["d1"] = a["d1"].astype(float).replace(0.5, np.nan)
    assert not R.same_table(a, c), "NaN вместо числа"
    assert R.same_table(c, c.copy()), "NaN на тех же местах — равны"
    assert not R.same_table(a, a.iloc[:1]) and not R.same_table(a, a.rename(columns={"d1": "d2"}))


def test_same_table_tolerance_and_non_numeric_columns():
    _same_known(REP)


@pytest.mark.parametrize("tag,old,new", [
    ("tol_1e7", "TOL = 1e-12", "TOL = 1e-7"),
    ("numeric_only", "elif not (a.astype(str).to_numpy() == b.astype(str).to_numpy()).all():\n            return False", "elif False:\n            return False"),
])
def test_same_table_mutants_caught(tag, old, new):
    assert caught(_same_known, mutant("c1_rep", (old, new), tag=tag)), tag


def _check_flip(R, tmp_path, mp, fname, edit):
    for f in O.DOC.glob("C1_*"):
        shutil.copy(f, tmp_path / f.name)
    mp.setattr(O, "DOC", tmp_path)
    with pytest.raises(SystemExit) as e:
        R.main(["--check"])
    assert e.value.code == 0, "копия честных файлов должна проходить"
    p = tmp_path / fname
    df = pd.read_csv(p)
    edit(df)
    df.to_csv(p, index=False)
    with pytest.raises(SystemExit) as e:
        R.main(["--check"])
    assert e.value.code == 1, f"{fname}: подмена не поймана"


def test_check_catches_flipped_confirmed_and_accepted_in_saved_tables(tmp_path, monkeypatch):
    def flip_confirmed(df):
        i = df.index[df["confirmed"].astype(bool)][0]
        df.loc[i, "confirmed"] = False

    def flip_accepted(df):
        df.loc[0, "accepted"] = not bool(df.loc[0, "accepted"])
    for name, fname, edit in (("a", "C1_STATS.csv", flip_confirmed), ("b", "C1_R1.csv", flip_accepted)):
        d = tmp_path / name
        d.mkdir()
        with monkeypatch.context() as mp:
            _check_flip(REP, d, mp, fname, edit)


def test_check_catches_number_shifted_by_1e9(tmp_path, monkeypatch):
    def shift(df):
        df.loc[0, "D1_F"] += 1e-9
    with monkeypatch.context() as mp:
        _check_flip(REP, tmp_path, mp, "C1_TABLE.csv", shift)
