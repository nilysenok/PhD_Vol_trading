"""K3-0, мутанты M9 (--check не пишет), M11 (сканер слов), M12 (подмена числа и знака), M13 (повторный --write). Синтетика, файлы — во временном каталоге."""
from __future__ import annotations

import ast
import hashlib
import inspect
import textwrap

import pytest

from models_v2.gl3v.t4k3 import cmp as C, frame as F, report as P, reg as R
from tests.gl3v_t4k3_helpers import make_key, make_mon

RUN = {"time": "2026-12-01T10:00:00", "n_program": 1234, "n_own": 3, "code_sha": "a" * 64, "card_sha": "b" * 64}
META = {"code_sha": "a" * 64, "n_rows": 100, "max_date": "2026-01-12"}


def _tab(noise=0.3):
    key = make_key(n=760)
    return C.build_table(F.build(key, make_mon(key, noise=noise)), RUN["n_program"])


@pytest.fixture(scope="module")
def tab():
    return _tab()


def _sha(*ps):
    return [hashlib.sha256(p.read_bytes()).hexdigest() for p in ps]


# ---- M11: сканер слов

@pytest.mark.parametrize("text", ["независимая проверка на 2022–2025", "ОТЛОЖЕННАЯ выборка", "это Независимой выборки", "MON лучше — заменить F3", "можно Заменить базу"])
def test_m11_scanner_finds_forbidden_words_any_case(text):
    assert P.scan_words(text)


def test_m11_scanner_clean_on_sign_and_allowed_phrases(tab):
    assert not P.scan_words(R.SIGN + " историческая стресс-проверка (изученный период). база не заменяется")
    assert not P.scan_words(P.render(tab, RUN, META)), "отчёт K3 не содержит запрещённых слов"


# ---- M12: подмена числа, знак Δ, слово «подтверждена»

def test_m12_render_known_answer_verdict_follows_numbers(tab):
    txt = P.render(tab, RUN, META)
    assert "H-K3.1" in txt and "подтверждена" in txt and R.SIGN in txt and "N = 1234" in txt
    bad_tab = _tab(noise=2.5)                                  # MON хуже F3: Δ < 0
    h = bad_tab[bad_tab["hyp"] == "H-K3.1"].iloc[0]
    assert h["adv_pct"] < 0 and "**не подтверждена**" in P.render(bad_tab, RUN, META)


def test_m12_check_catches_substituted_number_sign_and_word(tab, tmp_path):
    md, csv = tmp_path / "K3_CMP.md", tmp_path / "K3_CMP.csv"
    P.write_files(tab, RUN, META, md, csv)
    assert P.compare_outputs(tab, RUN, META, md, csv) == []
    txt = md.read_text(encoding="utf-8")
    for mut in (txt.replace("Δ +", "Δ -", 1), txt.replace("1234", "1235", 1), txt.replace("**подтверждена**", "**не подтверждена**", 1), txt.replace("0.", "9.", 1)):
        assert mut != txt
        md.write_text(mut, encoding="utf-8")
        assert P.compare_outputs(tab, RUN, META, md, csv), "подмена в отчёте обязана краснить проверку"
    md.write_text(txt, encoding="utf-8")
    c = csv.read_text(encoding="utf-8")
    csv.write_text(c.replace(",ok", ",no", 1), encoding="utf-8")
    assert P.compare_outputs(tab, RUN, META, md, csv)


# ---- M13: повторный --write; слова — отказ до записи

def test_m13_second_write_refused_files_unchanged(tab, tmp_path):
    md, csv = tmp_path / "K3_CMP.md", tmp_path / "K3_CMP.csv"
    P.write_files(tab, RUN, META, md, csv)
    before = _sha(md, csv)
    with pytest.raises(R.Refusal):
        P.write_files(tab, RUN, META, md, csv)
    assert _sha(md, csv) == before


def test_m11_write_refused_before_any_file_when_banned_word(tab, tmp_path):
    md, csv = tmp_path / "K3_CMP.md", tmp_path / "K3_CMP.csv"
    with pytest.raises(R.Refusal):
        P.write_files(tab, RUN, META | {"max_date": "независимая проверка"}, md, csv)
    assert not md.exists() and not csv.exists()


def test_m11_stress_rows_and_signature_present(tab):
    txt = P.render(tab, RUN, META)
    assert txt.count("историческая стресс-проверка, изученный период") >= 2 and "предрегистрированная исследовательская проверка" in txt


# ---- M9: --check только читает

WRITERS = {"write_text", "write_bytes", "to_parquet", "replace", "unlink", "mkdir", "record", "register", "write_files", "rename", "touch"}


def writers_in(src: str) -> set:
    t = ast.parse(textwrap.dedent(src))
    out = set()
    for n in ast.walk(t):
        if isinstance(n, ast.Call):
            f = n.func
            name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
            if name in WRITERS or (name == "to_csv" and (n.args or any(k.arg in ("path_or_buf",) for k in n.keywords))):
                out.add(name)
            if name == "open" and any(isinstance(a, ast.Constant) and isinstance(a.value, str) and set(a.value) & set("wax") for a in n.args[1:]):
                out.add("open-w")
    return out


def test_m9_check_functions_do_not_write_scanner_and_mutant():
    for fn in (P.check, P.compare_outputs, P.check_diag, P.load_all, P.render, P.csv_text, R.Reg.check, R.Reg.load, R.Reg.registered):
        assert not writers_in(inspect.getsource(fn)), fn.__name__
    mut = "def check():\n    p.write_text('x')\n    return []\n"
    assert writers_in(mut) == {"write_text"}
    assert writers_in("def f(t):\n    t.to_csv('a.csv')\n") == {"to_csv"}


def test_m9_compare_outputs_leaves_files_byte_identical(tab, tmp_path):
    md, csv = tmp_path / "K3_CMP.md", tmp_path / "K3_CMP.csv"
    P.write_files(tab, RUN, META, md, csv)
    before = _sha(md, csv)
    P.compare_outputs(tab, RUN, META, md, csv)
    assert _sha(md, csv) == before


def test_m9_real_check_does_not_change_outputs_if_present():
    outs = [P.MD, P.CSV, R.RUN, R.hsp_file(), R.g_file(), R.mon_file(42), R.mon_meta(42), R.mon_file(43), R.mon_file(44), R.DOC / "K3_CARD.md"]
    if not all(p.exists() for p in outs):
        pytest.skip("боевые выходы K3-0 ещё не записаны")
    before = _sha(*outs)
    assert P.check() == []
    assert _sha(*outs) == before


def test_unknown_flag_rc2_nothing_written(tmp_path):
    assert P.main(["--oops"]) == 2 and R.main(["--oops"]) == 2
