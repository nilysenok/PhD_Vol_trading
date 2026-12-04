"""Лист С, дополнение 04.12 (круг 2): тексты и sha входов. Сканер слова «значим…», Холм m = 3 рядом с сырыми p, `sha_diff` называет изменившийся вход; мутанты — копии `spec_md2` во временном каталоге."""
import re
from pathlib import Path

import pandas as pd
import pytest

from models_v2.gl3v.xgbfix import spec_facts, spec_md2 as M, spec_run
from tests.test_gl3v_xgbfix_spec_cal import load_mutant  # noqa: F401 — тот же загрузчик мутантов

DIR = spec_run.DIR


def tables():
    return spec_run.read_tables()


def test_scan_significant_known_answer():
    assert M.scan_significant("a\nразница значима при p\nb") == ["разница значима при p"]
    assert M.scan_significant("p Холма ≥ 0,05\nбез слов") == []


def test_real_md_have_no_word_significant():
    for n in ("SPEC_SRAVNENIE.md", "KLYUCH_CHISLA.md", "OTCHET.md"):
        p = DIR / n
        assert p.exists(), n
        assert M.scan_significant(p.read_text(encoding="utf-8")) == [], n


def test_holm_note_threshold():
    assert M.holm_note(0.0499) == "p Холма < 0,05" and M.holm_note(0.05) == "p Холма ≥ 0,05" and M.holm_note(0.0936) == "p Холма ≥ 0,05"


def test_mutant_word_significant_at_holm_ge_005_caught(tmp_path):
    """Мутант: при p Холма ≥ 0,05 отметка заменена словом «значимо» — сканер ловит текст, собранный из реальных таблиц."""
    T = tables()
    assert M.scan_significant(M.cal_notes(T)) == []
    Mm = load_mutant(tmp_path, "spec_md2", 'return "p Холма < 0,05" if p_holm < ALPHA else "p Холма ≥ 0,05"', 'return "p Холма < 0,05" if p_holm < ALPHA else "значимо"')
    bad = Mm.scan_significant(Mm.cal_notes(T))
    assert bad, "мутант не пойман: слово «значимо» при p Холма ≥ 0,05 не найдено"


def test_s4_para_holm_next_to_raw_p_h5():
    """Раздел «исходная против текущей»: рядом с сырым p h5 (0,0468) стоит p Холма (0,0936) — оба в csv и в md."""
    P = tables()["S4_PARA"]
    r = P[(P["h"] == 5) & (P["cur_spec"] == "cur") & (P["scope"] == "общие строки") & (P["window"] == "full")].iloc[0]
    assert round(r.p_one, 4) == 0.0468 and round(r.p_holm, 4) == 0.0936
    text = (DIR / "SPEC_SRAVNENIE.md").read_text(encoding="utf-8")
    assert "p Холм (m = 3)" in text and re.search(r"0,0468[^\n]*0,0936", text)


def test_sha_diff_names_changed_input():
    a = pd.DataFrame({"group": ["цели", "params"], "path": ["x/цели.md", "x/params_h1.json"], "sha256": ["a" * 64, "b" * 64]})
    b = a.copy()
    assert spec_facts.sha_diff(a, b) == []
    b.loc[1, "sha256"] = "c" * 64
    got = spec_facts.sha_diff(a, b)
    assert len(got) == 1 and "вход изменился: x/params_h1.json" in got[0] and "x/цели.md" not in got[0]
    assert any("пропал" in s for s in spec_facts.sha_diff(a, b.iloc[:1]))


def test_real_check_names_changed_input_and_writes_nothing(tmp_path, monkeypatch, capsys):
    """`--check` на копии каталога: подмена одной строки VHODY_SHA (как изменение входа) → rc ≠ 0 и сообщение «вход изменился: <путь>»; файлы каталога не меняются."""
    import shutil
    d = tmp_path / "spec"
    shutil.copytree(DIR, d)
    v = pd.read_csv(d / "VHODY_SHA.csv")
    v.loc[0, "sha256"] = "0" * 64
    v.to_csv(d / "VHODY_SHA.csv", index=False)
    before = {p.name: p.read_bytes() for p in d.iterdir()}
    monkeypatch.setattr(spec_run, "DIR", d)
    monkeypatch.setattr(spec_run, "read_tables", lambda dd=d: {p.stem: pd.read_csv(p) for p in dd.glob("*.csv")})
    rc = spec_run.check()
    out = capsys.readouterr().out
    assert rc != 0 and f"вход изменился: {v.loc[0, 'path']}" in out
    assert before == {p.name: p.read_bytes() for p in d.iterdir()}


def test_check_real_green_and_read_only():
    before = {p.name: p.read_bytes() for p in Path(DIR).iterdir() if p.is_file()}
    assert spec_run.check() == 0
    assert before == {p.name: p.read_bytes() for p in Path(DIR).iterdir() if p.is_file()}


@pytest.mark.parametrize("name", ["S6_KAL_RYADY", "S6_KAL_PARA", "S6_KAL_PRAVILO", "S7_BEZ2022", "S_UTECHKI", "S_OTBOR", "S_CELI", "VHODY_SHA"])
def test_new_csv_exist_and_nonempty(name):
    assert len(pd.read_csv(DIR / f"{name}.csv")) > 0
