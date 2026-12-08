"""Тесты листа ЗК-Л3: приложение `PRILOZHENIE.md` — десять частей, числа = csv (независимая сверка `st44_check`, мутанты пойманы), счёт попыток по кругам (сумма 1876, круга 12 нет, сноска),
умолчания У1–У14 со статусом после X-032 (статус берётся из текста блока), побитная повторяемость, ширина таблиц, источники данных."""
from __future__ import annotations

import re

import pytest
import test_gl3v_xgbtik_st44_helpers as H

from models_v2.gl3v.xgbtik import st44_check as CK, st44_popytki as PO, st44_run as RUN, st44_umol as UM
from models_v2.gl3v.xgbtik.consts import ROOT
from models_v2.gl3v.xgbtik.st40_tabl import too_wide
from models_v2.gl3v.xgbtik.st44_part import TITLES

PKG = ROOT / "models_v2/gl3v/xgbtik"


def test_prilozhenie_has_all_ten_parts_in_order():
    t = H.text()
    assert len(TITLES) == 10
    pos = [t.index(f"\n## {i}. {title}\n") for i, title in enumerate(TITLES, 1)]
    assert pos == sorted(pos) and len(set(pos)) == 10
    assert len(re.findall(r"^## \d+\. ", t, re.M)) == 10
    for k in ("«K14, опора без деревьев, версия»", "Тест Дибольда — Мариано", "Даты запрета поправки по выходным", "Умолчания У1–У14", "Счёт попыток по кругам 1–11"):
        assert k in t, k


def test_header_has_status_and_sha256_of_sources():
    t = H.text()
    head = t[:t.index("\n## 1.")]
    assert "Статус: разработка" in head and "потолок" in head and "1876 открытых пар" in head and "данные после 27.02.2026 не читались" in head
    assert CK.sources_ok(head, H.DOC) == []


def test_numbers_of_the_appendix_equal_sources():
    assert CK.numbers(H.text(), H.DOC) == []
    assert len(CK.numbers("", H.DOC)) > 250


def test_mutant_number_in_text_differs_from_csv_is_caught():
    t = H.text()
    i = t.index("## 3. По годам")
    assert CK.numbers(t[:i] + t[i:].replace("-14,3", "-14,4", 1), H.DOC)
    for pat, repl in ((r"(AFLT\s+)0,3735", r"\g<1>0,3736"), (r"(2018-04-28\s+суббота\s+)17", r"\g<1>16"), (r"(\n11\s+)704(\s+1876)", r"\g<1>703\g<2>")):
        m = re.sub(pat, repl, t, count=1)
        assert m != t, pat
        assert CK.numbers(m, H.DOC), pat


def test_mutant_source_csv_changed_builder_follows_and_old_check_catches(tmp_path):
    """Число в csv правят — сборка идёт за файлом; сверка текста с прежним csv находит расхождение."""
    doc = H.copy_doc(tmp_path)
    H.edit(doc.path("godam"), "1;2017;4284;0.224727", "1;2017;4284;0.224728")
    new = RUN.build(doc)[H.MD]
    assert new != H.text() and "0,2247" in new
    H.edit(doc.path("tikery"), "1;AFLT;0.373462", "1;AFLT;0.383462")
    new = RUN.build(doc)[H.MD]
    assert CK.numbers(new, H.DOC) and CK.numbers(new, doc) == []


def test_files_are_bitwise_reproducible():
    assert RUN.check(H.built()) == 0
    assert set(H.built()) == {"PRILOZHENIE.md", "UMOLCHANIYA_U1_U14.md", "POPYTKI_PO_KRUGAM.md", "POPYTKI_PO_KRUGAM.csv"}


def test_check_reports_a_changed_file():
    out = dict(H.built())
    out[H.MD] = out[H.MD].replace("1876", "1877", 1)
    assert RUN.check(out) == 1


def test_tables_not_wider_than_60():
    for name, text in H.built().items():
        if name.endswith(".md"):
            assert too_wide(text) == [], name


def test_wide_block_stops_the_build(monkeypatch):
    monkeypatch.setattr(RUN, "pop_md", lambda doc: "```\n" + "x" * 61 + "\n```\n")
    with pytest.raises(ValueError, match="шире 60"):
        RUN.build(H.DOC)


# --- счёт попыток по кругам ---
def test_attempts_by_rounds_sum_to_1876_and_round_12_is_not_there():
    rs = PO.rounds(H.DOC)
    assert [r[0] for r in rs] == list(range(1, 12))
    assert sum(r[1] for r in rs) == 1876 == rs[-1][2] == len(H.DOC.rows("popytki"))
    assert [r[1] for r in rs] == [165, 211, 16, 34, 34, 66, 244, 88, 105, 209, 704]
    assert all(rs[i][2] == sum(x[1] for x in rs[:i + 1]) for i in range(11))
    t = H.text()
    assert "всего     1876   1876" in t and "круга 12 в нём нет" in t and "6 строк" in t and "стоят с номером 12 в поле `krug`" in t
    assert PO.WHAT.keys() == set(range(1, 12))


def test_mutant_extra_or_missing_attempt_breaks_the_gate(tmp_path):
    doc = H.copy_doc(tmp_path)
    p = doc.path("popytki")
    lines = p.read_text(encoding="utf-8").splitlines()
    p.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    assert sum(r[1] for r in PO.rounds(doc)) == 1875 != 1876  # пропущенная попытка: сумма не 1876
    p.write_text("\n".join(lines + [lines[-1].replace("1876;11;", "1877;12;", 1)]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="круги"):
        PO.rounds(doc)  # круг 12 в POPYTKI — не допускается
    p.write_text("\n".join(lines[:5] + lines[6:]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="не подряд"):
        PO.rounds(doc)


def test_prosmotry_round_12_rows_are_the_dec_2025_record():
    p = PO.prosmotry_12(H.DOC)
    assert len(p) == 6 and all("17 / 85 / 374" in r["primechanie"] for r in p)


# --- умолчания ---
def test_defaults_u1_u14_status_after_x032_and_verbatim_texts():
    rec = {r[0]: r for r in UM.records(H.DOC)}
    assert sorted(rec) == list(range(1, 15))
    own = {k for k, r in rec.items() if r[4].startswith("принято владельцем")}
    assert own == {1, 12, 14} and {k for k, r in rec.items() if r[4].startswith("оставлено как есть")} == {13}
    assert {k for k, r in rec.items() if r[4] == "техническое"} == set(range(2, 12))
    by_rec = {k: r[2] for k, r in rec.items()}
    assert by_rec == {**{k: "X-026" for k in range(1, 8)}, **{k: "X-027" for k in range(8, 12)}, 12: "X-028", 13: "X-029", 14: "X-030"}
    z = H.DOC.text("zhurnal").splitlines()
    for k, text, sec, line, _ in rec.values():
        assert f"У{k}" in z[line - 1], (k, line)
    u11 = " ".join(H.DOC.text("umol11").split())
    for k in range(1, 14):
        assert " ".join(rec[k][1].split()) in u11, k
    assert rec[14][1].startswith("у выбранной опоры коэффициенты наклона общие") and rec[14][1] in H.DOC.text("zhurnal")
    t = H.text()
    assert t.count("Запись журнала:") == 14 and "## 8. Умолчания У1–У14" in t


def test_mutant_status_follows_owner_text_not_a_constant(tmp_path):
    doc = H.copy_doc(tmp_path)
    H.edit(doc.path("blok"), "(У12, У14, У1)", "(У12, У14)")
    assert UM.status(doc)[1] == UM.TECH and UM.status(H.DOC)[1] == UM.OWNER
    H.edit(doc.path("blok"), "Правила У13 оставить как есть", "Правила У5 оставить как есть")
    assert UM.status(doc)[13] == UM.TECH and UM.status(doc)[5] == UM.ASIS
    H.edit(doc.path("blok"), "Правила У5", "Правило")
    with pytest.raises(ValueError, match="не нашлись"):
        UM.decisions(doc)


def test_missing_u14_in_journal_is_an_error(tmp_path):
    doc = H.copy_doc(tmp_path)
    H.edit(doc.path("zhurnal"), "- Умолчание У14 (без владельца):", "- Умолчание У15 (без владельца):")
    with pytest.raises(ValueError, match="У14"):
        UM.texts(doc)


# --- запреты ---
def test_builders_read_only_csv_and_texts_no_forbidden_sources():
    for p in sorted(PKG.glob("st44_*.py")):
        code = p.read_text(encoding="utf-8")
        assert not re.search(r"data/fwd|dre_fwd|test_locked|\.env\b|read_parquet|requests|urllib|socket", code), p.name
        assert len(code.splitlines()) <= 200, p.name
        if not p.name.startswith("st44_check"):
            assert not re.search(r"T28|T12_28|lxc62|gv100|gv25", code), p.name
