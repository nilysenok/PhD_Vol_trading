"""S-AM-DOC (отчёт К2, AM-DEC-0), тестировщик: структура, первые две строки (разд. 6.5, Ж-268 п. 5), числа отчёта = таблицы и ключи (независимый разбор),
ответ «нет», `--check` только читает. Боевые файлы только читаются (sha до/после)."""
import re
import subprocess
import sys
from pathlib import Path

import pytest

from models_v2.s18 import am_doc as D
from tests import s18_am_doc_helpers as H


@pytest.fixture(scope="module", autouse=True)
def battle_untouched():
    before = (H.sha_all(H.REP), H.sha_file(H.CKPT))
    yield
    assert (H.sha_all(H.REP), H.sha_file(H.CKPT)) == before, "боевые файлы изменены тестами (№ 145)"


@pytest.fixture
def cp(tmp_path):
    return H.clone(tmp_path)


def real_text() -> str:
    return (H.REP / H.REPORT).read_text(encoding="utf-8")


def test_real_state_is_dec0_and_not_admitted():
    j = H.load(H.CKPT)
    assert j["S.AM.SYN"]["admitted"] is False and j["S.AM.SYN"]["a"] is False
    assert j["S.AM.eval"]["decision"] == "AM-DEC-0" and j["S.AM.eval"]["answer"] == "нет"
    dec = (H.REP / "S_AM_DEC.csv").read_text(encoding="utf-8")
    assert "AM-DEC-0" in dec and "нет" in dec


def test_first_line_is_mark_exactly():
    first = real_text().split("\n")[0]
    assert first.lstrip("# ").strip() == H.MARK


def test_second_line_per_6_5_and_zh268_p5():
    lines = real_text().split("\n")
    sec = lines[1].lstrip("# ").strip()
    pre = "помогла ли именно скорость памяти, а не дополнительная калибровка: нет — AM-DEC-0"
    assert sec.startswith(pre), sec
    assert "да" not in sec.replace("дополнительная", "").split("—")[0].split(":")[1]
    share = H.load(H.CKPT)["S.AM.SYN"]["a_vals"]["share"]
    cands = {"%.4f" % share, ("%.4f" % share).replace(".", ",")}
    assert any(c in sec for c in cands), (sec, cands)
    assert "(а)" in sec and "не пройден" in sec


def test_report_equals_rebuild(cp):
    rep, ck = cp
    assert (rep / H.REPORT).read_text(encoding="utf-8") == D.current(rep, ck)


def test_real_copy_is_clean(cp):
    rep, ck = cp
    assert D.check(rep, ck) == []


def test_every_decimal_in_report_comes_from_tables_or_keys(cp):
    rep, ck = cp
    ref = H.reference(rep, ck)
    toks = H.tokens((rep / H.REPORT).read_text(encoding="utf-8"))
    assert len(toks) > 30, "в отчёте мало чисел"
    bad = [t for t in toks if not H.matches(t, ref)]
    assert bad == [], bad


def test_key_numbers_of_syn_csv_are_in_report(cp):
    rep, ck = cp
    txt = H.strip_noise((rep / H.REPORT).read_text(encoding="utf-8")).replace(",", ".")
    j = H.load(ck)["S.AM.SYN"]
    want = [j["a_vals"]["share"], j["a_vals"]["d_amt"], j["a_vals"]["d_amp"], j["Q_or"]] + list(j["g_s"].values())
    got = {float(t.replace("−", "-")) for t in H.tokens(txt)}
    miss = [w for w in want if not any(abs(round(w, 4) - g) < 1e-9 or abs(round(w * 100, 4) - g) < 1e-9 or abs(round(w, 3) - g) < 1e-9 for g in got)]
    assert miss == [], miss


def test_registry_section_numbers_from_key(cp):
    rep, ck = cp
    txt = (rep / H.REPORT).read_text(encoding="utf-8")
    r = H.load(ck)["S.AM.registered"]
    for v in (str(r["n"]), str(r["n_wide"]), r["registered_at"], "97d6fff21834f09e"):
        assert v in txt, v
    assert r["n"] == r["n_base"] and r["n_wide"] == r["n_wide_base"] and r["rows"] == 4


def test_sections_present_in_order(cp):
    rep, ck = cp
    heads = [h for h, _ in H.sections((rep / H.REPORT).read_text(encoding="utf-8"))]
    keys = ["допуск", "диагностик", "независим", "не делалось", "оборот", "реестр", "отступлен", "решени"]
    pos = []
    for k in keys:
        i = [n for n, h in enumerate(heads) if k in h]
        assert i, "нет раздела «%s»: %s" % (k, heads)
        pos.append(i[0])
    assert pos == sorted(pos), (keys, pos)


def test_not_done_section_says_real_qlike_not_computed(cp):
    rep, ck = cp
    sec = [p for h, p in H.sections((rep / H.REPORT).read_text(encoding="utf-8")) if "не делалось" in h][0].lower()
    assert "не считал" in sec and "qlike" in sec
    for w in ("s-rck", "s-rcd", "x1", "w5-g", "k1"):
        assert w in sec, w
    assert not re.search(r"(?<!не )(?<!не\s)\bреальная qlike (посчитана|считалась|получена)", sec)


def test_verification_section_has_four_findings_and_caveats(cp):
    rep, ck = cp
    sec = [p for h, p in H.sections((rep / H.REPORT).read_text(encoding="utf-8")) if "независим" in h][0]
    assert "S_AM_SYN_VERIFY.md" in sec and "годен с оговорками" in sec
    assert "неотличим" in sec and "мощност" in sec


def test_decision_section_is_class_a_one_line(cp):
    rep, ck = cp
    sec = [p for h, p in H.sections((rep / H.REPORT).read_text(encoding="utf-8")) if "решени" in h][-1]
    assert "AM-DEC-0" in sec and "владельц" in sec


def test_parameters_word_not_used_positively(cp):
    rep, ck = cp
    for line in (rep / H.REPORT).read_text(encoding="utf-8").split("\n"):
        if "восстановлен" in line.lower():
            assert re.search(r"не |запрещ|«восстановлен|нельзя", line.lower()), line


def test_check_reads_only_on_copy(cp, monkeypatch):
    rep, ck = cp
    h0 = (H.sha_all(rep), H.sha_file(ck))

    def no_write(*a, **k):
        raise AssertionError("запись в режиме --check (AM-M8)")
    monkeypatch.setattr(Path, "write_text", no_write)
    monkeypatch.setattr(Path, "write_bytes", no_write)
    assert D.check(rep, ck) == []
    monkeypatch.undo()
    assert (H.sha_all(rep), H.sha_file(ck)) == h0


def test_cli_check_real_ok_and_changes_nothing():
    h0 = (H.sha_all(H.REP), H.sha_file(H.CKPT))
    r = subprocess.run([sys.executable, "-W", "ignore", "-m", "models_v2.s18.am_doc", "--check"], cwd=H.ROOT, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0 and "ok" in r.stdout.lower(), r.stdout + r.stderr
    assert (H.sha_all(H.REP), H.sha_file(H.CKPT)) == h0
