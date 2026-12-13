"""S-TA-DOC (отчёт, TA-DEC-5), тестировщик: первая строка по разд. 6.5, ответы Ж-269 п. 6, формулировки «лучше / подтверждено» по Δ и p (независимый разбор таблиц),
числа отчёта = таблицы и ключи, `--check` только читает. Боевые файлы только читаются (sha до/после, № 145)."""
import re
import subprocess
import sys
from pathlib import Path

import pytest

from models_v2.s18 import ta_doc as D
from tests import s18_ta_doc_helpers as H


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


def line_with(txt: str, key: str) -> str:
    ls = [x for x in txt.split("\n") if key in x]
    assert ls, "нет строки с «%s»" % key
    return ls[0]


def test_real_state_is_ta_dec_5_answer_no():
    j = H.load(H.CKPT)["S.TA.eval"]
    assert (j["decision"], j["answer"]) == ("TA-DEC-5", "нет")
    d = H.dec(H.REP)
    assert d.at["TA-DEC", "value"] == "TA-DEC-5" and d.at["ответ Ж-269", "value"] == "нет"
    assert H.delta(H.REP, "S-RCK") > 0                           # H-TA1 не выполнена: исход действительно пятый


def test_first_line_is_mark_exactly():
    assert real_text().split("\n")[0].lstrip("# ").strip() == H.MARK


def test_mark_phrase_not_repeated_as_confirmation_elsewhere():
    low = real_text().split("\n", 1)[1].lower()
    for w in ("эквивалент", "независимое подтверждение", "полезен"):
        assert w not in low, w


def test_answer_one_is_first_line_of_amd_report():
    core = re.sub(r"^\W*(ответ:\s*)?", "", H.amd_first_line(H.REP).replace("**", ""), flags=re.I).strip()
    assert len(core) > 40
    ln = line_with(real_text(), "что подавляло эффект в прежней К2")
    assert core.replace("**", "") in ln.replace("**", ""), (core, ln)


def test_answer_two_is_no_with_code_and_deltas():
    ln = line_with(real_text(), "даёт ли новая скорость обновления доверия")
    assert re.search(r"дополнительную точность относительно сильных гибридов\W*\s*нет — TA-DEC-5", ln), ln
    assert "да —" not in ln and "TA-DEC-1" not in ln
    toks = H.tokens(ln)
    for b in ("S-RCK",) + H.SHOWN:
        assert any(H.matches(t, [H.delta(H.REP, b)]) for t in toks), (b, toks)
    assert all(b in ln for b in ("S-RCK", "S-RCD", "X1", "W5-G"))


def test_answers_follow_first_line_in_order():
    ls = [x for x in real_text().split("\n") if x.strip()]
    i1 = [i for i, x in enumerate(ls) if "что подавляло эффект" in x][0]
    i2 = [i for i, x in enumerate(ls) if "даёт ли новая скорость" in x][0]
    assert 1 <= i1 < i2 <= 6, (i1, i2)


@pytest.mark.parametrize("base", H.FAM)
def test_verdict_wording_per_base_matches_delta_and_p(base):
    want, conf = H.expected_phrase(H.REP, base)
    txt = real_text()
    assert want in txt, want
    forms = ("численно не лучше %s; не подтверждено" % base, "численно лучше %s; не подтверждено" % base, "лучше %s; подтверждено" % base)
    assert [f for f in forms if f in txt] == [want], [f for f in forms if f in txt]
    assert conf == (want == forms[2])


def test_every_luchshe_matches_sign_of_delta_in_table():
    for m in re.finditer(r"(численно\s+)?(не\s+)?лучше\s+(S-RCK|S-TAC|S-TAX|S-TAP|S-RCD|X1|W5-G|K1|K2|K3)\b", real_text()):
        better = not m.group(2)
        assert (H.delta(H.REP, m.group(3)) < 0) == better, m.group(0)


def test_podtverzhdeno_only_when_p_holm_and_spa_below_005():
    txt = real_text()
    n_yes = len(re.findall(r"лучше\s+[\w-]+;\s+подтверждено", txt))
    n_exp = sum(H.expected_phrase(H.REP, b)[1] for b in H.FAM)
    assert n_yes == n_exp == 0, (n_yes, n_exp)
    assert "не подтверждено" in txt


def test_qlike_of_all_series_and_n_from_tables_present():
    t = H.table(H.REP, "S_TA_TABLE.csv")
    toks = H.tokens(real_text())
    for q in t[t["role"] == "main"]["qlike"].tolist():                 # 11 рядов первой таблицы разд. 6.7
        assert any(H.matches(x, [q]) for x in toks if len(x.split(",")[-1].split(".")[-1]) >= 4), q
    r = H.load(H.CKPT)["S.TA.registered"]
    for v in (str(r["n"]), str(r["n_wide"])):
        assert v in real_text(), v


def test_every_decimal_in_report_comes_from_tables_or_keys(cp):
    rep, ck = cp
    ref = H.reference(rep, ck)
    toks = H.tokens((rep / H.REPORT).read_text(encoding="utf-8"))
    assert len(toks) > 30, "в отчёте мало чисел"
    bad = [t for t in toks if not H.matches(t, ref)]
    assert bad == [], bad


def test_report_equals_rebuild(cp):
    rep, ck = cp
    assert (rep / H.REPORT).read_text(encoding="utf-8") == D.current(rep, ck)


def test_real_copy_is_clean(cp):
    rep, ck = cp
    assert D.check(rep, ck) == []


def test_check_reads_only_on_copy(cp, monkeypatch):
    rep, ck = cp
    h0 = (H.sha_all(rep), H.sha_file(ck))

    def no_write(*a, **k):
        raise AssertionError("запись в режиме --check (TA-M10)")
    monkeypatch.setattr(Path, "write_text", no_write)
    monkeypatch.setattr(Path, "write_bytes", no_write)
    assert D.check(rep, ck) == []
    monkeypatch.undo()
    assert (H.sha_all(rep), H.sha_file(ck)) == h0


def test_cli_check_real_ok_and_changes_nothing():
    h0 = (H.sha_all(H.REP), H.sha_file(H.CKPT))
    r = subprocess.run([sys.executable, "-W", "ignore", "-m", "models_v2.s18.ta_doc", "--check"], cwd=H.ROOT, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0 and "ok" in r.stdout.lower(), r.stdout + r.stderr
    assert (H.sha_all(H.REP), H.sha_file(H.CKPT)) == h0
