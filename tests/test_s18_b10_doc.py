"""S-B10-EVAL-2 (Ж-260, Ж-261; E2.G3), тестировщик: отчёт `S_B10_REPORT.md` (`b10_doc`) и таблица решений. Читаются настоящие таблицы `S_B10_*.csv` и ключ CHECKPOINT (только чтение); мутации — в tmp-копии.
Мутации разд. 10.6: подменённое число в отчёте; число, вписанное в генератор вручную (№ 151). Ж-261: в отчёте и `S_B10_DEC.csv` нет утверждений о надёжном восстановлении параметров («восстановлен», «надёжно оцен», «идентифицирован» без отрицания);
раскрытие красного M.G4 — первым разделом; контрасты S-B10C/S-RCK, S-B10/S-B10C, S-B10/S-B10S, S-B10/S-B10F, S-B10 против K2 и K3; первая таблица — абсолютная QLIKE в заданном порядке; формулировки разд. 8.6."""
import ast
import re
import shutil
from pathlib import Path

import pandas as pd
import pytest

from models_v2.s18 import b10_doc as D
from models_v2.s18 import b10_eval as E

REP = E.REP
NEGATION = re.compile(r"(\bне\b|\bнет\b|\bбез\b|\bни\b)[^.;\n]{0,60}$", re.I)
CLAIMS = re.compile(r"восстановлен|надёжно оцен|идентифицирован", re.I)


def claims(text: str) -> list:
    """утверждения о надёжном восстановлении параметров без отрицания в предшествующих 60 знаках предложения"""
    return [text[max(0, m.start() - 70): m.end() + 20] for m in CLAIMS.finditer(text) if not NEGATION.search(text[max(0, m.start() - 70): m.start()])]


@pytest.fixture(scope="module")
def real():
    return (REP / "S_B10_REPORT.md").read_text(encoding="utf-8")


@pytest.fixture
def rep(tmp_path):
    r = tmp_path / "rep"
    r.mkdir()
    for p in REP.glob("S_B10_*.csv"):
        shutil.copyfile(p, r / p.name)
    shutil.copyfile(REP / "S_B10_REPORT.md", r / "S_B10_REPORT.md")
    return r


def test_real_report_passes_check_and_is_rebuilt_from_tables(rep, real):
    assert D.check(rep, E.CKPT) == []
    assert (rep / "S_B10_REPORT.md").read_text(encoding="utf-8") == D.current(rep, E.CKPT) == real
    assert real.startswith("# " + E.MARK + "\n") and "t⁺ 2018-01-04…2026-11-10, n = 2198" in real


def test_report_and_dec_have_no_claims_of_reliable_parameter_recovery(real):
    assert claims(real) == [] and claims((REP / "S_B10_DEC.csv").read_text(encoding="utf-8")) == []
    for csv in REP.glob("S_B10_*.csv"):
        assert claims(csv.read_text(encoding="utf-8")) == [], csv.name
    assert "эквивалент" not in real.lower() and "эквивалент" not in (REP / "S_B10_DEC.csv").read_text(encoding="utf-8").lower()
    assert "идентифицируемость не подтверждена" in real                      # формулировка с отрицанием — допустима и присутствует


def test_claims_detector_known_answers_and_mutants(rep):
    assert claims("параметры b надёжно оценены") and claims("параметры восстановлены по данным") and claims("параметры идентифицированы")
    assert claims("Параметры восстановлены; идентифицируемость не подтверждена") != []                      # отрицание в другом предложении не спасает
    assert claims("параметры не восстановлены и не идентифицированы") == []
    for phrase in ("Параметры восстановлены надёжно.", "Параметры b надёжно оценены.", "Параметры идентифицированы."):    # мутация отчёта: слово подложено — ловит и `check`
        p = rep / "S_B10_REPORT.md"
        orig = p.read_text(encoding="utf-8")
        p.write_text(orig.replace("## 9. Параметры (описательно)\n", "## 9. Параметры (описательно)\n\n" + phrase + "\n", 1), encoding="utf-8")
        assert claims(p.read_text(encoding="utf-8")) and any("параметры названы" in b or "отчёт ≠ пересборке" in b for b in D.check(rep, E.CKPT)), phrase
        p.write_text(orig, encoding="utf-8")
    dec = (rep / "S_B10_DEC.csv").read_text(encoding="utf-8")
    assert claims(dec + "\nX,Параметры восстановлены,1,2,True,x\n")


def test_m_g4_disclosed_first_with_word_peredacha_and_marks_on_parameters(real):
    sec1, sec2 = real.find("## 1. Раскрытия"), real.find("## 2. ")
    head = real[sec1:sec2]
    assert 0 < sec1 < sec2 and "M.G4" in head and "КРАСНЫЙ" in head and "передача" in head and real.find("M.G4") < sec2
    assert real.count("M.G4 красный: идентифицируемость не подтверждена") >= 3
    assert sec1 < 800                                                                 # раскрытие — сразу после шапки


def test_mut_m_g4_disclosure_missing_or_not_first_caught(rep):
    p = rep / "S_B10_REPORT.md"
    orig = p.read_text(encoding="utf-8")
    p.write_text(orig.replace("КРАСНЫЙ", "красный").replace("передача", "итог"), encoding="utf-8")
    assert any("M.G4" in b or "передача" in b for b in D.check(rep, E.CKPT))
    s1, s2 = orig.find("## 1. Раскрытия"), orig.find("## 2. ")
    swapped = orig[:s1] + orig[s2:orig.find("## 3. ")] + orig[s1:s2] + orig[orig.find("## 3. "):]
    p.write_text(swapped, encoding="utf-8")
    assert any("порядок разделов" in b or "M.G4 раскрыт не первым" in b for b in D.check(rep, E.CKPT))


def test_report_contains_required_contrasts_and_first_table_order(real):
    for lab in ("S-B10 к S-RCK", "S-B10 к S-B10C", "S-B10 к S-B10P", "S-B10 к S-B10S", "S-B10 к S-B10F", "S-B10 к K2 (XGBoost)", "S-B10 к K3 (LightGBM)", "S-B10 к S-RCD"):
        assert "| %s |" % lab in real, lab
    sec8 = real[real.find("## 8. "): real.find("## 9. ")]
    for lab in ("согласование истории доверия", "совместное обучение сверх согласования", "одновременность против последовательности", "эффект R", "только π"):
        assert "| %s |" % lab in sec8, lab
    order = [real.find("| %s |" % s, real.find("### 2.1")) for s in ("X1", "W5-G", "S-RCK", "S-RCD", "S-B10", "S-B10P", "S-B10F", "S-B10C", "S-B10S", "K2", "K3")]
    assert min(order) > 0 and order == sorted(order)
    head = real[real.find("### 2.1"): real.find("### 2.2")]
    assert "Δ к S-RCK" in head and "Δ к S-RCD" in head and "первая t⁺" in head and "QLIKE" in head and head.count("2018-01-04") >= 11 and head.count("2198") >= 11


def test_mut_first_table_row_swapped_or_missing_caught(rep):
    p = rep / "S_B10_REPORT.md"
    orig = p.read_text(encoding="utf-8")
    lines = orig.split("\n")
    i = next(k for k, l in enumerate(lines) if l.startswith("| X1 |"))
    lines[i], lines[i + 1] = lines[i + 1], lines[i]
    p.write_text("\n".join(lines), encoding="utf-8")
    assert any("порядок рядов" in b or "≠ пересборке" in b for b in D.check(rep, E.CKPT))
    p.write_text(orig.replace("| S-B10C |", "| S-B10Z |", 1), encoding="utf-8")
    assert D.check(rep, E.CKPT)


def test_mut_substituted_number_in_report_caught(rep):
    p = rep / "S_B10_REPORT.md"
    orig = p.read_text(encoding="utf-8")
    d = pd.read_csv(rep / "S_B10_TABLE.csv", comment="#").set_index("series")
    q = "%.6f" % d.loc["S-B10", "qlike"]
    assert q in orig
    p.write_text(orig.replace(q, "%.6f" % (d.loc["S-B10", "qlike"] + 1e-6), 1), encoding="utf-8")                     # число первой таблицы подменено
    assert any("≠ пересборке" in b for b in D.check(rep, E.CKPT))
    m = re.search(r"\| S-B10 к S-RCK \| M \|[^\n]*?([+-]\d+\.\d{4}) \[", orig)
    assert m
    p.write_text(orig.replace(m.group(1), "%+.4f" % (float(m.group(1)) + 0.0001), 1), encoding="utf-8")               # Δ подменена
    assert any("≠ пересборке" in b for b in D.check(rep, E.CKPT))
    p.write_text(orig.replace("n = 2198", "n = 2199", 1), encoding="utf-8")                                              # n и границы дат
    assert D.check(rep, E.CKPT)
    p.write_text(orig, encoding="utf-8")
    assert D.check(rep, E.CKPT) == []
    lines = (rep / "S_B10_TABLE.csv").read_text(encoding="utf-8").split("\n")                                           # подмена в таблице, отчёт прежний
    hdr = next(k for k, l in enumerate(lines) if l.startswith("role,"))
    col = lines[hdr].split(",").index("qlike")
    j = next(k for k in range(hdr + 1, len(lines)) if lines[k].split(",")[1] == "S-B10")
    f = lines[j].split(",")
    f[col] = "%.12g" % (float(f[col]) + 1e-6)
    lines[j] = ",".join(f)
    (rep / "S_B10_TABLE.csv").write_text("\n".join(lines), encoding="utf-8")
    assert any("≠ пересборке" in b for b in D.check(rep, E.CKPT))


def test_mut_number_typed_into_generator_caught(rep, monkeypatch):
    real_dec = D.section_dec
    monkeypatch.setattr(D, "section_dec", lambda t, dec: real_dec(t, dec) + ["", "Вписанная вручную Δ = -0.1234 % базы."])
    mutated = D.current(rep, E.CKPT)
    monkeypatch.undo()
    assert "Вписанная вручную" in mutated
    (rep / "S_B10_REPORT.md").write_text(mutated, encoding="utf-8")
    assert any("≠ пересборке" in b for b in D.check(rep, E.CKPT))                                                        # настоящий генератор число не воспроизводит


def _hand_numbers(src: str) -> list:
    """числа результата, вписанные в код: дробные литералы и строки вида «−0.1234», «12,34 %» (кроме порогов 0,05 / 0,5 / 0,8 / 1 / 10 / 90 и дат)"""
    allowed_str = re.compile(r"^(?:\d{4}-\d{2}-\d{2}|\d{4}[–-]\d{4})$")
    out = []
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, ast.Constant) and isinstance(n.value, float) and n.value not in (0.05, 0.5, 0.8, 0.9, 0.95, 1.0, 0.0, 0.1):
            out.append(n.value)
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and not allowed_str.match(n.value):
            out += [m for m in re.findall(r"(?<![\w.])[+−-]?\d+\.\d{3,}(?![\w])", n.value)]
    return out


def test_generator_modules_have_no_hand_typed_result_numbers_and_scanner_catches_mutant():
    for p in sorted(Path(D.__file__).parent.glob("b10_doc*.py")):
        assert _hand_numbers(p.read_text(encoding="utf-8")) == [], p.name
    assert _hand_numbers("x = 'Δ = -0.1234'") == ["-0.1234"] and _hand_numbers("x = 0.2150") == [0.215] and _hand_numbers("x = 0.05") == []
    src = Path(D.__file__).read_text(encoding="utf-8")
    assert _hand_numbers(src.replace("def tabs(", "ANS = 'S-B10 лучше на -0.4123 %'\n\n\ndef tabs(", 1)) == ["-0.4123"]


def test_dec_csv_wording_8_6_and_a_b10_in_report_equal_table(real):
    d = pd.read_csv(REP / "S_B10_DEC.csv", comment="#").set_index("id")
    assert "**A-B10 (код пункта %s):**" % d.loc["A-B10", "value"] in real or "COMP — после EVAL-2" in " ".join(d["value"].astype(str))
    st = pd.read_csv(REP / "S_B10_STATS.csv", comment="#")
    m = st[st["kind"] == "main"]
    for _, r in m.iterrows():
        conf = r["delta_pct"] < 0 and r["p_holm_N"] < 0.05 and r["p_spa_c"] < 0.05
        assert r["verdict"].startswith("лучше") == bool(conf) and (r["delta_pct"] < 0 or "численно не лучше" in r["verdict"]) and "эквивал" not in r["verdict"]
    words = D.words(real, dict(stats=st, dec=d.reset_index()))
    assert words == []
    assert D.words(real + "\nS-B10 лучше всех.\n", dict(stats=st, dec=d.reset_index())) != []                                  # «лучше» вне формулировок разд. 8.6 ловится
    assert D.words(real + "\nпараметры восстановлены\n", dict(stats=st, dec=d.reset_index())) != []


def test_check_is_read_only_and_refuses_missing_report(rep):
    p = rep / "S_B10_REPORT.md"
    before = {q.name: q.read_bytes() for q in rep.glob("*")}
    assert D.check(rep, E.CKPT) == []
    assert {q.name: q.read_bytes() for q in rep.glob("*")} == before
    p.unlink()
    assert D.check(rep, E.CKPT)
