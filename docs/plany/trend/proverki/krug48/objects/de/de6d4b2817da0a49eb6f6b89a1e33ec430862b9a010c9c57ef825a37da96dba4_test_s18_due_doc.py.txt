"""UE, Т-В, `due_doc` (STAT_PLAN разд. 5, 10): отчёт только из таблиц — первая строка результат R1, первая таблица R1–R3 со статусом независимой проверки (№ 206), сканер запретов (без учёта регистра,
№ 187), `check` (подмена числа, «лучше/хуже», «подтверждено», вердикт и ответы без фразы, «численно лучше» при Q ≥ Q_RG, согласованная подмена № 182 б), `typed_numbers` (№ 151).
Мутанты — копии `due_doc` в scratchpad; каждый роняет названную проверку."""
import functools
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from s18_due_eval_helpers import ROOT, lres, mutant, tol  # noqa: E402
from models_v2.s18 import due_doc as DOC  # noqa: E402
from models_v2.s18 import due_eval as EV  # noqa: E402
from models_v2.s18 import due_eval_t as T  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")
CAUGHT = (AssertionError, SystemExit, KeyError, ValueError, StopIteration, TypeError)
F = lambda v, d=3: ("%.*f" % (d, v)).replace(".", ",").replace("-", "−")                           # своё форматирование (не T.fnum)


@functools.lru_cache(maxsize=None)
def text() -> str:
    with tol():
        return EV.texts(lres())["UE_REPORT.md"]


def res_copy(**kw):
    r = lres()
    return dict({k: (v.copy() if isinstance(v, pd.DataFrame) else v) for k, v in r.items()}, **kw)


def chk_report(mod, t=None):
    r, t = lres(), t or text()
    r1 = r["main"].iloc[0]
    L = t.split("\n")
    assert L[0].startswith("**Результат R1 (H-UE:RG, UE-x против RG-e): ") and r1["verdict_ue"] in L[0] and T.PHRASE in L[0]       # первая строка — результат R1
    assert "Δ = %s %%" % F(r1["delta_pct"]) in L[0] and "p DM = %s" % ("%.4f" % r1["p_dm"]).replace(".", ",") in L[0]
    k = t.find("\n|")
    assert "Независимая проверка: не выполнена." in t[:k] and "R1" in t[k:k + 400]                    # статус стоит перед первой таблицей
    tab = []
    for ln in t[k + 1:].split("\n"):
        if not ln.startswith("|"):
            break
        tab.append(ln)
    first = tab[2:]
    assert len(tab) == 5 and [ln.split(" | ")[0].strip("| ") for ln in first] == ["R1", "R2", "R3"]    # первая таблица: шапка, разделитель и ровно R1, R2, R3
    for ln, o in zip(first, r["main"].iloc[:3].itertuples()):
        assert "%s %%" % F(o.delta_pct) in ln and "[%s; %s]" % (F(o.lo90_pct), F(o.hi90_pct)) in ln
        assert ("%.4f" % o.p_holm10).replace(".", ",") in ln and ("%.4f" % o.p_N).replace(".", ",") in ln
    assert T.PHRASE in t and t.count("## ") >= 10 and "## Синтетический допуск (из ADMIT.json)" in t


def test_report_first_line_first_table_and_status():
    chk_report(DOC)


def test_report_is_pure_rebuild_from_tables():
    r = lres()
    assert DOC.report(r, EV.head("UE_REPORT.md", DOC.V, r)) == text()


def test_verified_status_from_registry(tmp_path):
    chk_verified(DOC, tmp_path)


def chk_verified(mod, tmp_path):
    assert mod.verified(tmp_path) == "не выполнена"
    DOC = mod
    (tmp_path / "VERIFY_UE.md").write_text("x", encoding="utf-8")
    reg = tmp_path / "VERIFY_STATUS.csv"
    reg.write_text("# шапка\nteam,verdict,files,note\nUE,расхождение,VERIFY_UE.md,a\nUE,воспроизведено,VERIFY_UE.md,b\nRG,не то,VERIFY_UE.md,c\n", encoding="utf-8")
    assert DOC.verified(tmp_path) == "проверено независимо: воспроизведено"                           # последняя строка команды UE, чужая игнорируется
    reg.write_text("team,verdict,files,note\nUE,воспроизведено,VERIFY_NO.md,b\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        DOC.verified(tmp_path)                                                                        # файл проверки отсутствует — отказ до записи
    reg.write_text("team,verdict,files,note\nRG,воспроизведено,VERIFY_UE.md,b\n", encoding="utf-8")
    assert DOC.verified(tmp_path) == "не выполнена"


def test_status_goes_into_first_table_when_verified():
    r = res_copy(verify="проверено независимо: воспроизведено")
    t = DOC.report(r, EV.head("UE_REPORT.md", DOC.V, r))
    assert "Независимая проверка: проверено независимо: воспроизведено." in t[:t.find("\n|")] and DOC.check(t, r) == []


WORDS = ["гипотеза подтверждена", "Подтверждено", "замена RG", "замена DRe", "замена W9-U1n", "замена S-RCK", "это рекорд", "новый метод", "кандидат на выпуск", "на новых данных", "победитель по p",
         "сумма Δ строк", "разность Δ строк", "НОВЫЙ МЕТОД", "ПОДТВЕРЖДЕНО", "Замена  S-RCK"]


def chk_scan(mod):
    for w in WORDS:
        assert mod.scan_words("значимо; " + w + "."), w
    assert not mod.scan_words("значимо; " + T.PHRASE) and not mod.scan_words("обычный текст про RG-e и W9")
    assert mod.scan_words(T.PHRASE + " это не подтверждение")                                       # «подтвержд» вне обязательной фразы — запрет


def chk_check(mod):
    r, t = lres(), text()
    assert mod.check(t, r) == []                                                                      # честный отчёт чист
    sub = t.replace(F(r["main"].iloc[0]["delta_pct"]), F(r["main"].iloc[0]["delta_pct"] + 0.001), 1)
    assert "отчёт ≠ пересборке из таблиц" in mod.check(sub, r)                                       # подменённое число
    assert any("запрещено" in b for b in mod.check(t + "\nПодтверждено.\n", r))
    assert "отчёт ≠ пересборке из таблиц" in mod.check(t.replace("−", "+", 1), r) and "отчёт ≠ пересборке из таблиц" in mod.check(t.replace("Δ", "δ", 1), r)
    nop = res_copy(main=r["main"].assign(verdict_ue=[v.replace(T.PHRASE, "") for v in r["main"]["verdict_ue"]]))
    assert "вердикт R1 без фразы о просмотре" in mod.check(t, nop)
    noa = res_copy(answers=r["answers"].assign(text=r["answers"]["text"].str.replace(T.PHRASE, "", regex=False)))
    assert any(b.startswith("ответ 1 без фразы") for b in mod.check(t, noa))
    assert "первая таблица без статуса независимой проверки" in mod.check(t.replace("Независимая проверка: не выполнена.", "", 1), r)
    assert "первая таблица без статуса независимой проверки" in mod.check(t, res_copy(verify="проверено независимо: воспроизведено"))    # отчёт «не выполнена», реестр — проверено
    for nm, k in (("RG-e", "RG-e"), ("W9-U1n", "W9-U1n")):
        hi = r["act"].copy()
        hi.loc[(hi["item"] == "qlike") & (hi["series"] == "UE-x"), "value"] = float(hi[(hi["item"] == "qlike") & (hi["series"] == k)]["value"].iloc[0]) + 0.01
        flag = lambda rr, tt: [b for b in mod.check(tt, rr) if "численно лучше" in b]
        assert flag(dict(r, act=hi), t + "\nUE-x численно лучше %s.\n" % nm) and not flag(r, t + "\nUE-x численно лучше %s.\n" % nm)     # только при Q < Q_RG / Q_W9
    assert "«цель +3 п.п.» без числа A_min" in mod.check(t.replace("A_min", "A_mn") + "\nцель +3 п.п.\n", r)
    assert "«цель +3 п.п.» без числа A_min" not in mod.check(t + "\nцель +3 п.п.\n", r)


def test_scan_words_all_banned():
    chk_scan(DOC)


def test_check_catches_everything_and_passes_honest():
    chk_check(DOC)


def chk_typed(mod, tmp: Path):
    assert mod.typed_numbers() == []                                                                  # сам генератор без вписанных чисел
    p = tmp / "g.py"
    p.write_text("A = 1101\nB = 0.208740536403\nC = [0, 1, 2, 3, 4, 5, 6, 8]\nD = 10000\nE = 0.05\n", encoding="utf-8")
    got = {v for _, v in mod.typed_numbers(str(p))}
    assert got == {1101, 0.208740536403, 10000} or got == {1101, 0.208740536403, 10000, 0.05}, got


def test_typed_numbers_generator_clean_and_typed_ones_caught(tmp_path):
    chk_typed(DOC, tmp_path)
    r = subprocess.run([sys.executable, "-W", "ignore", "-m", "models_v2.s18.due_doc"], cwd=str(ROOT), env={"PYTHONPATH": str(ROOT), "PATH": "/usr/bin:/bin"}, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0 and "typed_numbers: нет" in r.stdout


MUT = [
    ("первая строка не R1 (шапка раньше)", "chk_report", [("    L = [\"**Результат R1", "    L = [\"\", \"**Результат R1")]),
    ("первая таблица без статуса проверки", "chk_report", [("[\"Независимая проверка: %s.\" % verify, \"\", \"Δ", "[\"\", \"Δ")]),
    ("в первую таблицу попала R4", "chk_report", [("if o.rid in (\"R1\", \"R2\", \"R3\")]\n    return (", "if o.rid in (\"R1\", \"R2\", \"R3\", \"R4\")]\n    return (")]),
    ("p Холма-10 вместо p по N в первой таблице", "chk_report", [("p(o.p_holm10), p(o.p_N)) for o in m.itertuples() if o.rid in (\"R1\", \"R2\", \"R3\")]", "p(o.p_N), p(o.p_N)) for o in m.itertuples() if o.rid in (\"R1\", \"R2\", \"R3\")]")]),
    ("verified: «не проводилась» вместо «не выполнена»", "chk_verified", [("return \"не выполнена\" if r == \"не проводилась\" else r", "return r")]),
    ("verified: первая строка команды вместо последней", "chk_verified", [("r = w15_doc.verified(\"UE\", SimpleNamespace(rep=Path(rep)))", "r = w15_doc.verified(\"RG\", SimpleNamespace(rep=Path(rep)))")]),
    ("сканер без учёта регистра снят", "chk_scan", [("re.search(pat, s, re.I)", "re.search(pat, s)")]),
    ("сканер: победитель убран", "chk_scan", [("r\"победител\", ", "")]),
    ("сканер: «подтвержд» убран", "chk_scan", [("r\"подтвержд\", ", "")]),
    ("сканер: замена S-RCK убрана", "chk_scan", [("замен\\w*\\s+(RG|DRe|W9-U1n|S-RCK)", "замен\\w*\\s+(RG|DRe|W9-U1n)")]),
    ("сканер: фраза не вырезается (честный текст ловится)", "chk_scan", [("s = text.replace(T.PHRASE, \"\")", "s = text")]),
    ("check: отчёт ≠ пересборке снят", "chk_check", [("    if text != report(res, _head_of(text)):", "    if False:")]),
    ("check: запреты не проверяются", "chk_check", [("bad = [\"запрещено в отчёте: %s\" % w for w in scan_words(text)]", "bad = []")]),
    ("check: вердикт без фразы допущен", "chk_check", [("if not r1.endswith(T.PHRASE) or text.count(T.PHRASE) < 1:", "if False:")]),
    ("check: ответы без фразы допущены", "chk_check", [("if not o.text.endswith(T.PHRASE)]", "if False]")]),
    ("check: «численно лучше» без сверки Q", "chk_check", [("and not q[UX] < q[k]:", "and False:")]),
    ("check: статус проверки не сверяется", "chk_check", [("or res[\"verify\"] not in text[:k]:", "or False:")]),
    ("check: «цель +3» без A_min допущена", "chk_check", [("and \"A_min\" not in text:", "and False:")]),
]


@pytest.mark.parametrize("name,fn,pairs", MUT, ids=[m[0] for m in MUT])
def test_doc_mutants_caught(tmp_path, name, fn, pairs):
    mt = mutant("due_doc", pairs, tag=name)
    f = {"chk_scan": lambda: chk_scan(mt), "chk_check": lambda: chk_check(mt), "chk_verified": lambda: chk_verified(mt, tmp_path)}.get(fn)
    if fn == "chk_report":                                                                            # отчёт, собранный мутантом, проверяется теми же утверждениями
        r = lres()
        t = mt.report(r, EV.head("UE_REPORT.md", mt.V, r))
        f = lambda: chk_report(mt, t)
    with pytest.raises(CAUGHT):
        f()


def test_check_on_text_without_header_returns_messages_not_crash():
    """Текст без строки «# …» — список замечаний с «нет заголовка», а не StopIteration."""
    msgs = DOC.check("отчёт без шапки", lres())
    assert any("нет заголовка" in m for m in msgs)


def test_header_mutant_next_without_default_caught():
    mt = mutant("due_doc", [('if s.startswith("# ")), None)', 'if s.startswith("# ")))')], tag="head_of без умолчания")
    with pytest.raises(StopIteration):
        mt.check("отчёт без шапки", lres())


def test_typed_number_mutants_caught(tmp_path):
    for name, pairs in (("1101 разрешено", [("ALLOWED_INT = {0, 1, 2, 3, 4, 5, 6, 8}", "ALLOWED_INT = {0, 1, 2, 3, 4, 5, 6, 8, 1101, 10000}")]),
                        ("вещественные не ловятся", [("or (isinstance(v, float) and len(repr(v).replace(\".\", \"\").strip(\"0\")) > 2)", "")])):
        with pytest.raises(CAUGHT):
            chk_typed(mutant("due_doc", pairs, tag=name), tmp_path)
