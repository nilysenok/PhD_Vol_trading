"""AB, Т-В, `dab_doc` (STAT_PLAN разд. 5, 10, 11): отчёт только из таблиц — первая строка результат R1, первая таблица (QLIKE всех рядов) и R1–R4 со статусом независимой проверки из `VERIFY_STATUS.csv` (№ 206),
числа отчёта = независимому расчёту (QLIKE, Δ %, интервалы, p, повышения/понижения, полезные/ошибочные, множитель, A_b, Q_RG − Q), сканер запретов без учёта регистра (№ 187), `check` (подмена числа, фраза,
статус, «численно лучше», «цель +3»), `_head_of` (№ 209 а), `typed_numbers` (№ 151). Мутанты — копии `dab_doc` в scratchpad. Реальных данных нет."""
import copy
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from s18_dab_eval_helpers import CAUGHT, IDS, MUT_DIR, N_AB, ROOT, ctx, lres, mutant, tol  # noqa: E402
from s18_dab_helpers import guard  # noqa: E402,F401
from _pytest.outcomes import Failed  # noqa: E402
from models_v2.s18 import dab_doc as DOC  # noqa: E402
from models_v2.s18 import dab_eval as EV  # noqa: E402
from models_v2.s18 import dab_eval_t as T  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")
GOT = CAUGHT + (Failed, AttributeError, OSError)
F = lambda v, d=3: ("%.*f" % (d, v)).replace(".", ",").replace("-", "−")                           # noqa: E731  своё форматирование (не T.fnum)
P4 = lambda v: ("%.4f" % v).replace(".", ",")                                                      # noqa: E731
SERIES = ["AB-j", "AB-a", "AB-b", "AB-c", "RG-e", "W15-DRe", "W9-U1n", "K1", "K2", "K3"]


@pytest.fixture(autouse=True)
def _tol():
    with tol():
        yield


def text(res=None, mod=DOC, kind="base") -> str:
    res = res or lres(kind)
    return mod.report(res, EV.head("AB_REPORT.md", mod.V, res))


def res_copy(kind="base", **kw):
    r = lres(kind)
    return dict({k: (v.copy() if isinstance(v, pd.DataFrame) else copy.deepcopy(v)) for k, v in r.items()}, **kw)


def cells(line: str) -> list:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def rows_after(t: str, head: str, n: int = 400) -> list:
    L = t.split("\n")
    k = next(i for i, s in enumerate(L) if s.startswith(head))
    out = []
    for s in L[k + 1:k + 1 + n]:
        if s.startswith("|"):
            out.append(cells(s))
        elif out:
            break
    return out


def find(t: str, *prefix) -> list:
    pre = "| " + " | ".join(prefix) + " |"
    for s in t.split("\n"):
        if s.startswith(pre):
            return cells(s)
    raise AssertionError("нет строки: " + pre)


def chk_report(t, mod_res=None, kind="base"):
    r = mod_res or lres(kind)
    c = ctx(kind)
    ls, F_, top, S, n = c["ls"], c["F"], c["top"], c["S"], c["n"]
    m, q = r["main"], {k: float(ls[k].mean()) for k in ls}
    r1, L = m.iloc[0], t.split("\n")
    assert L[0].startswith("**Результат R1 (H-AB:RG, AB-j против RG-e): ") and r1["verdict_ab"] in L[0] and T.PHRASE in L[0]       # первая строка — результат R1
    assert "Δ = %s %%" % F(r1["delta_pct"]) in L[0] and "p DM = %s" % P4(r1["p_dm"]) in L[0] and "p по N = %s" % P4(r1["p_N"]) in L[0] and "p SPA = %s" % P4(r1["p_spa_c"]) in L[0]
    assert "[%s; %s]" % (F(r1["lo90_pct"]), F(r1["hi90_pct"])) in L[0]
    k = t.find("\n|")
    assert "Независимая проверка: %s." % r["verify"] in t[:k] and "Независимая проверка: " in t[:k]                          # статус стоит перед первой таблицей
    q1 = rows_after(t, "## Первая таблица")
    assert [x[0] for x in q1[2:]] == SERIES and all(x[1] == F(q[x[0]], 6) for x in q1[2:])                                          # первая таблица — QLIKE всех рядов
    t2 = rows_after(t, "Δ = 100·(Q_h − Q_b)/Q_b")
    assert [x[0] for x in t2[2:]] == ["R1", "R2", "R3", "R4"]                                                                       # и R1–R4, ровно
    for x, o in zip(t2[2:], m.iloc[:4].itertuples()):
        assert x[2] == "%s %%" % F(o.delta_pct) and x[3] == "[%s; %s]" % (F(o.lo90_pct), F(o.hi90_pct)) and x[4] == P4(o.p_dm) and x[5] == P4(o.p_holm12) and x[6] == P4(o.p_N)
    assert t.count("## ") >= 12 and T.PHRASE in t and "## Синтетический допуск (из ADMIT.json)" in t and "%%" not in t
    assert "N программы (%d, N_wide %d) — из ключа S.AB.registered" % (N_AB, 3967) in t
    assert "без 22 лучших для AB-j дат (даты ранжируются по l_b − l_AB-j для базы своей строки" in t and "## Независимая проверка\n\n%s\n" % r["verify"] in t
    gap = {x[0]: x for x in rows_after(t, "Q_RG − Q_ряда:")[2:]}
    for s in T.AB:
        assert gap[s][1] == F(q["RG-e"] - q[s], 6)                                                                                  # знак: Q_RG − Q_ряда, минус — ряд хуже RG-e
    for s in ("AB-j", "AB-b"):
        dl = ls["RG-e"] - ls[s]
        for gn, gm in (("все даты", np.ones(n, bool)), ("I = 1", top)):
            for kn, km in (("повышения", F_[s] > F_["RG-e"]), ("понижения", F_[s] < F_["RG-e"]), ("все изменения", F_[s] != F_["RG-e"])):
                mm, x = gm & km, find(t, s, gn, kn)
                assert [int(v) for v in x[3:7]] == [mm.sum(), (mm & (dl > 0)).sum(), (mm & (dl < 0)).sum(), (mm & (dl == 0)).sum()]        # повышения/понижения, полезные/ошибочные/ничьи
                assert x[7] == F(dl[mm & (dl > 0)].sum() / n, 6) and x[9] == F(-dl[mm & (dl < 0)].sum() / n, 6)
    for s in ("AB-j", "RG-e"):
        for gn, grp in (("I = 1", True), ("I = 0", False)):
            mk = S & (top == grp)
            for kn, v in (("F/RG", F_[s][mk] / F_["RG-e"][mk]), ("ln(F/RG)", np.log(F_[s][mk] / F_["RG-e"][mk])), ("F/W9", F_[s][mk] / F_["W9-U1n"][mk])):
                x = find(t, s, "%s: среднее %s" % (gn, kn))
                assert x[2] == str(mk.sum()) and x[3] == F(v.mean(), 6)
    b = {x[0]: x for x in rows_after(t, "A_b = 100")[2:]}
    qd = lambda k: q[k]                                                                                                             # noqa: E731
    for s in T.AB:
        assert b[s][1] == F(100 * (qd("K2") - qd(s)) / qd("K2") - 100 * (qd("K2") - qd("W9-U1n")) / qd("K2"))
        assert b[s][3] == F(100 * (qd("K3") - qd(s)) / qd("K3") - 100 * (qd("K3") - qd("W9-U1n")) / qd("K3"))
    ab = {x[0]: x for x in rows_after(t, "Прирост сверх RG")[2:]}
    for s in T.AB:
        assert ab[s][1] == F(100 * (q["RG-e"] - q[s]) / q["K2"]) and ab[s][3] == F(100 * (q["RG-e"] - q[s]) / q["K3"])
    return t


def test_report_first_line_first_table_status_and_numbers():
    chk_report(text())
    t = chk_report(text(kind="strong"), kind="strong")
    m = lres("strong")["main"]
    assert (m["p_holm12"].iloc[:4] != m["p_N"].iloc[:4]).any() and m["p_dm"].iloc[0] < 0.05                                    # в этом мире колонки (а) и (б) различимы


def test_report_is_pure_rebuild_from_tables_and_texts_match():
    r = lres()
    assert DOC.report(r, EV.head("AB_REPORT.md", DOC.V, r)) == text() == EV.texts(r)["AB_REPORT.md"]


def test_status_goes_into_first_table_when_verified():
    r = res_copy(verify="проверено независимо: воспроизведено")
    t = text(r)
    assert "Независимая проверка: проверено независимо: воспроизведено." in t[:t.find("\n|")] and DOC.check(t, r) == []
    chk_report(t, r)


def root_doc(name: str) -> Path:
    d = Path(__import__("tempfile").mkdtemp(prefix="doc_", dir=str(MUT_DIR)))
    return d


def chk_verified(mod):
    d = root_doc("v")
    assert mod.verified(d) == "не выполнена"                                                                                        # нет файла — «не выполнена»
    (d / "VERIFY_AB.md").write_text("| W15-AB-ME | да | воспроизведено |\n| W15-AB-J | да |\n", encoding="utf-8")                  # проза с «да», реестра нет (№ 206)
    assert mod.verified(d) == "не выполнена"
    reg = d / "VERIFY_STATUS.csv"
    reg.write_text("# шапка\nteam,verdict,files,note\nAB,расхождение,VERIFY_AB.md,a\nAB,воспроизведено,VERIFY_AB.md,b\nUE,не то,VERIFY_AB.md,c\n", encoding="utf-8")
    assert mod.verified(d) == "проверено независимо: воспроизведено"                                                                # последняя строка команды AB, чужая игнорируется
    reg.write_text("team,verdict,files,note\nAB,воспроизведено,VERIFY_NO.md,b\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        mod.verified(d)                                                                                                             # файл проверки отсутствует — отказ до записи
    reg.write_text("team,verdict,files,note\nUE,воспроизведено,VERIFY_AB.md,b\nRG,да,VERIFY_AB.md,c\n", encoding="utf-8")
    assert mod.verified(d) == "не выполнена"                                                                                        # записей AB нет


def test_verified_from_registry_not_from_prose():
    chk_verified(DOC)


WORDS = ["гипотеза подтверждена", "Подтверждено", "замена RG", "замена DRe", "замена W9-U1n", "замена S-RCK", "это рекорд", "новый метод", "кандидат на выпуск", "на новых данных", "победитель по p",
         "сумма Δ строк", "разность Δ строк", "НОВЫЙ МЕТОД", "ПОДТВЕРЖДЕНО", "Замена  S-RCK", "Рекорд"]


def chk_scan(mod):
    for w in WORDS:
        assert mod.scan_words("значимо; " + w + "."), w
    assert not mod.scan_words("значимо; " + T.PHRASE) and not mod.scan_words("обычный текст про RG-e и W9")
    assert mod.scan_words(T.PHRASE + " это не подтверждение")                                                                        # «подтвержд» вне обязательной фразы — запрет


def test_scan_words_all_banned():
    chk_scan(DOC)


def chk_check(mod):
    r, t = lres(), text()
    assert mod.check(t, r) == []                                                                                                      # честный отчёт чист
    d1 = F(r["main"].iloc[0]["delta_pct"])
    assert "отчёт ≠ пересборке из таблиц" in mod.check(t.replace(d1, F(r["main"].iloc[0]["delta_pct"] + 0.001), 1), r)                # подменённое число
    assert any("запрещено" in b for b in mod.check(t + "\nПодтверждено.\n", r))
    assert "отчёт ≠ пересборке из таблиц" in mod.check(t.replace("−", "+", 1), r) and "отчёт ≠ пересборке из таблиц" in mod.check(t.replace("Δ", "δ", 1), r)
    nop = res_copy(main=r["main"].assign(verdict_ab=[v.replace(T.PHRASE, "") for v in r["main"]["verdict_ab"]]))
    assert "вердикт R1 без фразы о просмотре" in mod.check(t, nop)
    noa = res_copy(answers=r["answers"].assign(text=r["answers"]["text"].str.replace(T.PHRASE, "", regex=False)))
    assert any(b.startswith("ответ 1 без фразы") for b in mod.check(t, noa)) and any(b.startswith("ответ 2 без фразы") for b in mod.check(t, noa))
    assert "первая таблица без статуса независимой проверки" in mod.check(t.replace("Независимая проверка: не выполнена.", "", 1), r)
    assert "первая таблица без статуса независимой проверки" in mod.check(t, res_copy(verify="проверено независимо: воспроизведено"))   # отчёт «не выполнена», реестр — проверено
    for nm, k in (("RG-e", "RG-e"), ("W9-U1n", "W9-U1n")):
        hi = r["act"].copy()
        hi.loc[(hi["item"] == "qlike") & (hi["series"] == "AB-j"), "value"] = float(hi[(hi["item"] == "qlike") & (hi["series"] == k)]["value"].iloc[0]) + 0.01
        lo = r["act"].copy()
        lo.loc[(lo["item"] == "qlike") & (lo["series"] == "AB-j"), "value"] = float(lo[(lo["item"] == "qlike") & (lo["series"] == k)]["value"].iloc[0]) - 0.01
        flag = lambda rr, tt: [b for b in mod.check(tt, rr) if "численно лучше" in b]                                                # noqa: E731
        s = t + "\nAB-j численно лучше %s.\n" % nm
        assert flag(dict(r, act=hi), s) and not flag(dict(r, act=lo), s)                                                              # только при Q < Q_RG / Q_W9
    assert "«цель +3 п.п.» без числа A_min" in mod.check(t.replace("A_min", "A_mn") + "\nцель +3 п.п.\n", r)
    assert "«цель +3 п.п.» без числа A_min" not in mod.check(t + "\nцель +3 п.п.\n", r)
    assert mod.check("текст без заголовка", r)[-1] == "нет заголовка «# …»"                                                             # № 209 а: не StopIteration
    assert mod.check("# заголовок\nстрока без пустой", r)[-1] == "нет заголовка «# …»"


def test_check_catches_everything_and_passes_honest():
    chk_check(DOC)


def test_check_on_text_without_header_returns_messages_not_crash():
    assert any("нет заголовка" in m for m in DOC.check("отчёт без шапки", lres()))
    assert DOC._head_of("без заголовка") is None and DOC._head_of("# a\nb") is None and DOC._head_of("# a\nb\n\nc") == "# a\nb\n"


def chk_typed(mod, tmp: Path):
    assert mod.typed_numbers() == []                                                                                                  # сам генератор без вписанных чисел
    p = tmp / "g.py"
    p.write_text("A = 1105\nB = 0.208740536403\nC = [0, 1, 2, 3, 4, 5, 6, 8]\nD = 10000\nE = 0.05\nX = 'N 1105'\n", encoding="utf-8")
    got = {v for _, v in mod.typed_numbers(str(p))}
    assert {1105, 0.208740536403, 10000} <= got and not ({0, 1, 2, 3, 4, 5, 6, 8} & got), got
    g = tmp / "doc_with_typed_number.py"                                                                                              # реальный генератор + вписанное число (№ 151)
    g.write_text((ROOT / "models_v2/s18/dab_doc.py").read_text(encoding="utf-8") + "\nQ_TYPED = 0.208740536403\nN_TYPED = 1105\n", encoding="utf-8")
    assert {v for _, v in mod.typed_numbers(str(g))} == {0.208740536403, 1105}


def test_typed_numbers_generator_clean_and_typed_ones_caught():
    chk_typed(DOC, root_doc("t"))
    r = subprocess.run([sys.executable, "-W", "ignore", "-m", "models_v2.s18.dab_doc"], cwd=str(ROOT), env={"PYTHONPATH": str(ROOT), "PATH": "/usr/bin:/bin"}, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0 and "typed_numbers: нет" in r.stdout


def test_report_numbers_not_typed_into_eval_modules_answers():
    """Числа ответов — из таблиц: подмена таблицы меняет ответ и отчёт согласованно (нет вписанного числа в `answers`)."""
    c = ctx()
    m2 = c["main"].copy()
    m2.loc[m2["rid"] == "R1", "delta_pct"] = -0.123456
    a1 = T.answers(m2, c["coef"]).iloc[0]["text"]
    assert "R1: Δ −0,123 %" in a1


A = '    L = ["**Результат R1'
MUT = [
    ("первая строка не R1 (шапка раньше)", "chk_report", [(A, '    L = ["", "**Результат R1')]),
    ("первая таблица без статуса проверки", "chk_report", [('["Независимая проверка: %s." % verify, "", "QLIKE', '["", "QLIKE')]),
    ("в первую таблицу не попала R4", "chk_report", [('if o.rid in ("R1", "R2", "R3", "R4")]', 'if o.rid in ("R1", "R2", "R3")]')]),
    ("p Холма-12 вместо p по N в первой таблице", "chk_report", [("p(o.p_holm12), p(o.p_N)) for o in m.itertuples() if o.rid", "p(o.p_N), p(o.p_N)) for o in m.itertuples() if o.rid")]),
    ("знак Δ в первой строке", "chk_report", [('% (r1["verdict_ab"], n(r1["delta_pct"])', '% (r1["verdict_ab"], n(-r1["delta_pct"])')]),
    ("вердикт в первой строке не из таблицы", "chk_report", [('% (r1["verdict_ab"], n(r1["delta_pct"])', '% ("значимо и после поправок", n(r1["delta_pct"])')]),
    ("22 лучших не для AB-j (подпись)", "chk_report", [("без 22 лучших для AB-j дат (даты", "без 22 лучших дат (даты")]),
    ("N_wide в раскрытии не из ключа", "chk_report", [('res["reg"]["n_wide"]', 'res["reg"]["n_wide_base"]')]),
    ("статус проверки в конце не из реестра", "chk_report", [('"## Независимая проверка", "", res["verify"]', '"## Независимая проверка", "", "проверено независимо: да"')]),
    ("Q_RG − Q_ряда со знаком наоборот", "chk_report", [('gap = [(s, n(g(s, "Q_RG - Q_s")["value"], 6)', 'gap = [(s, n(-g(s, "Q_RG - Q_s")["value"], 6)')]),
    ("полезные и ошибочные перепутаны", "chk_report", [('int(v["n_good"]["value"]), int(v["n_false"]["value"])', 'int(v["n_false"]["value"]), int(v["n_good"]["value"])')]),
    ("множитель с 4 знаками", "chk_report", [("r = [(o.series, o.key, o.n, n(o.value, 6)) for o in mu.itertuples()]", "r = [(o.series, o.key, o.n, n(o.value, 4)) for o in mu.itertuples()]")]),
    ("A_K2 вместо A_K3 в таблице добавок", "chk_report", [("n(o.A_K3), _iv(o.A_K3_lo90, o.A_K3_hi90), n(o.A_min)", "n(o.A_K2), _iv(o.A_K3_lo90, o.A_K3_hi90), n(o.A_min)")]),
    ("прирост сверх RG по Q_W9", "chk_report", [("n(o.Aab_K2), _iv(o.Aab_K2_lo90, o.Aab_K2_hi90)", "n(o.A_K2), _iv(o.Aab_K2_lo90, o.Aab_K2_hi90)")]),
    ("verified: «не проводилась» вместо «не выполнена»", "chk_verified", [('return "не выполнена" if r == "не проводилась" else r', "return r")]),
    ("verified: другая команда (UE)", "chk_verified", [('w15_doc.verified("AB", SimpleNamespace', 'w15_doc.verified("UE", SimpleNamespace')]),
    ("verified: статус из прозы VERIFY_*.md", "chk_verified", [('    r = w15_doc.verified("AB", SimpleNamespace(rep=Path(rep)))', '    r = w15_doc.verified("AB", SimpleNamespace(rep=Path(rep))) if (Path(rep) / "VERIFY_STATUS.csv").exists() else ("проверено независимо: да" if list(Path(rep).glob("VERIFY_*.md")) else "не проводилась")')]),
    ("сканер без учёта регистра снят", "chk_scan", [("re.search(pat, s, re.I)", "re.search(pat, s)")]),
    ("сканер: победитель убран", "chk_scan", [('r"победител", ', "")]),
    ("сканер: «подтвержд» убран", "chk_scan", [('r"подтвержд", ', "")]),
    ("сканер: замена S-RCK убрана", "chk_scan", [("замен\\w*\\s+(RG|DRe|W9-U1n|S-RCK)", "замен\\w*\\s+(RG|DRe|W9-U1n)")]),
    ("сканер: рекорд убран", "chk_scan", [('r"рекорд", ', "")]),
    ("сканер: «на новых данных» убрано", "chk_scan", [('r"на новых данных", ', "")]),
    ("сканер: сумма/разность Δ убрана", "chk_scan", [('r"(сумм|разност)\\w*\\s+Δ"', 'r"zzzz"')]),
    ("сканер: фраза не вырезается (честный текст ловится)", "chk_scan", [("s = text.replace(T.PHRASE, \"\")", "s = text")]),
    ("check: отчёт ≠ пересборке снят", "chk_check", [("    if text != report(res, h):", "    if False:")]),
    ("check: запреты не проверяются", "chk_check", [('bad = ["запрещено в отчёте: %s" % w for w in scan_words(text)]', "bad = []")]),
    ("check: вердикт без фразы допущен", "chk_check", [("if not r1.endswith(T.PHRASE) or text.count(T.PHRASE) < 1:", "if False:")]),
    ("check: ответы без фразы допущены", "chk_check", [("if not o.text.endswith(T.PHRASE)]", "if False]")]),
    ("check: «численно лучше» без сверки Q", "chk_check", [("and not q[XJ] < q[k]:", "and False:")]),
    ("check: «численно лучше» при Q ≤", "chk_check", [("and not q[XJ] < q[k]:", "and q[XJ] < q[k]:")]),
    ("check: статус проверки не сверяется", "chk_check", [('or res["verify"] not in text[:k]:', "or False:")]),
    ("check: «цель +3» без A_min допущена", "chk_check", [('and "A_min" not in text:', "and False:")]),
    ("check: нет заголовка не отказывает", "chk_check", [('        return bad + ["нет заголовка «# …»"]', "        return bad")]),
    ("_head_of: next без умолчания (№ 209 а)", "chk_check", [('if s == "" and k > i), None)', 'if s == "" and k > i))')]),
    ("_head_of: поиск заголовка без умолчания", "chk_check", [('if s.startswith("# ")), None)', 'if s.startswith("# ")))')]),
    ("typed: целые 1105 разрешены", "chk_typed", [("ALLOWED_INT = {0, 1, 2, 3, 4, 5, 6, 8}", "ALLOWED_INT = {0, 1, 2, 3, 4, 5, 6, 8, 1105, 10000}")]),
    ("typed: вещественные не ловятся", "chk_typed", [('or (isinstance(v, float) and len(repr(v).replace(".", "").strip("0")) > 2)', "")]),
]


@pytest.mark.parametrize("name,fn,pairs", MUT, ids=[m[0] for m in MUT])
def test_doc_mutants_caught(name, fn, pairs):
    mt = mutant("dab_doc", pairs, tag=name)
    if fn == "chk_report":                                                                                                            # отчёт, собранный мутантом, проверяется теми же утверждениями
        def f():
            for kind in ("base", "strong"):
                r = lres(kind)
                chk_report(mt.report(r, EV.head("AB_REPORT.md", mt.V, r)), kind=kind)
    else:
        f = {"chk_scan": lambda: chk_scan(mt), "chk_check": lambda: chk_check(mt), "chk_verified": lambda: chk_verified(mt), "chk_typed": lambda: chk_typed(mt, root_doc("m"))}[fn]
    with pytest.raises(GOT):
        f()
