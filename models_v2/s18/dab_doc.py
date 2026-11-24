"""AB (Ж-308; `AB/STAT_PLAN.md` разд. 5, 10, 11): отчёт `AB_REPORT.md` — только из таблиц (`res`), чисел, вписанных в генератор, нет; сканеры запретов и вписанных чисел.
Публичное API: `report(res, head) -> str`; `verified(rep_dir) -> str` (статус проверки из `VERIFY_STATUS.csv`, последняя строка команды AB действует; № 206; нет файла — «не выполнена»);
`scan_words(text) -> list`; `check(text, res) -> list` (запреты + фраза + статус перед первой таблицей + отчёт = пересборке из таблиц: подмена числа ловится); `typed_numbers(path=None) -> list`.
Самопроверка: `python3 -W ignore -m models_v2.s18.dab_doc`."""
from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from models_v2.s18 import a_eval_stat as S
from models_v2.s18 import dab_eval_t as T
from models_v2.s18 import due_doc as UD

V = "ab-report-1"
BANNED = (r"подтвержд", r"замен\w*\s+(RG|DRe|W9-U1n|S-RCK)", r"рекорд", r"новый метод", r"кандидат на выпуск", r"на новых данных", r"победител", r"(сумм|разност)\w*\s+Δ")
ALLOWED_INT = {0, 1, 2, 3, 4, 5, 6, 8}
n, p, tab, XJ, XA, XB, XC, RGE, W9 = T.fnum, T.fp, UD.tab, T.XJ, T.XA, T.XB, T.XC, T.RGE, T.W9


def verified(rep: Path) -> str:
    from models_v2.s18 import w15_doc
    r = w15_doc.verified("AB", SimpleNamespace(rep=Path(rep)))
    return "не выполнена" if r == "не проводилась" else r


def _iv(lo, hi) -> str:
    return "[%s; %s]" % (n(lo), n(hi))


def _pc(x) -> str:
    return n(100.0 * x, 1) + " %"


def _first(a: pd.DataFrame, m: pd.DataFrame, verify: str) -> list:
    q = a[a["item"] == "qlike"]
    r = [(o.rid, o.hypothesis, n(o.delta_pct) + " %", _iv(o.lo90_pct, o.hi90_pct), p(o.p_dm), p(o.p_holm12), p(o.p_N)) for o in m.itertuples() if o.rid in ("R1", "R2", "R3", "R4")]
    return (["Независимая проверка: %s." % verify, "", "QLIKE — среднее потерь RV/F − ln(RV/F) − 1 по всем датам D_M (24.02.2022 входит).", ""] + tab(["ряд", "QLIKE"], [(o.series, n(o.value, 6)) for o in q.itertuples()]) +
            ["Δ = 100·(Q_h − Q_b)/Q_b, минус — h лучше; интервал — 90-процентный перцентильный блочный (B = %d), индивидуальный (поточечный); p DM — одностороннее «h лучше b»." % S.B, ""] +
            tab(["строка", "гипотеза", "Δ %", "90 %", "p DM", "p Холма-12 (а)", "p по N (б)"], r))


def _answers(a: pd.DataFrame) -> list:
    return [x for o in a.itertuples() for x in ("**%d. %s** %s: %s." % (o.q, o.question, o.branch, o.text), "")]


def _coef(c: pd.DataFrame) -> list:
    sm = lambda s, st, col: T._sm(c, s, st, col)                                         # noqa: E731
    r = [(s, k + "̂", n(sm(s, "mean", k + "_hat"), 4), n(sm(s, "median", k + "_hat"), 4), _pc(sm(s, "share_pos", k + "_hat")), _pc(sm(s, "share_neg", k + "_hat")), _pc(sm(s, "share_zero", k + "_hat")),
          _pc(sm(s, "share_bound", k + "_hat")), int(T.UT._one(c, kind="summary", series=s, stat="mean")["n_rows"])) for s in T.AB for k in T.USED[s]]
    mo = c[c["kind"] == "month"]
    pv = lambda s, col: mo[mo["series"] == s].set_index("refit")[col]                    # noqa: E731
    df = pd.concat([pv(XJ, "a_hat").rename("ja"), pv(XJ, "b_hat").rename("jb"), pv(XA, "a_hat").rename("aa"), pv(XB, "b_hat").rename("bb"), pv(XC, "c_hat").rename("cc"), pv(XJ, "n_pool").rename("np"), pv(XJ, "n_inf").rename("ni"),
                    pv(XJ, "kkt").rename("kj")], axis=1)
    m = [(i, int(o.np), int(o.ni), n(o.ja, 4), n(o.jb, 4), n(o.aa, 4), n(o.bb, 4), n(o.cc, 4), o.kj) for i, o in df.iterrows()]
    return (["Помесячные оценки по активным месяцам AB (`AB_COEF.csv`): итоги по месяцам; направление: среднее > 0 — «усиление», < 0 — «ослабление»; пределы a, b — ±1, c — ±0,5.", ""] +
            tab(["ряд", "оценка", "среднее", "медиана", "доля > 0", "доля < 0", "доля = 0", "на пределе", "месяцев"], r) + ["По месяцам (AB-j: â, b̂; AB-a: â; AB-b: b̂; AB-c: ĉ):", ""] +
            tab(["месяц", "|P|", "n_inf", "â AB-j", "b̂ AB-j", "â AB-a", "b̂ AB-b", "ĉ AB-c", "KKT AB-j"], m))


def _act(a: pd.DataFrame) -> list:
    g = lambda s, k: T.UT._one(a, item="good_false", series=s, key=k)                    # noqa: E731
    d = [(o.series, o.key, int(o.value)) for o in a[a["item"] == "n_differ"].itertuples()]
    r = []
    for s in T.AB:
        for gn, _ in T.GROUPS:
            for kn, _ in T.KINDS:
                k = gn + ", " + kn + ": "
                v = {x: g(s, k + x) for x in ("n_changes", "n_good", "n_false", "n_tie", "G+", "L-")}
                r.append((s, gn, kn, int(v["n_changes"]["value"]), int(v["n_good"]["value"]), int(v["n_false"]["value"]), int(v["n_tie"]["value"]), n(v["G+"]["value"], 6), n(v["G+"]["pp"], 4), n(v["L-"]["value"], 6), n(v["L-"]["pp"], 4)))
    gap = [(s, n(g(s, "Q_RG - Q_s")["value"], 6), n(g(s, "Q_RG - Q_s")["pp"], 4)) for s in T.AB]
    dc = [(o.key, n(o.value, 6)) for o in a[a["item"] == "decomp"].itertuples()]
    return (["Числа дат, где ряды различаются:", ""] + tab(["ряд", "от", "дат"], d) + ["Повышение — F_h > F_RG, понижение — F_h < F_RG; полезное изменение — l_h < l_RG, ошибочное — l_h > l_RG, ничья — равенство потерь (знак — по разности потерь на дате, не по знаку изменения F). "
            "G⁺ = Σ_полезн (l_RG − l_h)/n, L⁻ = Σ_ошибочн (l_h − l_RG)/n; G⁺ − L⁻ = Q_RG − Q_ряда (тождество, 1e-12) по всем изменениям:", ""] +
            tab(["ряд", "даты", "вид", "изменений", "полезных", "ошибочных", "ничьих", "G⁺", "G⁺, п.п. Q_RG", "L⁻", "L⁻, п.п. Q_RG"], r) + ["Q_RG − Q_ряда:", ""] + tab(["ряд", "QLIKE", "п.п. Q_RG"], gap) +
            ["Разложение AB-j (описание, без p; проценты не складываются):", ""] + tab(["величина", "QLIKE"], dc))


def _mult(a: pd.DataFrame) -> list:
    mu = a[a["item"] == "mult"]
    r = [(o.series, o.key, o.n, n(o.value, 6)) for o in mu.itertuples()]
    return ["Средний множитель на строках S (выпуск AB) при I = 1 и I = 0; %s." % mu["note"].iloc[0], ""] + tab(["ряд", "показатель", "дат", "значение"], r)


def _bound(b: pd.DataFrame) -> list:
    st = lambda o: " / ".join("да" if getattr(o, "st_%s_%d" % (k, 3)) else "нет" for k in ("point", "sim", "search"))
    r = [(o.series, n(o.A_K2), _iv(o.A_K2_lo90, o.A_K2_hi90), n(o.A_K3), _iv(o.A_K3_lo90, o.A_K3_hi90), n(o.A_min), o.binding, n(o.L_min), n(o.LN_min), st(o)) for o in b.itertuples()]
    u = [(o.series, n(o.Aab_K2), _iv(o.Aab_K2_lo90, o.Aab_K2_hi90), n(o.Aab_K3), _iv(o.Aab_K3_lo90, o.Aab_K3_hi90), n(o.to3_pp), n(o.Aab_K2_2197), n(o.Aab_K3_2197), n(o.to3_pp_2197)) for o in b.itertuples() if o.series != RGE]
    return (["A_b = 100·(Q_W9 − Q_ряда)/Q_b, п.п.; границы — %s. Столбец «+3»: точка / одновременная нижняя 90 процентов / с учётом поиска (N из ключа)." % b["caution"].iloc[0], ""] +
            tab(["ряд", "A_K2", "90 % A_K2", "A_K3", "90 % A_K3", "A_min", "связывает", "L_min", "L^N_min", "+3"], r) +
            ["Прирост сверх RG A^ab_b = 100·(Q_RG − Q_ряда)/Q_b (прямо из потерь), 90-процентный интервал; «осталось» = 3 − A_min; три последних столбца — без 24.02.2022 (диагностика):", ""] +
            tab(["ряд", "A^ab K2", "90 %", "A^ab K3", "90 %", "осталось до +3, п.п.", "K2 (2197)", "K3 (2197)", "осталось (2197)"], u))


def _years(y: pd.DataFrame) -> list:
    out = []
    for b in (RGE, W9):
        per = [(o.key, o.n, n(o.delta_pct), n(o.contrib_pct, 4)) for o in y[(y["base"] == b) & (y["item"] == "period")].itertuples()]
        out += ["Годы и половины, AB-j против %s (период, дат, Δ %%, вклад в Δ в п.п.; Σ вкладов = Δ; годы до включения AB равны RG-e копией — вклад виден в таблице):" % b, ""] + tab(["период", "дат", "Δ %", "вклад, п.п."], per)
    day = [(o.base, n(o.delta_pct), n(o.value, 6), n(o.contrib_pct, 4), o.note) for o in y[y["item"] == "day_2022-02-24"].itertuples()]
    ci = [(o.rid, o.item, o.key, o.n, n(o.delta_pct), _iv(o.lo90_pct, o.hi90_pct), p(o.p_dm), o.n_differ, o.note) for o in y[y["item"].str.startswith("ci_")].itertuples()]
    nt = [(o.base, o.key, n(o.delta_pct), p(o.p_dm), o.note) for o in y[y["item"] == "no_top_g"].itertuples()]
    return (out + ["Вклад 24.02.2022 (по базам; QLIKE и п.п.):", ""] + tab(["база", "Δ %", "вклад QLIKE", "вклад п.п.", "заметка"], day) +
            ["Срезы R1, R2, R3, R4: все даты, без 24.02.2022, без 22 лучших для AB-j дат (даты ранжируются по l_b − l_AB-j для базы своей строки; описание после ранжирования, не тест); «различий» — дат AB-j ≠ база:", ""] +
            tab(["строка", "срез", "ключ", "дат", "Δ %", "90 % интервал", "p DM", "различий", "заметка"], ci) + ["Без лучших дат по каждой базе (ранжирование по результату):", ""] +
            tab(["база", "отброшено", "Δ %", "p DM", "заметка"], nt))


def _rows(m: pd.DataFrame) -> list:
    r = [(o.rid, o.hypothesis, o.series, o.base, n(o.qlike_h, 6), n(o.qlike_b, 6), n(o.delta_abs, 6), n(o.delta_pct), _iv(o.lo90_pct, o.hi90_pct), _iv(o.lo95_pct, o.hi95_pct), _iv(o.lo99_pct, o.hi99_pct)) for o in m.itertuples()]
    q = [(o.rid, p(o.p_dm), p(o.p_boot), p(o.p_holm12), p(o.p_N), p(o.p_spa_c), T.SAME if o.coincide else "") for o in m.itertuples()]
    return (["Интервалы — перцентильные блочные (B = %d), индивидуальные, поточечные; 90-процентный — проектный уровень." % S.B, ""] + tab(["строка", "гипотеза", "h", "b", "QLIKE h", "QLIKE b", "Δ абс.", "Δ %", "90 %", "95 %", "99 %"], r) +
            ["Исходные и скорректированные p (односторонние «h лучше b»): семейство (а) — %s; семейство (б) — %s; p SPA — только у R1; p бутстрапа вторичен, вердикт по нему не строится. R5–R12 — только числа, вердикта нет." %
             (m["family_a"].iloc[0], m["family_b"].iloc[0]), ""] + tab(["строка", "p DM", "p бутстрапа", "p Холма-12 (а)", "p по N (б)", "p SPA", "примечание"], q))


def _admit(a: dict) -> list:
    return tab(["поле ADMIT.json", "значение"], [(k, json.dumps(v, ensure_ascii=False)) for k, v in a.items() if not isinstance(v, dict) or k in ("fail", "cond", "conditions", "diag", "diagnostics", "result")])


def report(res: dict, head: str) -> str:
    m = res["main"]
    r1 = T.UT._one(m, rid="R1")
    L = ["**Результат R1 (H-AB:RG, AB-j против RG-e): %s. Δ = %s %%, 90-процентный интервал %s, p DM = %s, p по N = %s, p SPA = %s.**" % (r1["verdict_ab"], n(r1["delta_pct"]), _iv(r1["lo90_pct"], r1["hi90_pct"]), p(r1["p_dm"]), p(r1["p_N"]), p(r1["p_spa_c"])), ""]
    L += head.rstrip("\n").split("\n") + ["", "## Первая таблица: абсолютная QLIKE всех рядов и R1–R4", ""] + _first(res["act"], m, res["verify"])
    L += ["## Два ответа", ""] + _answers(res["answers"]) + ["## Силы по месяцам", ""] + _coef(res["coef"]) + ["## Повышения и понижения, полезные и ошибочные", ""] + _act(res["act"])
    L += ["## Средний множитель на I = 1 и I = 0", ""] + _mult(res["act"]) + ["## Добавка к преимуществу W9 над K2 и K3 и прирост сверх RG", ""] + _bound(res["bound"])
    L += ["## Годы, 24.02.2022, без 22 лучших дней", ""] + _years(res["years"]) + ["## Строки R1–R12", ""] + _rows(m) + ["## Синтетический допуск (из ADMIT.json)", ""] + _admit(res["admit"])
    L += ["## Раскрытие просмотра", "", "Гипотеза возникла после результата UE (Ж-307: вход UE сильно пересекается с неожиданностью z1 внутри W9); RG выбран после просмотра Ж-304, DRe и W9 — после просмотра W8–W15. "
          "Прежние настройки амплитуды известны до гипотезы. Период 2022–2026 уже использован в Ж-304, Ж-306 и Ж-307; честной половины нет, чистая подвыборка возможна только на датах после 10.11.2026. Точечные значения AB до регистрации были неизвестны.", "",
          "N программы (%d, N_wide %d) — из ключа S.AB.registered; интервалы и p не учитывают выбор гипотезы после просмотра." % (res["N"], res["reg"]["n_wide"]), "", "## Независимая проверка", "", res["verify"], ""]
    return "\n".join(L + ["## Сверки до записи", ""] + ["- " + c for c in res["checks"]]) + "\n"


def scan_words(text: str) -> list:
    s = text.replace(T.PHRASE, "")                        # обязательная фраза содержит корень «подтвержд» — единственное допустимое место
    return [pat for pat in BANNED if re.search(pat, s, re.I)]


def _head_of(text: str) -> str | None:
    L = text.split("\n")
    i = next((k for k, s in enumerate(L) if s.startswith("# ")), None)
    j = None if i is None else next((k for k, s in enumerate(L) if s == "" and k > i), None)       # без значения по умолчанию next падал StopIteration на тексте без пустой строки (№ 209)
    return None if j is None else "\n".join(L[i:j]) + "\n"


def check(text: str, res: dict) -> list:
    bad = ["запрещено в отчёте: %s" % w for w in scan_words(text)]
    r1 = T.UT._one(res["main"], rid="R1")["verdict_ab"]
    if not r1.endswith(T.PHRASE) or text.count(T.PHRASE) < 1:
        bad.append("вердикт R1 без фразы о просмотре")
    bad += ["ответ %d без фразы о просмотре" % o.q for o in res["answers"].itertuples() if not o.text.endswith(T.PHRASE)]
    q = {o.series: o.value for o in res["act"][res["act"]["item"] == "qlike"].itertuples()}
    for nm, k in (("RG-e", RGE), ("W9-U1n", W9)):
        if re.search("численно лучше " + nm, text, re.I) and not q[XJ] < q[k]:
            bad.append("«численно лучше %s» при Q ≥ Q_%s" % (nm, nm))
    if re.search(r"цель\s*\+?\s*3", text, re.I) and "A_min" not in text:
        bad.append("«цель +3 п.п.» без числа A_min")
    k = text.find("\n|")
    if k < 0 or "Независимая проверка" not in text[:k] or res["verify"] not in text[:k]:
        bad.append("первая таблица без статуса независимой проверки")
    h = _head_of(text)
    if h is None:
        return bad + ["нет заголовка «# …»"]
    if text != report(res, h):
        bad.append("отчёт ≠ пересборке из таблиц")
    return bad


def typed_numbers(path: str | None = None) -> list:
    src = Path(path or __file__).read_text(encoding="utf-8")
    out = []
    for nd in ast.walk(ast.parse(src)):
        if isinstance(nd, ast.Constant) and isinstance(nd.value, (int, float)) and not isinstance(nd.value, bool):
            v = nd.value
            if (isinstance(v, int) and v not in ALLOWED_INT) or (isinstance(v, float) and len(repr(v).replace(".", "").strip("0")) > 2):
                out.append((nd.lineno, v))
    return out


if __name__ == "__main__":
    bad = typed_numbers()
    assert scan_words("гипотеза подтверждена") and scan_words("новый метод") and scan_words("замена RG") and not scan_words("значимо; " + T.PHRASE)
    assert _head_of("без заголовка") is None and _head_of("# a\nb") is None and _head_of("# a\nb\n\nc") == "# a\nb\n"
    print("typed_numbers:", bad or "нет")
    sys.exit(1 if bad else 0)
