"""UE (Ж-307; `UE/STAT_PLAN.md` разд. 5, 10): отчёт `UE_REPORT.md` — только из таблиц (`res`), чисел, вписанных в генератор, нет; сканеры запретов и вписанных чисел.
Публичное API: `report(res, head) -> str`; `verified(rep_dir) -> str` (статус проверки из `VERIFY_STATUS.csv`, последняя строка команды UE действует; № 206; нет файла — «не выполнена»);
`scan_words(text) -> list`; `check(text, res) -> list` (запреты + фраза + статус перед первой таблицей + отчёт = пересборке из таблиц: подмена числа ловится); `typed_numbers(path=None) -> list`.
Самопроверка: `python3 -W ignore -m models_v2.s18.due_doc`."""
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
from models_v2.s18 import due_eval_t as T

V = "ue-report-1"
BANNED = (r"подтвержд", r"замен\w*\s+(RG|DRe|W9-U1n|S-RCK)", r"рекорд", r"новый метод", r"кандидат на выпуск", r"на новых данных", r"победител", r"(сумм|разност)\w*\s+Δ")
ALLOWED_INT = {0, 1, 2, 3, 4, 5, 6, 8}
n, p, UX, UC, UK, RGE, W9 = T.fnum, T.fp, T.UX, T.UC, T.UK, T.RGE, T.W9


def tab(h: list, rows: list) -> list:
    return ["| " + " | ".join(h) + " |", "|" + "|".join("---" for _ in h) + "|"] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows] + [""]


def verified(rep: Path) -> str:
    from models_v2.s18 import w15_doc
    r = w15_doc.verified("UE", SimpleNamespace(rep=Path(rep)))
    return "не выполнена" if r == "не проводилась" else r


def _iv(lo, hi) -> str:
    return "[%s; %s]" % (n(lo), n(hi))


def _first(m: pd.DataFrame, verify: str) -> list:
    r = [(o.rid, o.hypothesis, "%s %%" % n(o.delta_pct), _iv(o.lo90_pct, o.hi90_pct), p(o.p_dm), p(o.p_holm10), p(o.p_N)) for o in m.itertuples() if o.rid in ("R1", "R2", "R3")]
    return (["Независимая проверка: %s." % verify, "", "Δ = 100·(Q_h − Q_b)/Q_b, минус — h лучше; интервал — 90 %% перцентильный блочный (B = %d), индивидуальный (поточечный); p DM — одностороннее «h лучше b»." % S.B, ""] +
            tab(["строка", "гипотеза", "Δ %", "90 %", "p DM", "p Холма-10 (а)", "p по N (б)"], r))


def _answers(a: pd.DataFrame) -> list:
    return [x for o in a.itertuples() for x in ("**%d. %s** %s: %s." % (o.q, o.question, o.branch, o.text), "")]


def _qlike(a: pd.DataFrame) -> list:
    q, d = a[a["item"] == "qlike"], a[a["item"] == "n_differ"]
    return (tab(["ряд", "QLIKE"], [(o.series, n(o.value, 6)) for o in q.itertuples()]) + ["Числа дат, где ряды различаются:", ""] + tab(["ряд", "от", "дат"], [(o.series, o.key, int(o.value)) for o in d.itertuples()]))


def _rows(m: pd.DataFrame) -> list:
    r = [(o.rid, o.hypothesis, o.series, o.base, n(o.qlike_h, 6), n(o.qlike_b, 6), n(o.delta_abs, 6), n(o.delta_pct), _iv(o.lo90_pct, o.hi90_pct), _iv(o.lo95_pct, o.hi95_pct), _iv(o.lo99_pct, o.hi99_pct)) for o in m.itertuples()]
    q = [(o.rid, p(o.p_dm), p(o.p_boot), p(o.p_holm10), p(o.p_N), p(o.p_spa_c), T.SAME if o.coincide else "") for o in m.itertuples()]
    return (["Интервалы — перцентильные блочные (B = %d), индивидуальные, поточечные; 90 %% — проектный уровень." % S.B, ""] + tab(["строка", "гипотеза", "h", "b", "QLIKE h", "QLIKE b", "Δ абс.", "Δ %", "90 %", "95 %", "99 %"], r) +
            ["Исходные и скорректированные p (односторонние «h лучше b»): семейство (а) — %s; семейство (б) — %s; p SPA — только у R1; p бутстрапа вторичен, вердикт по нему не строится." % (m["family_a"].iloc[0], m["family_b"].iloc[0]), ""] +
            tab(["строка", "p DM", "p бутстрапа", "p Холма-10 (а)", "p по N (б)", "p SPA", "примечание"], q))


def _bound(b: pd.DataFrame) -> list:
    st = lambda o: " / ".join("да" if getattr(o, "st_%s_%d" % (k, 3)) else "нет" for k in ("point", "sim", "search"))
    r = [(o.series, n(o.A_K2), _iv(o.A_K2_lo90, o.A_K2_hi90), n(o.A_K3), _iv(o.A_K3_lo90, o.A_K3_hi90), n(o.A_min), o.binding, n(o.L_min), n(o.LN_min), st(o)) for o in b.itertuples()]
    u = [(o.series, n(o.Aue_K2), _iv(o.Aue_K2_lo90, o.Aue_K2_hi90), n(o.Aue_K3), _iv(o.Aue_K3_lo90, o.Aue_K3_hi90), n(o.to3_pp), n(o.Aue_K2_2197), n(o.Aue_K3_2197), n(o.to3_pp_2197)) for o in b.itertuples() if o.series != RGE]
    return (["A_b = 100·(Q_W9 − Q_ряда)/Q_b, п.п.; границы — %s. Столбец «+3»: точка / одновременная нижняя 90 %% / с учётом поиска (N из ключа)." % b["caution"].iloc[0], ""] +
            tab(["ряд", "A_K2", "90 % A_K2", "A_K3", "90 % A_K3", "A_min", "связывает", "L_min", "L^N_min", "+3"], r) +
            ["Добавка сверх RG A^ue_b = 100·(Q_RG − Q_ряда)/Q_b (прямо из потерь), 90 %% интервал; «осталось» = 3 − A_min; три последних столбца — без 24.02.2022 (диагностика):", ""] +
            tab(["ряд", "A^ue K2", "90 %", "A^ue K3", "90 %", "осталось до +3, п.п.", "K2 (2197)", "K3 (2197)", "осталось (2197)"], u))


def _act(a: pd.DataFrame) -> list:
    g = lambda i, s, k: T._one(a, item=i, series=s, key=k)
    sig = [("дат x > 0", int(g("signal", "x", "x>0")["value"]))] + [("срабатываний %s (F ≠ RG)" % s, int(g("trigger", s, "F≠RG")["value"])) for s in (UX, UC, UK)]
    sig += [("срабатываний UE-x, метка RG «%s»" % k, "%d из %d" % (int(g("trigger_lab", UX, k)["value"]), g("trigger_lab", UX, k)["n"])) for k in T.GROUPS]
    gf = []
    for s in (UX, UC, UK):
        v = {k: g("good_false", s, k) for k in ("n_good", "n_false", "n_tie", "G+", "L-", "G+ - L-", "Q_RG - Q_s")}
        gf.append((s, int(v["n_good"]["value"]), int(v["n_false"]["value"]), int(v["n_tie"]["value"]), n(v["G+"]["value"], 6), n(v["G+"]["pp"], 4), n(v["L-"]["value"], 6), n(v["L-"]["pp"], 4), n(v["Q_RG - Q_s"]["pp"], 4)))
    ex = [(o.key, n(o.value, 6) if o.key not in ("n", "n_good", "n_false") else int(o.value), n(o.pp, 4)) for o in a[a["item"] == "exceed"].itertuples()]
    orr = [(o.key, n(o.value, 6) if o.key != "n_dates" and o.key != "n_trig" else int(o.value), n(o.pp, 4), o.note) for o in a[a["item"] == "or22"].itertuples()]
    z1 = [(o.key, o.n, n(o.value)) for o in a[a["item"] == "z1_link"].itertuples()]
    return (tab(["показатель", "значение"], sig) + ["Удачное повышение — срабатывание с l_ряда < l_RG; ложная тревога — l_ряда > l_RG; ничья — равенство. G⁺ = Σ_удачн (l_RG − l)/n, L⁻ = Σ_ложн (l − l_RG)/n; G⁺ − L⁻ = Q_RG − Q (тождество, 1e-12):", ""] +
            tab(["ряд", "удачных", "ложных", "ничьих", "G⁺", "G⁺, п.п. Q_RG", "L⁻", "L⁻, п.п. Q_RG", "Q_RG − Q, п.п."], gf) +
            ["Выходы выше обоих (F^UE-x > max(W9, DRe)); Σ (l_UE-x − l_UE-k)/n = Q_UE-x − Q_UE-k (тождество, 1e-12); удачные / ложные — по l_UE-x против l_UE-k:", ""] + tab(["показатель", "значение", "п.п. Q_RG"], ex) +
            ["22 даты Ж-306 — только объяснение, без p (даты выбраны задним числом):", ""] + tab(["показатель", "значение", "п.п. Q_RG", "заметка"], orr) +
            ["Связь входа x_d с z1 склада K (описание, без p; цель t⁺ не участвует):", ""] + tab(["показатель", "дат", "значение"], z1))


def _years(y: pd.DataFrame) -> list:
    out = []
    for b in (RGE, W9):
        per = [(o.key, o.n, n(o.delta_pct), n(o.contrib_pct, 4)) for o in y[(y["base"] == b) & (y["item"] == "period")].itertuples()]
        out += ["Годы и половины, UE-x против %s (период, дат, Δ %%, вклад в Δ в п.п.; Σ вкладов = Δ):" % b, ""] + tab(["период", "дат", "Δ %", "вклад, п.п."], per)
    day = [(o.base, n(o.delta_pct), n(o.value, 6), n(o.contrib_pct, 4), o.note) for o in y[y["item"] == "day_2022-02-24"].itertuples()]
    ci = [(o.rid, o.item, o.key, o.n, n(o.delta_pct), _iv(o.lo90_pct, o.hi90_pct), p(o.p_dm), o.n_trig, o.note) for o in y[y["item"].str.startswith("ci_")].itertuples()]
    nt = [(o.base, o.key, n(o.delta_pct), p(o.p_dm), o.note) for o in y[y["item"] == "no_top_g"].itertuples()]
    return (out + ["Вклад 24.02.2022 (по базам; QLIKE и п.п.):", ""] + tab(["база", "Δ %", "вклад QLIKE", "вклад п.п.", "заметка"], day) +
            ["Срезы R1, R2, R3: все даты, без 24.02.2022, без лучших для UE-x дат (свои даты, описание после ранжирования, не тест); срабатывания — UE-x ≠ RG-e:", ""] +
            tab(["строка", "срез", "ключ", "дат", "Δ %", "90 % интервал", "p DM", "срабатываний", "заметка"], ci) + ["Без лучших дат по каждой базе (ранжирование по результату):", ""] +
            tab(["база", "отброшено", "Δ %", "p DM", "заметка"], nt))


def _coef(c: pd.DataFrame) -> list:
    r = []
    for k, nm in (("beta_z", "β̂ в единицах z"), ("beta_x", "β̂/s_T в единицах x"), ("c_hat", "ĉ")):
        v = c[k].to_numpy(float)
        v = v[np.isfinite(v)]
        r.append((nm, len(v), n(np.median(v), 4) if len(v) else "—", n(v.min(), 4) if len(v) else "—", n(v.max(), 4) if len(v) else "—", int((v > 0).sum())))
    return (["Помесячные оценки по активным месяцам (`UE_COEF.csv`): число месяцев %d; нижняя граница была бы действующей в %d из них; срабатываний UE-x за все месяцы %d." % (len(c), int(c["low_would_bind"].sum()), int(c["n_trig"].sum())), ""] +
            tab(["величина", "месяцев", "медиана", "min", "max", "месяцев > 0"], r))


def _controls(m: pd.DataFrame) -> list:
    r = [(o.rid, o.hypothesis, "%s %%" % n(o.delta_pct), _iv(o.lo90_pct, o.hi90_pct), p(o.p_dm), p(o.p_holm10), p(o.p_N)) for o in m.itertuples() if o.rid in ("R2", "R3", "R9", "R10")]
    return ["R2 — выбор дней сверх постоянного повышения (UE-x против UE-c); R3 — окупаются ли выходы выше max(W9, DRe) (UE-x против UE-k); R9, R10 — польза самого повышения (UE-c, UE-k против RG-e). Только числа, вердикта нет.", ""] + tab(["строка", "гипотеза", "Δ %", "90 %", "p DM", "p Холма-10", "p по N"], r)


def _admit(a: dict) -> list:
    return tab(["поле ADMIT.json", "значение"], [(k, json.dumps(v, ensure_ascii=False)) for k, v in a.items() if not isinstance(v, dict) or k in ("fail", "cond", "conditions", "diag", "diagnostics")])


def report(res: dict, head: str) -> str:
    m = res["main"]
    r1 = T._one(m, rid="R1")
    L = ["**Результат R1 (H-UE:RG, UE-x против RG-e): %s. Δ = %s %%, 90 %% %s, p DM = %s, p по N = %s, p SPA = %s.**" % (r1["verdict_ue"], n(r1["delta_pct"]), _iv(r1["lo90_pct"], r1["hi90_pct"]), p(r1["p_dm"]), p(r1["p_N"]), p(r1["p_spa_c"])), ""]
    L += head.rstrip("\n").split("\n") + ["", "## Первая таблица: R1, R2, R3", ""] + _first(m, res["verify"])
    L += ["## Три ответа", ""] + _answers(res["answers"]) + ["## Абсолютная QLIKE всех рядов", ""] + _qlike(res["act"]) + ["## Строки R1–R10", ""] + _rows(m)
    L += ["## Добавка к преимуществу W9 над K2 и K3", ""] + _bound(res["bound"]) + ["## Срабатывания, выходы выше обоих, удачные и ложные", ""] + _act(res["act"])
    L += ["## Годы, 24.02.2022, без лучших дней", ""] + _years(res["years"]) + ["## Коэффициент β̂ по месяцам", ""] + _coef(res["coef"]) + ["## Контроли UE-c и UE-k", ""] + _controls(m)
    L += ["## Синтетический допуск (из ADMIT.json)", ""] + _admit(res["admit"])
    L += ["## Раскрытие просмотра", "", "Гипотеза возникла после просмотра Ж-306 (`OR_REPORT.md`, `OR_DAYS.csv`); правило RG выбрано после просмотра Ж-304. Даты Ж-306 в пилоте — только объяснение результата (строки «or22»), ни один параметр, порог или окно по ним не выбирался. "
          "Период 2022–2026 уже использован в Ж-304 и Ж-306; честной половины нет, чистая подвыборка возможна только на датах после 10.11.2026. Точечные значения UE до регистрации были неизвестны.", "",
          "N программы (%d, N_wide %d) — из ключа S.UE.registered; интервалы и p не учитывают выбор гипотезы после просмотра." % (res["N"], res["reg"]["n_wide"]), "", "## Независимая проверка", "", res["verify"], ""]
    return "\n".join(L + ["## Сверки до записи", ""] + ["- " + c for c in res["checks"]]) + "\n"


def scan_words(text: str) -> list:
    s = text.replace(T.PHRASE, "")                        # обязательная фраза содержит корень «подтвержд» — единственное допустимое место
    return [pat for pat in BANNED if re.search(pat, s, re.I)]


def _head_of(text: str) -> str | None:
    L = text.split("\n")
    i = next((k for k, s in enumerate(L) if s.startswith("# ")), None)
    if i is None:
        return None
    j = next(k for k, s in enumerate(L) if s == "" and k > i)
    return "\n".join(L[i:j]) + "\n"


def check(text: str, res: dict) -> list:
    bad = ["запрещено в отчёте: %s" % w for w in scan_words(text)]
    r1 = T._one(res["main"], rid="R1")["verdict_ue"]
    if not r1.endswith(T.PHRASE) or text.count(T.PHRASE) < 1:
        bad.append("вердикт R1 без фразы о просмотре")
    bad += ["ответ %d без фразы о просмотре" % o.q for o in res["answers"].itertuples() if not o.text.endswith(T.PHRASE)]
    q = {o.series: o.value for o in res["act"][res["act"]["item"] == "qlike"].itertuples()}
    for nm, k in (("RG-e", RGE), ("W9-U1n", W9)):
        if re.search("численно лучше " + nm, text, re.I) and not q[UX] < q[k]:
            bad.append("«численно лучше %s» при Q ≥ Q_%s" % (nm, nm))
    if re.search(r"цель\s*\+?\s*3", text, re.I) and "A_min" not in text:
        bad.append("«цель +3 п.п.» без числа A_min")
    k = text.find("\n|")
    if k < 0 or "Независимая проверка" not in text[:k] or res["verify"] not in text[:k]:
        bad.append("первая таблица без статуса независимой проверки")
    if _head_of(text) is None:
        return bad + ["нет заголовка «# …»"]
    if text != report(res, _head_of(text)):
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
    print("typed_numbers:", bad or "нет")
    sys.exit(1 if bad else 0)
