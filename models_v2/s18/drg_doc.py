"""RG (Ж-305; `STAT_PLAN.md` разд. 5, 10): отчёт `RG_REPORT.md` — только из таблиц (`res`), чисел, вписанных в генератор, нет; сканеры запретов и вписанных чисел.
Публичное API: `report(res, head) -> str`; `verified(rep_dir) -> str` (статус проверки из `VERIFY_STATUS.csv`, последняя строка команды RG действует; № 206); `scan_words(text) -> list`;
`check(text, res) -> list` (запреты + отчёт = пересборке из таблиц, т. е. подмена числа ловится); `typed_numbers(path=None) -> list` (числовые константы в коде генератора). Самопроверка: `python3 -W ignore -m models_v2.s18.drg_doc`."""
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
from models_v2.s18 import drg_eval_t as T

V = "rg-report-1"
BANNED = (r"подтвержд", r"замен\w*\s+(DRe|W9-U1n|S-RCK)", r"рекорд", r"новый метод", r"кандидат на выпуск", r"на новых данных", r"победител", r"(сумм|разност)\w*\s+Δ")
ALLOWED_INT = {0, 1, 2, 3, 4, 5, 6, 8}


def n(x, d: int = 3) -> str:
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else ("%.*f" % (d, x)).replace(".", ",").replace("-", "−")


def p(x) -> str:
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else ("%.4f" % x).replace(".", ",")


def tab(h: list, rows: list) -> list:
    return ["| " + " | ".join(h) + " |", "|" + "|".join("---" for _ in h) + "|"] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows] + [""]


def verified(rep: Path) -> str:
    from models_v2.s18 import w15_doc
    r = w15_doc.verified("RG", SimpleNamespace(rep=Path(rep)))
    return r


def _main(m: pd.DataFrame) -> list:
    r = [(o.hypothesis, o.series, o.base, n(o.qlike_h, 6), n(o.qlike_b, 6), n(o.delta_abs, 6), n(o.delta_pct), "[%s; %s]" % (n(o.lo90_pct), n(o.hi90_pct)), "[%s; %s]" % (n(o.lo95_pct), n(o.hi95_pct)),
          "[%s; %s]" % (n(o.lo99_pct), n(o.hi99_pct))) for o in m.itertuples()]
    q = [(o.hypothesis, p(o.p_dm), p(o.p_boot), p(o.p_holm8), p(o.p_N), p(o.p_spa_c)) for o in m.itertuples()]
    return (["Δ = 100·(Q_h − Q_b)/Q_b, минус — h лучше; интервалы — перцентильные блочные (B = %d), индивидуальные, поточечные; 90 %% — проектный уровень." % S.B, ""] +
            tab(["строка", "h", "b", "QLIKE h", "QLIKE b", "Δ абс.", "Δ %", "90 %", "95 %", "99 %"], r) +
            ["Исходные и скорректированные p (односторонние «h лучше b»): семейство (а) — %s; семейство (б) — %s; p SPA — только у R1; p бутстрапа вторичен, вердикт по нему не строится." % (m["family_a"].iloc[0], m["family_b"].iloc[0]), ""] +
            tab(["строка", "p DM", "p бутстрапа", "p Холма-8 (а)", "p по N (б)", "p SPA"], q))


def _bound(b: pd.DataFrame) -> list:
    r = [(o.series, n(o.A_K2), "[%s; %s]" % (n(o.A_K2_lo90), n(o.A_K2_hi90)), n(o.A_K3), "[%s; %s]" % (n(o.A_K3_lo90), n(o.A_K3_hi90)), n(o.A_min), o.binding, n(o.L_min), n(o.LN_min),
          "%s / %s / %s" % tuple("да" if getattr(o, "st_%s_%d" % (k, c)) else "нет" for k, c in (("point", 3), ("sim", 3), ("search", 3)))) for o in b.itertuples()]
    s = b[b["series"] == T.RGE].iloc[0]
    sw = [(k, n(s["Asw_%s" % k]), "[%s; %s]" % (n(s["Asw_%s_lo90" % k]), n(s["Asw_%s_hi90" % k])), n(s["Asw_%s_2197" % k])) for k in ("K2", "K3")]
    return (["A_b = 100·(Q_W9 − Q_ряда)/Q_b, п.п.; границы — %s. Статусы порога +3 п.п. (точка / одновременная нижняя 90 %% / с учётом поиска) — столбец «+3»." % s["caution"], ""] +
            tab(["ряд", "A_K2", "90 % A_K2", "A_K3", "90 % A_K3", "A_min", "связывает", "L_min", "L^N_min", "+3: точка / одновр. / поиск"], r) +
            ["Добавка переключателя A^sw_b = 100·(Q_DRe − Q_RGe)/Q_b (прямо из потерь), 90 %% интервал; последний столбец — без 24.02.2022:", ""] + tab(["бустинг", "A^sw, п.п.", "90 %", "без 24.02.2022"], sw))


def _years(y: pd.DataFrame) -> list:
    d = y[(y["base"] == T.W9) & y["item"].eq("period")]
    per = [(o.key, o.n, n(o.delta_pct), n(o.contrib_pct, 4)) for o in d.itertuples()]
    day = [(o.base, n(o.delta_pct), n(o.value, 6), n(o.contrib_pct, 4), o.note) for o in y[y["item"] == "day_2022-02-24"].itertuples()]
    ci = [(o.base, o.item, o.key, o.n, n(o.delta_pct), "[%s; %s]" % (n(o.lo90_pct), n(o.hi90_pct)), p(o.p_dm), o.active_w9, o.active_dre) for o in y[y["item"].str.startswith("ci_")].itertuples()]
    nt = [(o.base, o.key, n(o.delta_pct), p(o.p_dm), o.note) for o in y[y["item"] == "no_top_g"].itertuples()]
    return (["Годы и половины, RG-e против W9-U1n (период, дат, Δ %, вклад в Δ в п.п.; Σ вкладов = Δ):", ""] + tab(["период", "дат", "Δ %", "вклад, п.п."], per) +
            ["Вклад 24.02.2022 (по базам; вклад в единицах QLIKE и в п.п.):", ""] + tab(["база", "Δ %", "вклад QLIKE", "вклад п.п.", "заметка"], day) +
            ["Срезы R1 (база DRe) и R2 (база W9): все даты, без 24.02.2022, без лучших для RG-e дат (описание после ранжирования, не тест); активные даты — RG-e ≠ W9 и RG-e ≠ DRe:", ""] +
            tab(["база", "срез", "ключ", "дат", "Δ %", "90 % интервал", "p DM", "активных (≠ W9)", "активных (≠ DRe)"], ci) +
            ["Без лучших дат по каждой базе (ранжирование по результату):", ""] + tab(["база", "отброшено", "Δ %", "p DM", "заметка"], nt))


def _regime(g: pd.DataFrame) -> list:
    r = [(o.regime, o.sign_class, o.n, o.n_active_dre, o.n_rge_eq_dre, n(o.c_dre_pp_w9, 4), n(o.c_rge_pp_w9, 4), n(o.c_sw_pp_dre, 4), n(o.qc_w9, 6), n(o.qc_dre, 6), n(o.qc_rge, 6)) for o in g.itertuples()]
    return (["Вклады в п.п. Q_W9 (DRe, RG-e) и в п.п. Q_DRe (переключатель); «QLIKE» — Σ потерь клетки / n. Знак — по поправке DRe; верхний квинтиль |a| — по активным датам DRe (описание, не PIT). Без p.", ""] +
            tab(["режим RV_d", "знак поправки", "дат", "активных DRe", "RG-e = DRe", "c DRe", "c RG-e", "c перекл.", "QLIKE W9", "QLIKE DRe", "QLIKE RG-e"], r))


def _admit(a: dict) -> list:
    rows = [(k, json.dumps(v, ensure_ascii=False)) for k, v in a.items() if not isinstance(v, dict) or k in ("fail", "cond", "conditions", "diag", "diagnostics")]
    return tab(["поле ADMIT.json", "значение"], rows)



def report(res: dict, head: str) -> str:
    m, b, y, g, t = res["main"], res["bound"], res["years"], res["regime"], res["ties"]
    r1 = m.iloc[0]
    L = ["**Результат R1 (H-RG:DRe, RG-e против постоянной W15-DRe): %s. Δ = %s %%, 90 %% [%s; %s], p DM = %s, p по N = %s, p SPA = %s.**" % (r1["verdict_rg"], n(r1["delta_pct"]), n(r1["lo90_pct"]), n(r1["hi90_pct"]), p(r1["p_dm"]), p(r1["p_N"]), p(r1["p_spa_c"])), ""]
    L += head.rstrip("\n").split("\n") + ["", "## Абсолютная QLIKE всех рядов", ""]
    q = t[t["item"] == "qlike"]
    L += tab(["ряд", "QLIKE"], [(o.series, n(o.value, 6)) for o in q.itertuples()])
    dq = t[t["item"] == "n_differ"]
    L += ["Числа дат, где ряды различаются:", ""] + tab(["ряд", "от", "дат"], [(o.series, o.base, int(o.value)) for o in dq.itertuples()])
    L += ["## Строки R1–R8", ""] + _main(m) + ["## Добавка к преимуществу W9 над K2 и K3", ""] + _bound(b)
    L += ["## Годы, 24.02.2022, без лучших дней", ""] + _years(y) + ["## Таблица «режим RV дня выпуска × знак поправки»", ""] + _regime(g)
    L += ["## Контроли RG-r и RG-s", "", "Строки R6 (RG-r против DRr), R7 (RG-e против RG-r), R8 (RG-e против RG-s) — в таблице строк выше; направление R7 и R8 — «RG-e лучше контроля». Только числа, вердикта нет.", ""]
    L += ["## Синтетический допуск (из ADMIT.json)", ""] + _admit(res["admit"])
    L += ["## Раскрытие просмотра", "", "До правила просмотрены вклады групп восьми признаков (a–h), известных в момент выпуска (Ж-304, `DX_T4.csv`); правило RG — признак f, группа «RV_d верх»; выбрано после просмотра на тех же %d датах. "
          "Период 2022–2026 уже использован при сравнении признаков и остаётся частью разведочного анализа; чистой подвыборки нет. Точечные Δ и добавки главных строк известны до регистрации; новое — интервалы, p, контроли, таблица режимов, годы." % int(r1["n"]), "",
          "N программы (%d) — из ключа S.RG.registered; интервалы и p не учитывают выбор правила после просмотра." % res["N"], "", "## Независимая проверка", "", res["verify"], ""]
    L += ["## Сверки до записи", ""] + ["- " + c for c in res["checks"]]
    return "\n".join(L) + "\n"


def scan_words(text: str) -> list:
    s = text.replace(T.PHRASE, "")                        # обязательная фраза R1 содержит корень «подтвержд» — единственное допустимое место
    return [pat for pat in BANNED if re.search(pat, s, re.I)]


def check(text: str, res: dict) -> list:
    bad = ["запрещено в отчёте: %s" % w for w in scan_words(text)]
    r1 = res["main"].iloc[0]["verdict_rg"]
    if not r1.endswith(T.PHRASE) or text.count(T.PHRASE) < 1:
        bad.append("вердикт R1 без фразы о просмотре")
    t = res["ties"]
    q = t[t["item"] == "qlike"].set_index("series")["value"]
    if re.search("численно лучше W9-U1n", text, re.I) and not q[T.RGE] < q[T.W9]:
        bad.append("«численно лучше W9-U1n» при Q ≥ Q_W9")
    if text != report(res, _head_of(text)):
        bad.append("отчёт ≠ пересборке из таблиц")
    return bad


def _head_of(text: str) -> str:
    L = text.split("\n")
    i = next(k for k, s in enumerate(L) if s.startswith("# "))
    j = next(k for k, s in enumerate(L) if s == "" and k > i)
    return "\n".join(L[i:j]) + "\n"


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
    assert scan_words("гипотеза подтверждена") and scan_words("новый метод") and not scan_words("значимо; " + T.PHRASE)
    print("typed_numbers:", bad or "нет")
    sys.exit(1 if bad else 0)
