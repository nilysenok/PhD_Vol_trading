"""DRe, раздел DX (Ж-304): отчёт `DX_REPORT.md` — текст генерируется из таблиц T1–T5; чисел, вписанных руками, в тексте нет (кроме объявленных договорённостей без чисел-результатов).
Публичное API: `report(head, tabs, ident, ties) -> str`."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.s18 import dre_dx_feat as FE


def f(x, d: int = 3) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "—"
    s = "%.*f" % (d, x)
    if float(s) == 0.0:
        s = s.lstrip("-")
    return s.replace(".", ",").replace("-", "−")


def md(df: pd.DataFrame, cols: list) -> list:
    """cols: (колонка, заголовок, формат) — формат int / число знаков / str."""
    esc = lambda s: str(s).replace("|", "\\|")  # noqa: E731  (вертикальная черта внутри ячейки)
    out = ["| " + " | ".join(esc(h) for _, h, _ in cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for r in df.itertuples(index=False):
        d = r._asdict()
        out.append("| " + " | ".join(esc(d[c]) if k == "s" else (str(int(d[c])) if k == "i" else f(d[c], k)) for c, _, k in cols) + " |")
    return out


C_GRP = [("n", "дат", "i"), ("mean_abs_pct", "ср. |поправка|, %", 3), ("med_abs_pct", "мед. |поправка|, %", 3), ("share_d_pos", "доля d>0", 3), ("share_e_pos", "доля e>0", 3),
         ("q_w9", "Q W9", 4), ("q_dre", "Q DRe", 4), ("q_drr", "Q DRr", 4), ("contrib_dre", "вклад DRe, п.п.", 3), ("contrib_drr", "вклад DRr, п.п.", 3)]


def _extremes(t4: pd.DataFrame) -> list:
    out = []
    for fe in FE.FEATURES:
        g = t4[t4["feature"] == fe]
        hi, lo = g.loc[g["contrib_dre"].idxmax()], g.loc[g["contrib_dre"].idxmin()]
        up = "наибольший положительный вклад (DRe увеличивает ошибку) — «%s», %s п.п. (дат %d)" % (hi["value"], f(hi["contrib_dre"]), hi["n"]) if hi["contrib_dre"] > 0 else "групп с положительным вкладом нет"
        dn = "наибольший отрицательный (DRe помогает) — «%s», %s п.п. (дат %d)" % (lo["value"], f(lo["contrib_dre"]), lo["n"]) if lo["contrib_dre"] < 0 else "групп с отрицательным вкладом нет"
        out.append("- %s: %s; %s." % (fe, up, dn))
    return out


def report(head: list, tabs: dict, ident: dict, ties: list) -> str:
    t1, t2, t3, t4, t5 = (tabs[k] for k in ("t1", "t2", "t3", "t4", "t5"))
    o = ["# DRe — разведочный разбор поправки к W9 (раздел DX, Ж-304)", ""] + head + ["",
         "**Разведочный разбор, на изученной истории, выбор после просмотра. Не тест, не кандидат. Новые даты не читались; ничего не переобучалось.**", "",
         "## Договорённости (толкования задания)",
         "- Вклад группы в Δ % = 100·Σ(L_DRe − L_W9)/(n·Q_W9), n и Q_W9 — по всем датам; плюс — DRe увеличивает ошибку, минус — помогает. Σ по группам = Δ % всего (проверено).",
         "- Величина поправки в % = 100·|e^a − 1|, a = ln F_DRe − ln F_W9. «Дата» — пара (d, t⁺); год — год t⁺.",
         "- T4(h): «после неторгового разрыва» — разрыв между сессиями d (календарный зазор с предыдущей сессией > 1 дня: понедельник, праздник); разрыв перед t⁺ не рассматривался.",
         "- T4(c): два признака — c1 (согласие знаков a и b) и c2 (терциль |a − b|, расширяющееся окно). Терцили (b, c2, f) — по датам строго до d, не менее 60 значений, иначе «мало истории».",
         "- T4(g): сумма d_t = L_W9 − L_DRe по 20 последним закрытым парам (t⁺ ≤ d), включая неактивные даты.",
         "- T5: группа выключается, если её вклад в Δ % положителен (DRe там увеличивает ошибку). Это выбор группы после просмотра: потолок, не тест. Колонки oos_* — честная половина: группы выбраны по t⁺ < 2022-01-01, эффект — на t⁺ ≥ 2022.",
         "", "Сверки: " + "; ".join(ties), "", "Тождества Σ вкладов = Δ %%: максимальное расхождение %s п.п. по %d проверкам." % ("%.2e" % max(ident.values()), len(ident)), "",
         "## T1 — направление поправки (все даты и по годам)", ""]
    g = t1[t1["period"] == "all"]
    o += md(g, [("group", "группа", "s")] + C_GRP) + ["", "По годам (вклад в Δ % всего, п.п.; DRe / DRr; дат):", ""]
    yrs = t1[t1["period"] != "all"]
    for per in sorted(yrs["period"].unique()):
        r = yrs[yrs["period"] == per].set_index("group")
        o.append("- %s: %s; всего %s / %s п.п., дат %d" % (per, "; ".join("%s: %s / %s (%d)" % (k, f(r.loc[k, "contrib_dre"]), f(r.loc[k, "contrib_drr"]), r.loc[k, "n"]) for k in FE.LABELS["a"]),
                                                          f(r.loc["все", "contrib_dre"]), f(r.loc["все", "contrib_drr"]), r.loc["все", "n"]))
    o += ["", "Таблица по годам (средняя |поправка|, доля d>0, Q) — `DX_T1.csv`.", "", "## T2 — величина поправки (квинтили |a| среди активных дат × направление)", ""]
    o += md(t2, [("quintile", "кв.", "i"), ("direction", "направление", "s"), ("lo_abs_pct", "от, %", 3), ("hi_abs_pct", "до, %", 3)] + C_GRP[:1] + C_GRP[3:4] + C_GRP[8:])
    o += ["", "## T3 — исход против направления (описание после факта, не признак)", ""]
    o += md(t3, [("direction", "направление", "s"), ("outcome", "исход", "s")] + C_GRP[:1] + C_GRP[3:4] + C_GRP[8:])
    o += ["", "## T4 — признаки, известные в момент выпуска d", ""]
    o += md(t4, [("feature", "признак", "s"), ("value", "значение", "s"), ("n", "дат", "i"), ("n_active", "активных", "i"), ("share_d_pos", "доля d>0", 3), ("share_d_pos_active", "доля d>0 (активные)", 3),
                 ("contrib_dre", "вклад DRe, п.п.", 3), ("contrib_drr", "вклад DRr, п.п.", 3)])
    o += ["", "Экстремальные значения по признакам (по вкладу DRe):", ""] + _extremes(t4)
    o += ["", "## T5 — потолок разведки (выбор групп после просмотра; не тест, не кандидат)", ""]
    o += md(t5, [("feature", "признак", "s"), ("disabled_all", "выключено (вся история)", "s"), ("n_disabled", "дат", "i"), ("delta_pct_dre", "Δ % DRe", 3), ("delta_pct_off_to_w9", "Δ %, F=W9 в группах", 3),
                 ("delta_pct_off_to_drr", "Δ %, F=DRr в группах", 3)])
    o += ["", "Честная половина (группы выбраны по t⁺ < 2022-01-01, эффект на t⁺ ≥ 2022: изменение Δ % всего в п.п., минус = лучше, плюс = выключение отняло выигрыш DRe; вклад DRe на 2022+ в колонке):", ""]
    o += md(t5, [("feature", "признак", "s"), ("disabled_half", "выключено (до 2022)", "s"), ("n_disabled_half", "дат", "i"), ("oos_contrib_dre_2022plus", "вклад DRe 2022+", 3),
                 ("oos_dDelta_off_to_w9", "изменение Δ %, F=W9", 3), ("oos_dDelta_off_to_drr", "изменение Δ %, F=DRr", 3)])
    return "\n".join(o) + "\n"
