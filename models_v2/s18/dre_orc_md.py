"""DRe (Ж-306, раздел OR): отчёт `OR_REPORT.md` — текст генерируется из таблиц `OR_TABLE`, `OR_ZAPAS`, `OR_DAYS`; чисел, вписанных руками, нет; «Вывод» механический (доля нужного запаса ≤ 1 или > 1).
Публичное API: `report(head, res) -> str`; `res` — результат `dre_orc.compute` (table, zapas, days, thr, ties, base)."""
from __future__ import annotations

import numpy as np
import pandas as pd

SIGN = "расчёт задним числом (по фактической RV), не правило"
BORD = ("OR-c", "OR-i")
WORD = {"OR-c": "при переключении (OR-c, идеальный выбор одного из двух прогнозов)", "OR-i": "при промежуточном прогнозе (OR-i, лучший прогноз между W9 и DRe)"}
FEATS = ("a", "b", "c1", "c2", "d", "e", "f", "g", "h")


def n(x, d: int = 6) -> str:
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else ("%.*f" % (d, x)).replace(".", ",").replace("-", "−")


def tab(head: list, rows: list) -> list:
    return ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"] + ["| " + " | ".join(str(c).replace("|", "\\|") for c in r) + " |" for r in rows]


def _table(t: pd.DataFrame) -> list:
    rows = [("%s%s" % (o.series, " — " + SIGN if o.note else ""), n(o.q), n(o.A_K2, 4), n(o.A_K3, 4), n(o.dist_q_3), n(o.dist_pp_3, 4), n(o.dist_q_5), n(o.dist_pp_5, 4)) for o in t.itertuples()]
    return tab(["ряд", "QLIKE", "A_K2, п.п.", "A_K3, п.п.", "до +3: QLIKE", "до +3: п.п.", "до +5: QLIKE", "до +5: п.п."], rows)


def _need(z: pd.DataFrame, thr: dict) -> list:
    out, rows = [], []
    for b in BORD:
        s = z[z["border"] == b].set_index(["part", "label"])
        tot = s.loc[("all", "все даты"), "zapas_q"]
        for k in (3, 5):
            r = s.loc[("need", "+%d п.п." % k)]
            rows.append((b, "+%d" % k, n(thr[k]), n(r["need_q"]), n(tot), n(r["share_need"], 4), "≤ 1: запаса хватает" if r["share_need"] <= 1 else "> 1: запаса не хватает"))
    out += tab(["граница (%s)" % SIGN, "цель, п.п.", "порог Q", "нужно снять с RG, QLIKE", "весь запас z = Q_RG − Q_X", "доля нужного запаса", "итог"], rows)
    return out


def _decomp(z: pd.DataFrame) -> list:
    rows = []
    for b in BORD:
        s = z[(z["border"] == b) & (~z["part"].isin(["need"]))]
        for o in s.itertuples():
            rows.append((b, o.part, o.label, o.n, o.n_z_pos, n(o.zapas_q), n(o.share_of_zapas, 4), n(o.cover_need3, 4)))
    return tab(["граница", "часть", "метка", "дат", "дат с z > 0", "запас, QLIKE (Σz/N)", "доля всего запаса", "доля нужного для +3"], rows)


def _days(d: pd.DataFrame, b: str) -> list:
    s = d[d["border"] == b]
    rows = [(o.rank, o.d, o.t_plus, n(o.rv), n(o.W9), n(o.DRe), n(o.RG), n(o.F_X), o.regime_src, o.regime_label, n(o.l_RG), n(o.l_X), n(o.z)) for o in s.itertuples()]
    return tab(["№", "d", "t⁺", "RV", "W9", "DRe", "RG-e", "F граница", "режим RG", "метка RG", "l_RG", "l_X", "z"], rows)


def _feat(d: pd.DataFrame, b: str, base: dict) -> list:
    s, N = d[d["border"] == b], int(sum(base["a"].values()))
    rows = []
    for f in FEATS:
        for v, c in s["ft_" + f].value_counts().items():
            rows.append((f, v, int(c), "%s %%" % n(100.0 * c / len(s), 1), "%s %%" % n(100.0 * base[f].get(v, 0) / N, 1)))
    return tab(["признак", "значение", "дат из %d" % len(s), "доля", "доля по всем %d датам" % N], rows)


def _verdict(z: pd.DataFrame) -> list:
    out, yes = [], []
    for b in BORD:
        for k in (3, 5):
            sh = float(z[(z["border"] == b) & (z["part"] == "need") & (z["label"] == "+%d п.п." % k)]["share_need"].iloc[0])
            yes.append((b, k, sh <= 1.0))
            out.append("- +%d п.п. %s на этой истории: доля нужного запаса = %s → %s (%s)." % (k, WORD[b], n(sh, 4), "достижимы" if sh <= 1.0 else "недостижимы", SIGN))
    if not any(y for b, k, y in yes if k == 3):
        out.append("- Запаса недостаточно для +3 п.п. в обоих случаях: следующую доработку следует искать в самом прогнозе гибрида за пределами интервала W9–DRe (п. 4 блока Ж-306).")
    else:
        out.append("- Запас для +3 п.п. есть хотя бы в одном случае: даты, где RG упускает больше всего, и признаки этих дат — разд. 4–5 (`OR_DAYS.csv`).")
    return out


def report(head: list, res: dict) -> str:
    t, z, d, base = res["table"], res["zapas"], res["days"], res["base"]
    L = ["# OR — границы достижимого качества W9 / DRe / RG-e (Ж-306)", ""] + head + ["", "Обе идеальные строки (OR-c, OR-i) — %s; фактическая RV использована только для оценки границ." % SIGN, "",
        "Пороги Q для +3 / +4 / +5 п.п. из полной точности: %s." % "; ".join("%s" % n(v, 12) for v in res["thr"].values()), "", "## 1. Итоговая таблица", ""] + _table(t) + [
        "", "A_b = 100·(Q_W9 − Q)/Q_b; расстояние = Q − Q_порог (QLIKE) или k − min(A_K2, A_K3) (п.п.); плюс — до цели не хватает, минус — цель пройдена.", "", "## 2. Запас после RG и доля нужного запаса", ""] + _need(z, res["thr"]) + [
        "", "Доля нужного запаса = (Q_RG − Q_порог)/(Q_RG − Q_X); > 1 — граница не достигает цели.", "", "## 3. Разложение запаса: годы по t⁺, 2022 год, 22 даты с наибольшим z", ""] + _decomp(z) + [""]
    for i, b in enumerate(BORD):
        L += ["## 4.%d. 22 даты с наибольшим z у %s (%s)" % (i + 1, b, SIGN), ""] + _days(d, b) + [""]
    L += ["## 5. Признаки этих дат (a–h, `dre_dx_feat`, известны к выпуску d)", ""]
    for b in BORD:
        L += ["**%s**" % b, ""] + _feat(d, b, base) + [""]
    L += ["## 6. Сверки", ""] + ["- %s." % t for t in res["ties"]] + ["", "## 7. Вывод", ""] + _verdict(z) + [""]
    return "\n".join(L)
