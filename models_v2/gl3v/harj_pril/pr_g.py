"""HARJ-PRIL, `P_g_filtr.md`: фильтр больших прогнозов — правило (код `harj_centr.ct_dvizhok.filt`, карточка круга 12, `FILTR/PRAVILO_FILTRA.md`), доля замен по горизонтам и годам, QLIKE без замен. Источники — `ITOG2/PERIOD_FILTR.csv`, `PERIOD_FILTR_GODA.csv`."""
from __future__ import annotations

import inspect

from models_v2.gl3v.harj_centr import ct_dvizhok as CD, ct_spec as CS

from . import pr_fmt as F, pr_src as R

FILE = "P_g_filtr.md"
PER = {"до 2025": "до 2025", "янв–фев 2026": "янв–фев 26", "до 03.02.2026": "до 03.02.26"}
YEAR_HEAD = ["год", "строк", "замен", "замен, %", "с ф.", "без"]


def rule_lines() -> list:
    """Правило дословно из источников: docstring `filt`, п. 3–5 раздела 4 `PRAVILO_FILTRA.md`, п. 1 правила карточки круга 12 (порог `k_up`)."""
    code = inspect.getdoc(CD.filt).replace("\n", " ")
    p4 = [x.replace("**", "") for x in R.section("FILTR/PRAVILO_FILTRA.md", "4. ПРАВИЛО") if x[:2] in ("3.", "4.", "5.")]
    card = next(x for x in R.section("CENTR/K12/KARTOCHKA.md", "Правило выбора") if x.startswith("1. "))
    k = card[card.index("порог фильтра"):].split(")")[0] + ")"
    if len(p4) != 3:
        raise KeyError("PRAVILO_FILTRA.md: нет п. 3–5 раздела 4")
    return [f"Правило (код `ct_dvizhok.filt`): {code}", "Из `FILTR/PRAVILO_FILTRA.md`, раздел 4 (написано для шкалы корня `sqrt` — п. 5 ниже к базовой не относится; правило базовой — следующий абзац): " + " ".join(p4),
            f"Порог (`CENTR/K12/KARTOCHKA.md`, правило выбора, п. 1): {k}; у базовой множитель 1,25 (имя клетки: U125).", base_rule()]


def base_rule() -> str:
    """Правило базовой — как в коде: λ и k_up — из имени версии (`ct_spec.key_of_id`)."""
    lam, _, _, k = CS.key_of_id(R.BASE)
    n = lambda x: f"{x:g}".replace(".", ",")  # noqa: E731
    return (f"Правило базовой: шкала формы z = RV^{n(lam)} (λ = {n(lam)}, не корень); lo = min, hi = max, mean — среднее цели обучения бумаги на якоре в этой шкале. Замена, если ŷ не конечен, ŷ < lo или ŷ > {n(k)} · hi (границы две: нижняя lo и верхняя {n(k)} · hi). "
            f"Значение замены — mean; в единицах RV F = mean^(1/{n(lam)}) = mean^{n(round(1 / lam, 4))}, не квадрат. Замены по границам отдельно в пакете не считаются: ряд ŷ до фильтра не сохранён (нужен новый прогон).")


def per_rows(f) -> list:
    rows = []
    for h in R.H:
        for _, r in f[f["h"] == h].iterrows():
            rows.append([f"h{h} {PER[r['период']]}", str(int(r["прогнозов"])), str(int(r["замен"])), F.num(r["доля_замен_%"]), F.num(r["М17_с_фильтром"]), F.num(r["М17_без_замен_А"])])
    return rows


def year_rows(g, h: int) -> list:
    out = []
    for _, r in g[g["h"] == h].iterrows():
        y = str(r["год"])
        out.append(["янв–фев 26" if "янв" in y else y, str(int(r["строк"])), str(int(r["замен"])), F.num(r["доля_замен_%"]), F.num(r["М17_с_фильтром"]), F.num(r["М17_без_замен_А"])])
    return out


def concl_year(g, h: int) -> str:
    s = g[(g["h"] == h) & g["год"].astype(str).str.fullmatch(r"20\d\d")]
    top = s.loc[s["доля_замен_%"].idxmax()]
    zero = int((s["замен"] == 0).sum())
    return f"На h{h} больше всего замен в {top['год']} году ({int(top['замен'])} из {int(top['строк'])} строк, {F.num(top['доля_замен_%'])} %), в {zero} из {len(s)} лет замен нет."


def build() -> str:
    d = F.Doc("г", "Приложение (г): фильтр больших прогнозов", [R.STATUS, "Источники: `docs/plany/harj/ITOG2/PERIOD_FILTR.csv`, `PERIOD_FILTR_GODA.csv`. «Замен, %» — замены / все строки ряда (включая rv ≤ 0); «с ф.» — М17 базовой с фильтром; «без» — М17 без замен фильтра там, где ŷ > 0 (замена остаётся только для ŷ ≤ 0 и не конечных; вариант «А» пакета).", R.BUILD])
    for ln in rule_lines():
        d.para(ln)
    f, g = R.csv("ITOG2/PERIOD_FILTR.csv"), R.csv("ITOG2/PERIOD_FILTR_GODA.csv")
    a = f[f["период"] == "до 2025"].set_index("h")
    d.table("Замены фильтра и QLIKE без замен по горизонтам и периодам", ["h, период", "строк", "замен", "замен, %", "с ф.", "без"], per_rows(f),
            "Доля замен за 2017–2025 — " + ", ".join(f"{F.num(a.loc[h, 'доля_замен_%'])} % на h{h}" for h in R.H) + f"; без замен QLIKE на h1 равен {F.num(a.loc[1, 'М17_без_замен_А'])} против {F.num(a.loc[1, 'М17_с_фильтром'])} с фильтром.")
    for h in R.H:
        d.table(f"Замены и QLIKE без замен по годам, горизонт h{h}", YEAR_HEAD, year_rows(g, h), concl_year(g, h))
    return d.text()
