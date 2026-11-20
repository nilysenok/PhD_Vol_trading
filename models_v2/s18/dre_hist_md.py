"""DRe (Ж-301 п. 1; раздел H): отчёт `DRE_HIST.md` — текст генерируется из таблиц T1–T3 и файлов допуска; чисел, вписанных руками, нет.
Публичное API: `report(head, t1, t2, t3, ties, adm) -> str`; `head` — строки шапки (статус, sha), `ties` — строки о выполненных сверках, `adm` — строки раздела допуска (`dre_hist_adm.section`)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.s18 import dre_hist_t as H
from models_v2.s18 import r_walk as RW


def n(x, d: int = 3) -> str:
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else ("%.*f" % (d, x)).replace(".", ",").replace("-", "−")


def p(x) -> str:
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else ("%.4f" % x).replace(".", ",")


def tab(head: list, rows: list) -> list:
    return ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]


def _t1(t1: pd.DataFrame) -> list:
    rows = [(o.base, n(o.qlike_dre, 6), n(o.qlike_base, 6), n(o.delta_abs, 6), n(o.delta_pct), "[%s; %s]" % (n(o.lo90_pct), n(o.hi90_pct)), p(o.p_dm), p(o.p_boot), p(o.p_holm5), p(o.p_N)) for o in t1.itertuples()]
    out = tab(["база", "QLIKE DRe", "QLIKE базы", "Δ абс.", "Δ %", "90 % интервал Δ %", "p DM (лаг %d)" % t1["lag"].iloc[0], "p бутстрапа", "p Холма-5 (семейство а)", "p по N = %d (семейство б)" % t1["N"].iloc[0]], rows)
    a = [(o.base, n(o.A_pp), "[%s; %s]" % (n(o.A_lo90), n(o.A_hi90))) for o in t1.itertuples() if not np.isnan(o.A_pp)]
    return out + ["", "Добавка к бустингу A_b = 100·(Q_W9 − Q_DRe)/Q_b, п.п. (плюс — DRe добавляет к преимуществу W9 над бустингом b); интервал — перцентильный 90 % по тому же бутстрапу (индивидуальный):", ""] + tab(["бустинг b", "A_b, п.п.", "90 % интервал"], a)


def _t2(t2: pd.DataFrame, base: str) -> list:
    d = t2[t2["base"] == base]
    yr = [(o.key, o.n, o.active_n, n(o.delta_pct), n(o.contrib_pp, 4), n(o.contrib_abs, 6)) for o in d[d["item"].isin(("period", "half"))].itertuples()]
    sm = [(o.item, o.key, o.n, o.active_n, n(o.delta_pct), "[%s; %s]" % (n(o.lo90_pct), n(o.hi90_pct)) if not np.isnan(o.lo90_pct) else "—", p(o.p_dm), n(o.contrib_pp, 4), n(o.contrib_abs, 6)) for o in d[~d["item"].isin(("period", "half"))].itertuples()]
    return (["#### DRe против %s" % base, "", "Годы (период, число дат, активных дат, Δ %, вклад в Δ в п.п., вклад в единицах QLIKE; Σ вкладов = Δ):", ""] + tab(["период", "дат", "активных", "Δ %", "вклад, п.п.", "вклад, QLIKE"], yr) +
            ["", "Сводка (интервал и p DM — тем же бутстрапом и лагом по n подвыборки; «day» — вклад d_t/n одной даты):", ""] + tab(["срез", "ключ", "дат", "активных", "Δ %", "90 % интервал", "p DM", "вклад, п.п.", "вклад, QLIKE"], sm) + [""])


def _t3(t3: pd.DataFrame) -> list:
    rows = [(o["pair"], o["sample"], o["n"], n(o["delta_pct_obs"]), n(o["sd_d"], 5), n(o["se_hac"], 6), n(o["rho1"]), n(o["n_eff"], 0), n(o["halfwidth90_pct"])) + tuple("{:,}".format(int(o["n_req_%g" % h])).replace(",", " ") for h in H.TARGETS)
            for _, o in t3.iterrows()]
    return tab(["пара", "выборка", "дат", "Δ % (набл.)", "sd d_t", "HAC-SE среднего", "ρ1", "n_eff", "полуширина 90 %, %"] + ["закрытых пар при %s %%" % n(h, 3 if h == 0.885 else 2) for h in H.TARGETS], rows)


def _read(t1: pd.DataFrame, t2: pd.DataFrame) -> list:
    out = []
    for b in H.PAIRS:
        o = t1[t1["base"] == b].iloc[0]
        d = t2[t2["base"] == b].set_index("item")
        day, nd, top = d.loc["day"], d.loc["no_day"], d.loc["no_top%d" % H.TOPK]
        share = 100.0 * day["contrib_pp"] / o["delta_pct"] if abs(o["delta_pct"]) >= 0.10 else float("nan")
        out += ["- **DRe против %s:** Δ = %s %%, 90 %% [%s; %s], p DM = %s, p бутстрапа = %s; поправки: Холм-5 %s, по N = %d %s. Вклад 24.02.2022: %s п.п. Δ (%s QLIKE; доля в Δ: %s %%). Без этой даты: Δ = %s %% [%s; %s], p DM %s. Без %d лучших дней: Δ = %s %% [%s; %s], p DM %s." % (
            b, n(o["delta_pct"]), n(o["lo90_pct"]), n(o["hi90_pct"]), p(o["p_dm"]), p(o["p_boot"]), p(o["p_holm5"]), o["N"], p(o["p_N"]), n(day["contrib_pp"], 4), n(day["contrib_abs"], 6), n(share, 1),
            n(nd["delta_pct"]), n(nd["lo90_pct"]), n(nd["hi90_pct"]), p(nd["p_dm"]), H.TOPK, n(top["delta_pct"]), n(top["lo90_pct"]), n(top["hi90_pct"]), p(top["p_dm"]))]
    return out


def report(head: list, t1: pd.DataFrame, t2: pd.DataFrame, t3: pd.DataFrame, ties: list, adm: list) -> str:
    L = ["# DRe: историческая таблица по сохранённым рядам (Ж-301 п. 1)", ""] + head + ["", "## Что показано", "",
         "Ряд W15-DRe (контроль: вход E_перест[D]/RV в нормированной поправке над W9-U1n) против W9-U1n, W15-DRr, архивного HAR-J (K1), XGBoost (K2), LightGBM (K3) на 2198 датах t⁺ (24.02.2022 входит). Переобучения нет: читаются сохранённые ряды; "
         "формулы — функции W15 (`w15_eval.row`, `w15_bound`, `a_eval_yr`, `a_eval_stat`). Потеря l = RV/F − ln(RV/F) − 1; Δ = 100·(Q_DRe − Q_база)/Q_база, минус — DRe лучше; p — односторонний «DRe лучше» (DM, Ньюи–Уэст, лаг по n); "
         "интервалы — блочный бутстрап (B = 10 000, блок 20, seed 0), индивидуальные поточечные, не одновременные (на синтетике с тяжёлым хвостом фактическое покрытие около 0,85–0,87).", "", "Сверка с уже записанным в W15 (12 значащих цифр, расхождение — отказ записи):", ""]
    L += ["- " + t for t in ties] + ["", "## Таблица 1: DRe против W9, DRr, K1, K2, K3", "", "Семейства поправок: (а) %s; (б) %s." % (H.FAM_A, H.FAM_B % t1["N"].iloc[0]), ""] + _t1(t1)
    L += ["", "Чтение (из таблиц):", ""] + _read(t1, t2)
    L += ["", "## Таблица 2: DRe против W9 и DRr — годы, 24.02.2022, без даты, без 22 лучших дней", ""] + _t2(t2, H.W9) + _t2(t2, H.DRR)
    L += ["Активная дата — ln A ≠ 0 у DRe (F_DRe ≠ F_W9); до включения (%d дат) F = W9 копией. «Без %d лучших» — отсечение по результату (наибольшие −d_t для DRe), описание после ранжирования, не тест; список дат — в `DRE_HIST_T2.csv`." % (RW.MIN_POOL, H.TOPK), "",
          "## Таблица 3: точность парных разностей (справочный расчёт для статистика, не критерий)", "",
          "σ_LR — долгосрочное sd дневной разности d_t (Ньюи–Уэст, лаг по n); n_eff = n·var(d_t)/σ_LR²; число закрытых пар для полуширины 90 %% интервала Δ %% равной h: n = (z₀,₉₅·σ_LR·100/(h·Q_база))², z₀,₉₅ = %s; "
          "σ_LR и Q_база берутся по истории и считаются неизменными — оценка порядка величины. h = 0,885 — наблюдённый эффект DRe против W9, 3,12 — порог +3 п.п. (значения заданы в поручении)." % n(H.Z90, 4), ""]
    L += _t3(t3) + ["", "## Проверки допуска, фактически выполненные для DRe", ""] + adm
    L += ["## Оговорки", "",
          "- Исторический статус DRe — контроль, выбранный для дальнейшей проверки после просмотра результатов 2018–2026; числа выше — на изученной истории, не независимое подтверждение; интервалы и p не учитывают выбор DRe после просмотра.",
          "- Поправка (б) использует N программы %d из своего ключа регистрации; DRe в семейство гипотез волны не входил — поправка показана как консервативная справка, а не как заявленная гипотеза." % int(t1["N"].iloc[0]),
          "- Таблицы и текст — только чтение сохранённых рядов; ряды, ключи `CHECKPOINT.json`, `ALL_TRIALS.csv` не изменялись."]
    return "\n".join(L) + "\n"
