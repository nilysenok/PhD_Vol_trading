"""K10, круг 6: таблицы KRUG_6*.csv из результатов `krug6_schet.schitat` и текст `KRUG_6_itog.md`. Определения — KRUG_6_opredeleniya.md (записаны до счёта)."""
import json

import numpy as np
import pandas as pd

from . import dvizhok, krug2_tablicy as kt, krug3_tablicy as kt3, krug_tablicy, tri_ispolneniya as isp
from .krug6_varianty import N_POPYTOK, SMESHENIE

PROSHLAYA_LUCHSHAYA = "X07"          # лучший невырожденный кругов 1–3 (93,119837 % при закрытии d, KRUG_3.csv); число читается из файла
ISPOLN = ("zakrytie_d", "otkrytie_d1", "zakrytie_d1")


def tablica_kruga(varianty, res, chestnost, vse):
    """21 строка: попытки 187–207, столбцы как в KRUG_3.csv (+ «вырожденный»)."""
    return kt.pometit_vyrozhdennye(krug_tablicy.tablica_kruga(varianty, res, chestnost, vse, smeshenie=SMESHENIE))


def svodka(df):
    """По исполнениям: лучший невырожденный, лучший по букве правил, число вырожденных, медианы по вариантам круга и по невырожденным."""
    out = []
    for ispoln, g in df.groupby("ispolnenie", sort=False):
        n = g[g.vyrozhdennyj == "нет"].sort_values(["mera_pct", "popytka"])
        a = g.sort_values(["mera_pct", "popytka"]).iloc[0]
        med = lambda x: float(x.median()) if len(x) else float("nan")
        out.append({"ispolnenie": ispoln, "luchshij_nevyrozhdennyj": n.iloc[0].variant if len(n) else "нет", "mera_pct": n.iloc[0].mera_pct if len(n) else float("nan"),
                    "planka": n.iloc[0].planka if len(n) else "нет", "luchshij_s_vyrozhdennymi": a.variant, "mera_s_vyrozhdennymi_pct": a.mera_pct, "vyrozhdennyh": int((g.vyrozhdennyj == "да").sum()),
                    "mediana_mery_7_pct": med(g.mera_pct), "mediana_sharpe_S1_7": med(g.S1_sharpe_izbytochnyj), "mediana_sharpe_S2_7": med(g.S2_sharpe_izbytochnyj),
                    "mediana_mery_nevyrozhd_pct": med(n.mera_pct), "mediana_sharpe_S1_nevyrozhd": med(n.S1_sharpe_izbytochnyj), "mediana_sharpe_S2_nevyrozhd": med(n.S2_sharpe_izbytochnyj)})
    return pd.DataFrame(out)


def tablica_parametrov(v, res):
    """Набор до 50 комбинаций (Q01–Q06) — как в круге 1; Q07 — строка на клетку: число комбинаций, порог p, число сигналов, самый частый сигнал, доля, наибольший Шарп."""
    if v.top:
        return krug_tablicy.tablica_parametrov(v, res)
    rows = []
    for e in range(3):
        for (sid, t, g), x in sorted(res[(v.nomer, e)]["vybory"].items()):
            sg, rg, eg = dvizhok.seti(sid)
            ks, na_signal = np.asarray(x["ks"], int), len(rg) * len(eg)
            chisla = np.bincount(ks // na_signal, minlength=len(sg))
            i = int(np.argmax(chisla))
            rows.append({"variant": v.nomer, "ispolnenie": isp.ISPOLNENIYA[e], "strategiya": sid, "bumaga": t, "god": g, "n_kombinacij": len(ks), "procent_verhnih_p": x["procent"],
                         "n_signalov": int((chisla > 0).sum()), "signal_modalnyj": json.dumps(sg[i], ensure_ascii=False), "dolya_modalnogo_signala": chisla[i] / len(ks),
                         "max_sredn_sharpe_trekh_let": float(np.max(x["ocenki"]))})
    return pd.DataFrame(rows)


def _f2(r):
    return f"{r.S1_sharpe_izbytochnyj:.2f} / {r.S2_sharpe_izbytochnyj:.2f}"


def _perc(p, nomer, ispoln):
    r = p[(p.variant == nomer) & (p.ispolnenie == ispoln)].iloc[0]
    return f"S1 {r.perc_S1_sharpe:.1f} %, S2 {r.perc_S2_sharpe:.1f} %, мера {r.perc_mera:.1f} %"


def _perc_kratko(p, nomer, ispoln):
    r = p[(p.variant == nomer) & (p.ispolnenie == ispoln)].iloc[0]
    return f"{nomer} (S1 {r.perc_S1_sharpe:.0f} %, S2 {r.perc_S2_sharpe:.0f} %, мера {r.perc_mera:.0f} %)"


def itog(df, sv, protiv, dsr, proshlaya, kvantili, data, luchshij, n_disp=150):
    """Текст KRUG_6_itog.md. proshlaya — мера X07 (93,119837), kvantili — строка W13 (столбцы *_q05, *_q95) при закрытии d, luchshij — номер лучшего невырожденного или None,
    n_disp — число попыток, по которым считалась дисперсия порога DSR."""
    L = [f"# Круг 6 — итог (счёт {data})", "", f"Варианты Q01–Q07, попытки {SMESHENIE + 1}–{N_POPYTOK}; всего попыток после круга — **{N_POPYTOK}** (число по карточке; круги 4–5 считаются параллельно, здесь не используются). Определения — `KRUG_6_opredeleniya.md`.", ""]
    L += ["## Таблица вариантов (по возрастанию меры при закрытии d)", "", kt.chitaemaya(df), ""]
    e0 = df[df.ispolnenie == ISPOLN[0]]
    if luchshij is None:
        return "\n".join(L + ["Невырожденных вариантов при закрытии d нет — лучший не определён; таблицы лучшего не писались.", ""])
    b = {e: df[(df.variant == luchshij) & (df.ispolnenie == e)].iloc[0] for e in ISPOLN}
    r = b[ISPOLN[0]]
    L += ["## Лучший невырожденный (закрытие d, основное)", "",
          f"**{r.variant} {r.imya}**: мера {r.mera_pct:.2f} % (планка {r.planka}); Шарп S1 {r.S1_sharpe_izbytochnyj:.3f} / S2 {r.S2_sharpe_izbytochnyj:.3f}; экспозиция {r.S1_ekspoziciya_pct:.2f} % / {r.S2_ekspoziciya_pct:.2f} %.",
          f"Против {proshlaya:.2f} % ({PROSHLAYA_LUCHSHAYA}, круг 3): " + (f"**улучшение** на {proshlaya - r.mera_pct:.2f} п.п." if r.mera_pct < proshlaya else f"**улучшения нет** (на {r.mera_pct - proshlaya:.2f} п.п. хуже)") + ".",
          f"При открытии d+1: мера {b[ISPOLN[1]].mera_pct:.1f} % (планка {b[ISPOLN[1]].planka}, {_f2(b[ISPOLN[1]])}, вырожд.: {b[ISPOLN[1]].vyrozhdennyj}); при закрытии d+1: {b[ISPOLN[2]].mera_pct:.1f} % "
          f"(планка {b[ISPOLN[2]].planka}, {_f2(b[ISPOLN[2]])}, вырожд.: {b[ISPOLN[2]].vyrozhdennyj}). Планка лучшего по основному исполнению: {r.planka}; ту же планку при d+1 "
          + ("проходит." if all(b[e].planka == r.planka for e in ISPOLN[1:]) else "не проходит (первая строка отчёта по PRAVILA)."), ""]
    L += ["## Медианы (`KRUG_6_svodka.csv`)", "", "| исполнение | лучший невырожд. (мера, %) | медиана меры, % (7 / невырожд.) | медиана Шарпа S1 (7 / невырожд.) | медиана Шарпа S2 (7 / невырожд.) |", "|---|---|---|---|---|"]
    for s in sv.itertuples():
        L.append(f"| {s.ispolnenie} | {s.luchshij_nevyrozhdennyj} ({s.mera_pct:.1f}) | {s.mediana_mery_7_pct:.1f} / {s.mediana_mery_nevyrozhd_pct:.1f} | "
                 f"{s.mediana_sharpe_S1_7:.3f} / {s.mediana_sharpe_S1_nevyrozhd:.3f} | {s.mediana_sharpe_S2_7:.3f} / {s.mediana_sharpe_S2_nevyrozhd:.3f} |")
    sd = sv.iloc[0]
    otn = lambda m: f"на {abs(m - r.mera_pct):.1f} п.п. {'ниже' if r.mera_pct < m else 'выше'}"
    L += ["", f"Лучшая мера ({r.mera_pct:.1f} %) при закрытии d {otn(sd.mediana_mery_7_pct)} медианы по 7 вариантам ({sd.mediana_mery_7_pct:.1f} %) и {otn(sd.mediana_mery_nevyrozhd_pct)} медианы по невырожденным ({sd.mediana_mery_nevyrozhd_pct:.1f} %).", ""]
    L += ["## Против случайного контроля W13 (`KRUG_6_protiv_sluchajnogo.csv`, 200 повторов, перцентиль)", "", f"Квантили W13 при закрытии d (5 % … 95 %): Шарп S1 {kvantili['S1_sharpe_q05']:.2f} … {kvantili['S1_sharpe_q95']:.2f}, S2 {kvantili['S2_sharpe_q05']:.2f} … {kvantili['S2_sharpe_q95']:.2f}.", ""]
    L += [f"- {r.variant}, {e}: {_perc(protiv, r.variant, e)}" for e in ISPOLN]
    L += ["- остальные варианты при закрытии d: " + "; ".join(_perc_kratko(protiv, x.variant, ISPOLN[0]) for x in e0.itertuples() if x.variant != r.variant), ""]
    d = dsr[(dsr.variant == r.variant) & (dsr.ispolnenie == ISPOLN[0])]
    L += [f"## Поправка на число попыток (`KRUG_6_luchshij_dsr.csv`, N = {N_POPYTOK}, закрытие d)", ""]
    L += [f"{x.variant} {x.strategiya}: Шарп {x.sharpe:.3f}, интервал 95 % [{x.ci95_nizh:.2f}; {x.ci95_verh:.2f}], порог SR0 {x.porog_SR0_god:.2f}, DSR {x.DSR:.3f}" for x in d.itertuples()]
    L += [f"Дисперсия порога — по {n_disp} попыткам из {N_POPYTOK} (попыток кругов 4–5 при счёте нет), число попыток в формуле — {N_POPYTOK}.", ""]
    ok = e0[e0.vyrozhdennyj == "нет"]
    L += ["## Сбылось ли ожидание карточки", "",
          f"- «Лучшая невырожденная мера между 85 и 105 %» — **{'да' if 85 <= r.mera_pct <= 105 else 'нет'}**: {r.mera_pct:.1f} %.",
          "- «Формальное улучшение (ниже 93,1 %) будет означать Шарп обеих стратегий выше 0,14» — " + (f"**{'да' if min(r.S1_sharpe_izbytochnyj, r.S2_sharpe_izbytochnyj) > 0.14 else 'нет'}**: {_f2(r)}." if r.mera_pct < proshlaya else "улучшения нет — пункт не применим."),
          f"- «Планку ±20 % не проходит ни один» — **{'да' if (df.planka == 'нет').all() else 'нет'}**: {int((df.planka == 'нет').sum())} из {len(df)} «нет».",
          f"- «Число попыток» — {N_POPYTOK}. Невырожденных при закрытии d: {len(ok)} из {len(e0)}.", "",
          "## Оговорки", "", "- Выбор «лучшего» идёт по тому же периоду 2022–2025, на котором показывается; из 207 попыток наименьшая мера завышена в пользу найденного.",
          "- Определения вариантов, показателей при дробных позициях (`KRUG_1_opredeleniya.md`, п. 5) и вырожденных — записаны до счёта; не менялись.", ""]
    return "\n".join(L)
