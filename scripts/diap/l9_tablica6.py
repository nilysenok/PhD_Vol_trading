"""L9: таблицы 6 и 6б — Шарп без каждой бумаги. Основной ряд ставки — ключевая по датам вступления в силу; рядом Шарп при ряде диссертации.
Все числа — из l6_spravochnye."""
import re
from decimal import Decimal

from l9_format import fmt, md_table, stroka

RAVNYE = "ravnye_vesa_W1_EW"


def _bez(sp, strat, period, skhema, bumaga):
    return stroka(sp, tip="bez_bumagi", period=period, strategiya=strat, skhema=skhema, isklyucheno=bumaga)


def _skhemy(strat):
    if strat == "S5":
        return [("ravnye_vesa_W1_EW", "равные веса", "ravnye_17"),
                ("pechat_W2_InvVol", "схема печати", "baza_skhema_pechati")]
    return [("ravnye_vesa_W1_EW", "равные веса = схема печати", "ravnye_17")]


def tablica6(dannye, strat, nomer, podpis, periody, n):
    """Шарп без каждой бумаги по очереди; полужирным — бумага с наибольшим падением Шарпа периода 1 (основная схема, основной ряд).
    На каждую схему три столбца: Шарп при основном ряду, изменение (к базе того же ряда), Шарп при ряде диссертации."""
    sp = dannye["l6_spravochnye"]
    skhemy = _skhemy(strat)
    zag = ["Исключённая бумага"]
    for _, pn in periody:
        for _, nm, _ in skhemy:
            zag += [f"{pn}: {nm}, Шарп (ключевая ставка)", f"{pn}: {nm}, изменение", f"{pn}: {nm}, Шарп (ряд диссертации)"]
    baza = [f"Без исключений (все {n} бумаг)"]
    for p, _ in periody:
        for sk, _, tip in skhemy:
            b = stroka(sp, tip=tip, period=p, strategiya=strat, skhema=sk)
            baza += [fmt(b["sharpe_stavka"], 3), "—", fmt(b["sharpe_stavka_ryad_dissertacii"], 3)]
    tick = [r["isklyucheno"] for r in sp if r["tip"] == "bez_bumagi" and r["period"] == periody[0][0]
            and r["strategiya"] == strat and r["skhema"] == skhemy[0][0]]
    osn_sk, osn_p = skhemy[-1][0], periody[0][0]
    hudshaya = min(tick, key=lambda b: Decimal(_bez(sp, strat, osn_p, osn_sk, b)["delta"]))
    padenie = Decimal(_bez(sp, strat, osn_p, osn_sk, hudshaya)["delta"]) < 0
    st = [baza]
    for b in tick:
        row = [b]
        for p, _ in periody:
            for sk, _, _ in skhemy:
                r = _bez(sp, strat, p, sk, b)
                row += [fmt(r["sharpe_stavka"], 3), fmt(r["delta"], 3, False, True), fmt(r["sharpe_stavka_ryad_dissertacii"], 3)]
        if padenie and b == hudshaya:
            row = [f"**{c}**" for c in row]
        st.append(row)
    out = [f"### Таблица {nomer}. {podpis}", "", *md_table(zag, st), ""]
    if padenie:
        d = _bez(sp, strat, osn_p, osn_sk, hudshaya)["delta"]
        out.append(f"Наибольшее падение Шарпа {strat} при исключении одной бумаги (период 1, {skhemy[-1][1]}, ключевая ставка): {hudshaya}, "
                   f"{fmt(d, 3, False, True)}; строка выделена.")
    else:
        out.append(f"Шарп {strat} периода 1 ни без одной бумаги не падает.")
    return out + _bez_pozicij(sp, strat, periody) + [""]


def _bez_pozicij(sp, strat, periody):
    """Фраза про бумаги без позиций: изменение Шарпа — только от делителя (из пометки справочной таблицы)."""
    chasti, pr = [], None
    for p, pn in periody:
        rows = [r for r in sp if r["tip"] == "bez_bumagi" and r["period"] == p and r["strategiya"] == strat
                and r["skhema"] == RAVNYE and r["primechanie"].startswith("бумага без позиций")]
        if rows:
            chasti.append(f"{pn.lower()}: {', '.join(r['isklyucheno'] for r in rows)}")
            pr = pr or rows[0]
    m = pr and re.search(r"от делителя (\d+) вместо (\d+).*× (\d+/\d+) даёт ([\d.]+)", pr["primechanie"])
    if not m:
        return []
    t = (f"Бумаги без позиций ({'; '.join(chasti)}): при их исключении Шарп меняется только от делителя {m[1]} вместо {m[2]}; "
         f"тот же портфель, умноженный на {m[3]}, даёт тот же Шарп (без {pr['isklyucheno']}, равные веса: {fmt(m[4], 3)}).")
    return [t + (f" У бумаг без позиций Шарп меняется только из-за пересчёта весов на оставшиеся бумаги (при равных весах — делитель {m[1]} "
                 f"вместо {m[2]}; в схеме печати множитель свой в каждом году); результат самих сделок не меняется." if strat == "S5" else "")]
