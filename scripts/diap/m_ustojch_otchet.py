"""M7 (дополнено M8c): отчёт листа собирается из таблиц командой `python3 scripts/diap/m_ustojch.py --otchet`; цифры и состав пар —
только из таблиц (m_period2, m_hvost, m_ustojch_*), поэтому после смены пары отчёт не устаревает. Текст про исполнение сигнала в
исходном коде и список отступлений — постоянный; всё, что зависит от пары, — из таблиц. Даты и время в отчёт не пишутся: те же таблицы
дают те же байты (`--check` сверяет и отчёт)."""
import io

import numpy as np
import pandas as pd

ROLI = {"luchshij_po_mere": "лучшая по мере", "vybran_po_2018_2021": "выбраны по 2018–2021"}
ZAGOLOVOK = "# M7 (дополнено M8c). Второй период, хвост и устойчивость лучших вариантов — собрано командой, не вручную"
ISHODNOE_KOD = (
    "Решение на баре t принимается по `close[t]` и исполняется по `close[t]`: `scripts/diap/legacy_c22a4b3/s5_rerun.py:457` и `:469` "
    "(`cp = ±1.0; ep = close[t]`), `s5s6_rerun.py:371`, `:379`; позиция бара t зарабатывает `ln(close[t+1]/close[t])`: "
    "`strategies_walkforward_v4_1.py:1178` (`log_ret[:-1] = np.log(close[1:] / …)`) и `:1442` (`pos_arr[bar] * log_ret[bar]`); то же — "
    "`docs/plany/diap/L1_INVENTAR.md:304-305`. То есть исходное исполнение — по закрытию дня сигнала d. Таблица 7 сдвигает на один бар "
    "позже: позиция[t] := позиция[t−1] (на первом баре 0), доходность бара t = позиция[t]·ln(C[t+1]/C[t]), комиссия — по новому ряду позиций.")


def chislo(x, n=3):
    """Число с десятичной запятой и знаком «−»; пусто (NaN) — «—»."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{x:.{n}f}".replace("-", "−").replace(".", ",")


def procent(x, n=0):
    return "—" if x is None or pd.isna(x) else f"{x * 100:.{n}f} %".replace(".", ",")


def tablicy(teksty):
    """{имя: DataFrame} из текстов таблиц."""
    return {k: pd.read_csv(io.StringIO(t), dtype={"hash": str}) for k, t in teksty.items()}


def varianty(t):
    """[(рол, стратегия, круг, номер, хэш)] в порядке таблицы period2 (без повторов)."""
    d = t["period2"].drop_duplicates(["rol", "strategiya", "nomer"])
    return [(r.rol, r.strategiya, int(r.krug), int(r.nomer), r.hash) for r in d.itertuples()]


def metka(v):
    return f"{v[1]} №{v[3]}"


def vybrat(d, v, **uslovie):
    """Единственная строка таблицы d для варианта v с условиями (столбец == значение)."""
    m = (d["rol"] == v[0]) & (d["strategiya"] == v[1]) & (d["nomer"] == v[3])
    for k, x in uslovie.items():
        m &= d[k] == x
    r = d[m]
    assert len(r) == 1, (v, uslovie, len(r))
    return r.iloc[0]


def _period(t, v, pechat):
    d = t["period2"]
    r = d[(d["rol"] == v[0]) & (d["nomer"] == v[3]) & (d["strategiya"] == v[1])]
    return r[r["period"].str.startswith("печать")].iloc[0] if pechat else r[r["period"].str.startswith("период 2")].iloc[0]


def tablica_periodov(t, vs):
    s = ["| вариант | 1. Шарп: печать → до 03.02.2026 | мера: печать → до 03.02.2026 | 2. хвост: доходность, входы, бумаг торговало |",
         "|---|---|---|---|"]
    for v in vs:
        p, p2, h = _period(t, v, True), _period(t, v, False), vybrat(t["hvost"], v)
        s.append(f"| {metka(v)} ({ROLI[v[0]]}) | {chislo(p.sharpe_ew)} → {chislo(p2.sharpe_ew)} | {chislo(p.mera_strategii)} → "
                 f"{chislo(p2.mera_strategii)} | {chislo(h.dohodnost_torgovaya_pct)} %, {int(h.vhodov)}, {int(h.bumag_torgovalo)} |")
    return s


def tablica_ustojchivosti(t, vs):
    s = ["| вариант | 3. Шарп по годам | 4. без бумаги: по всем / по торговавшим (выше нуля) | 5. сдвиг параметров, только изменившие "
         "результат | 6. бутстрап: доля выше нуля (блочный / по дням, среднее по 5 зёрнам), 5–95 % блочного | 7. исполнение на d+1 |",
         "|---|---|---|---|---|---|"]
    for v in vs:
        g = t["gody"][(t["gody"]["rol"] == v[0]) & (t["gody"]["nomer"] == v[3]) & (t["gody"]["strategiya"] == v[1])]
        b = vybrat(t["bez_bumagi"], v, tip="svodka")
        sd = vybrat(t["sdvig"], v, tip="svodka")
        bs, bp = vybrat(t["butstrap"], v, metod="stacionarnyj"), vybrat(t["butstrap"], v, metod="prostoj")
        e0, e1 = (vybrat(t["ispolnenie"], v, ispolnenie=x) for x in ("исходное (по закрытию дня сигнала)", "по закрытию дня d+1"))
        s.append(
            f"| {metka(v)} | {' / '.join(chislo(x) for x in g.sharpe_ew)} | {chislo(b.sharpe_min)} … {chislo(b.sharpe_max)}, выше нуля "
            f"{int(b.vyshe_nulya)} из {int(b.iz)} / {chislo(b.torg_sharpe_min)} … {chislo(b.torg_sharpe_max)}, выше нуля "
            f"{int(b.torg_vyshe_nulya)} из {int(b.bumag_torgovalo)} торговавших | {chislo(sd.izm_sharpe_mediana)} "
            f"[{chislo(sd.izm_sharpe_min)} … {chislo(sd.izm_sharpe_max)}], выше нуля {procent(sd.izm_dolya_sharpe_vyshe_nulya)}; "
            f"изменили {int(sd.chislo_izmenivshih)}, не изменили {int(sd.chislo_neizmenivshih)} | "
            f"{procent(bs.dolya_vyshe_nulya_5_zeren)} / {procent(bp.dolya_vyshe_nulya_5_zeren)}; {chislo(bs.sharpe_p05, 2)} … "
            f"{chislo(bs.sharpe_p95, 2)} | {chislo(e0.sharpe_ew)} → {chislo(e1.sharpe_ew)} |")
    return s


def tablica_sdelok(t, vs):
    s = ["| вариант | входов | бумаг торговало | доход всего (портфель), % | крупнейшая сделка (по бумаге) | её доля в доходе | Шарп без неё | "
         "Шарп без двух крупнейших | доля прибыльных сделок |", "|---|---|---|---|---|---|---|---|---|"]
    for v in vs:
        r = vybrat(t["sdelki"], v)
        dolya = procent(r.dolya_dohoda_krupnejshej_sdelki) if pd.notna(r.dolya_dohoda_krupnejshej_sdelki) else f"— ({r.pometka})"
        s.append(f"| {metka(v)} | {int(r.vhodov)} | {int(r.bumag_torgovalo)} | {chislo(r.dohod_vsego_pct)} | "
                 f"{r.krupnejshaya_sdelka or '—'} | {dolya} | {chislo(r.sharpe_bez_krupnejshej_sdelki)} | "
                 f"{chislo(r.sharpe_bez_dvuh_krupnejshih)} | {procent(r.dolya_pribylnyh_sdelok)} |")
    return s


def chto_vidno(t, vs):
    """Механические выводы из таблиц: Шарп выше нуля, знак без крупнейшей сделки, знак при исполнении на d+1, доля бутстрапа."""
    def spisok(usl):
        return ", ".join(metka(v) for v in vs if usl(v)) or "нет"
    pech = {v: _period(t, v, True).sharpe_ew for v in vs}
    sd = {v: vybrat(t["sdelki"], v) for v in vs}
    d1 = {v: vybrat(t["ispolnenie"], v, ispolnenie="по закрытию дня d+1").sharpe_ew for v in vs}
    bs = {v: vybrat(t["butstrap"], v, metod="stacionarnyj").dolya_vyshe_nulya_5_zeren for v in vs}
    return [
        f"- Шарп печати выше нуля: {spisok(lambda v: pech[v] > 0)}.",
        f"- Шарп выше нуля в печати и не выше нуля без крупнейшей сделки: "
        f"{spisok(lambda v: pech[v] > 0 and sd[v].sharpe_bez_krupnejshej_sdelki <= 0)}.",
        f"- Шарп выше нуля в печати и не выше нуля при исполнении на d+1: {spisok(lambda v: pech[v] > 0 and d1[v] <= 0)}.",
        "- Доля повторов блочного бутстрапа с Шарпом выше нуля (среднее по 5 зёрнам): "
        + "; ".join(f"{metka(v)} — {procent(bs[v])}" for v in vs) + ".",
        "- Хвост 2026 — только смотреть, выводов из него не делается; Шарп за него не выводится.",
    ]


def otstupleniya(t, vs):
    bez = ", ".join(f"{metka(v)} — {int(vybrat(t['sdvig'], v, tip='svodka').chislo_bez_zameny)}" for v in vs)
    h = t["hvost"].iloc[0]
    return [
        "1. ↺ **Соседи в сдвиге параметров.** Числовой параметр — следующее и предыдущее значение среди конфигураций ступени, у которых "
        "все остальные поля равны (сетка ступени управления — объединение веток atr/pivot/vwap, не произведение); соседа нет — "
        "конфигурация остаётся. Нечисловой (строка, bool, поле со значением None) — «другое значение k»: k-е из остальных значений по "
        "порядку, если такая конфигурация есть в сетке, иначе остаётся. Сдвиги без единой замены показаны в таблице и в прежние столбцы "
        f"сводки не входят (`chislo_bez_zameny`: {bez}).",
        "2. ↺ **Сводка сдвигов — только по изменившим результат (M8c, замечание круга 3).** Столбец `izmenil` = «да», если сдвиг изменил "
        "хотя бы один из шести показателей (порог 1e-9). Честная сводка — столбцы `izm_*`, `chislo_izmenivshih`, `chislo_neizmenivshih` "
        "справа; прежние столбцы сводки (`sharpe_mediana` …) оставлены как были (считают и сдвиги без изменений, поэтому их медиана "
        "тянется к исходному Шарпу). Откат: читать прежние столбцы.",
        "3. ↺ **«Без бумаги»** — отдельная сводка по торговавшим бумагам (`torgovala` = «да»: ненулевые позиции в периоде): удаление "
        "бумаги без позиций лишь меняет делитель портфеля. Прежние столбцы сводки (по всем бумагам) оставлены.",
        f"4. ↺ **Торговая доходность хвоста** = сумма по {int(h.sessij)} датам средней по бумагам чистой доходности (после комиссии "
        "0,05 % за сторону), в процентах. Доходность последнего бара (03.02.2026) равна нулю (цены на 04.02 нет); бар 30.12.2025 "
        "(цена 05.01.2026) относится к периоду печати (Д-011, толкование 1).",
        "5. ↺ Части прогона читаются своим кодом (формат `m_krug.zapisat_chast`: `i0`, `pos`, `karta`), а не импортом `m_krug.py`. "
        "Позиции, собранные заново по карте выбора, сверены с позициями части на каждом варианте (`m_ustojch_sdvig.sverit_bazu`).",
        "6. Число входов в году — входы из нуля внутри года, первый бар бумаги не считается (`l2_yadro.per_ticker_stats`); сумма по годам "
        "равна `vhodov_vsego` периода печати. **Сделка** — отрезок ненулевой позиции одного знака (разворот делит отрезок), доход — сумма "
        "чистой дневной доходности отрезка после комиссии (`l2_sdelki.journal`); даты сделки — вход и последний бар в позиции.",
        "7. Бутстрап: доля выше нуля — также среднее по пяти зёрнам (зерно таблицы и четыре следующих), чтобы число не зависело от одного зерна.",
    ]


def sobrat(teksty):
    """Текст отчёта листа по текстам таблиц (словарь как у m_ustojch.postroit)."""
    t = tablicy(teksty)
    vs = varianty(t)
    pary = "; ".join(f"**{ROLI[r]}** — " + " × ".join(f"{v[1]} №{v[3]} (круг {v[2]}, хэш `{v[4]}`)" for v in vs if v[0] == r)
                     for r in ROLI if any(v[0] == r for v in vs))
    p = t["bez_bumagi"][t["bez_bumagi"]["tip"] == "bumaga"]
    n = int(p["bumag_v_portfele"].iloc[0]) + 1
    pr = _period(t, vs[0], True)
    s = [ZAGOLOVOK, "", "## Отступления (первой строкой, до выводов)", *otstupleniya(t, vs), "",
         f"Варианты (из `tables/m_pary.csv` и `m_vybor_po_validacii.csv`): {pary}. Лучшая по мере пара выбрана по близости к цели на "
         "2022–2025, то есть по тому же периоду, на котором здесь считается устойчивость: цифры лучшей пары — потолок, не результат. "
         "Вариант «выбраны по 2018–2021» выбран без взгляда на тест.", "",
         "## Команда и проверка",
         "`python3 scripts/diap/m_ustojch.py` пишет восемь таблиц (`m_period2`, `m_hvost`, `m_ustojch_gody`, `_bez_bumagi`, `_sdvig`, "
         "`_butstrap`, `_ispolnenie`, `_sdelki`); `--check` — пересчёт и побайтная сверка таблиц и этого отчёта (`OK`); `--otchet` — "
         "собирает этот файл из таблиц; `--sverka-reestr` — разность с реестром попыток (≤ 1e-6); `--daty` — максимальные даты. "
         "Модули: `m_ustojch.py`, `m_ustojch_varianty.py`, `m_ustojch_stat.py`, `m_ustojch_sdvig.py`, `m_ustojch_sdelki.py`, "
         "`m_ustojch_otchet.py`. Гейты — `GATES_M7.md`, `GATES_M8c.md`.", "",
         "## Как исполняется сигнал в исходном коде", ISHODNOE_KOD, "",
         f"## Таблицы (период печати {pr.data_nachala} — {pr.data_konca}; ставка — ключевая по датам вступления; комиссия 0,05 %; "
         f"Шарп — портфель, равные веса по {n})", *tablica_periodov(t, vs), "",
         "Остальные пять показателей периода 2 — в `m_period2.csv`. Хвост — только смотреть.", "",
         *tablica_ustojchivosti(t, vs), "",
         "## Вклад отдельных сделок (`m_ustojch_sdelki.csv`)", *tablica_sdelok(t, vs), "",
         "Доход всего — как он входит в доходность портфеля равных весов (сумма доходов сделок / число бумаг); доход крупнейшей сделки "
         "в тексте — по бумаге. Доля больше 100 %, когда прочие сделки в сумме убыточны.", "",
         "## Что видно (механически из таблиц)", *chto_vidno(t, vs), "",
         "## Реестр гейтов",
         "См. `GATES_M7.md`, `GATES_M8c.md`. Данные после 03.02.2026 не читались, `test_locked/` и `.env` не открывались; в реестр "
         "попыток ничего не писалось, новых вариантов отбора нет.", ""]
    return "\n".join(s)
