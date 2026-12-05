"""Текст OTCHET_TIK.md по форме владельца (X-011 «В следующем отчёте», X-012 «две картины рядом»); формулировки собираются из чисел."""
from __future__ import annotations

from . import otchet_krugi as K, otchet_obshchaya as G0, otchet_odnost as O, otchet_x019 as X
from .consts import OWN_NAMES
from .otchet_metrika import otkl
from .otchet_svodka_csv import TITLES, by_b
from .otchet_vybor import n_inputs
from .otchet_tablicy import HS, huzhe_txt, num, pc, pct

NO = "нет в csv"
SHORT = {"A": "А", "B": "Б", "obshchaya_osn": "общая, основное окно", "obshchaya_strog": "общая, строгое окно"}
YEARS = range(2017, 2026)
TOP_PAIRS = 30  # в md — первые пары по возрастанию B, остальное — в svodka/VSE_PARY.csv


def p(x) -> str:
    return "" if x is None else f"{pct(x)} %"


def q(x) -> str:
    return f"{pc(x)} %"


def n(x, nd: int = 4) -> str:
    return NO if x is None else num(x, nd)


def table(head: list, rows: list) -> list:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows]


def ver(r: dict) -> str:
    return f"{r['stupen']} · {r['forma']}"


def worse(P: dict, lim: float) -> str:
    """Числа картины хуже цели больше чем на `lim` (доля): «h1 2019 +2,45 %»; таких нет — «нет»."""
    xs = [(r["h"], w, v) for r in P["rows"] for w, v in (("full", r["vf"]), ("2019", r["v9"])) if O.r12(v) > lim]
    return ", ".join(f"h{h} {w} +{pc(v)} %" for h, w, v in xs) or "нет"


def result_lines(pics: dict, cnt: dict) -> list:
    """(а) Первые строки: правило X-013, B картин А, Б и общей модели, достигнутая планка; попытки и повторные просмотры full."""
    planki = " → ".join(name for _, name in reversed(O.PLANKI))
    L = ["Правило X-013 (одностороннее, слова владельца 04.12.2026): вклад числа = max(0, факт / цель − 1), отклонения вниз в меру не входят; мера версии B = наибольший вклад "
         "из шести чисел (М17 full и М17 2019 на h1, h5, h22); планки — не хуже цели более чем на " + planki + "; лучше всего — все шесть чисел не хуже цели (B = 0); "
         f"при равной мере (разница меньше {pc(O.STEP)} п. п.) — лучшая по М17 dev. Рабочий порог: дальше работать только по числам, хуже цели больше чем на {O.PLANKI[0][1]}.", ""]
    for k in ("A", "B", "obshchaya_osn", "obshchaya_strog"):
        if k not in pics:
            L.append(f"- {TITLES[k]}: {NO} (не хватает чисел) или нет открытых пар.")
            continue
        P = pics[k]
        who = ver(P["rows"][0]) if k == "A" else "; ".join(
            f"h{r['h']}: {r['stupen']}" + ("" if k.startswith("obshchaya") else f" · {r['forma']}") for r in P["rows"])
        L.append(f"- {TITLES[k]}: **B = {q(P['B'])}**, достигнутая планка «{P['planka']}», в воротах (B ≤ 5 %): {'да' if P['vorota'] else 'нет'}; версия: {who}; "
                 f"числа хуже цели больше чем на 5 %: {P['huzhe']}; хуже цели больше чем на {O.PLANKI[0][1]}: {worse(P, O.PLANKI[0][0])}; "
                 f"все шесть чисел не хуже цели: {'да' if O.r12(P['B']) == 0 else 'нет'}.")
    L.append(f"- {', '.join(O.SPRAVKA)} (ŷ = линейная опора своей бумаги, без деревьев) — справочные строки: каждая в полной таблице есть, в выбор картин А и Б не входит.")
    L.append(f"- Попыток (пар «ступень, форма», впервые открытых на full): {cnt['popytki']}; повторных просмотров full (строк `PROSMOTRY.csv`, считая запись этой сводки): "
             f"{cnt['prosm']}; открытий full всего: {cnt['popytki'] + cnt['prosm']}.")
    return L


def compare_table(pics: dict, T: dict) -> list:
    """(б) Две картины рядом + общая модель; строка «М16 без IRAO» у версий по тикерам."""
    rows = []
    for k, P in pics.items():
        for r in P["rows"]:
            rows.append([SHORT[k], f"h{r['h']}", ver(r), n(r["ff"]), n(r["f9"]), p(r["of"]), p(r["o9"]), n(r["d1"]), q(r["vf"]), q(r["v9"]), q(r["b"]), r["planka"]])
            if r["m16f"] is not None or k.startswith("obshchaya"):
                mf, m9 = r["m16f"], r["m169"]
                rows.append([SHORT[k], f"h{r['h']}", "М16 без IRAO", n(mf), n(m9), p(None if mf is None else otkl(mf, T[("full", r["h"])])),
                             p(None if m9 is None else otkl(m9, T[("test2019", r["h"])])), "", "", "", "", ""])
        rows.append([SHORT[k], "все h", "картина в целом", "", "", "", "", "", "", "", q(P["B"]), P["planka"]])
    return table(["картина", "h", "версия (ступень · форма)", "М17 full", "М17 2019", "откл. full", "откл. 2019", "D1 full (не ворота)",
                  "вклад full", "вклад 2019", "мера", "планка"], rows)


def best_by_h(pic: dict, T: dict) -> list:
    """(в) Лучшие версии по горизонтам (картина Б): шесть чисел с отклонениями, мера версии и мера горизонта, планка."""
    rows = []
    for r in pic["rows"]:
        c = r["cand"]
        cells = [f"{num(c.fact[(w, h)])} ({p(otkl(c.fact[(w, h)], T[(w, h)]))})" for h in HS for w in ("full", "test2019")]
        rows.append([f"h{r['h']}", ver(r)] + cells + [q(O.mera(O.vklady(c.fact, T))), q(r["b"]), r["planka"]])
    return table(["h", "версия"] + [f"h{h} {w}" for h in HS for w in ("full", "2019")] + ["B версии (все шесть)", "мера горизонта b_h", "планка по b_h"], rows)


def tickers(pic: dict, G: dict | None = None) -> list:
    """(г) 17 бумаг × 3 горизонта, QLIKE full и 2019. У общей модели 2019 по бумагам в csv нет."""
    rows = pic["rows"]
    L = ["Версии: " + "; ".join(f"h{r['h']} — {ver(r)}" for r in rows) + ".", ""]
    if G is not None:
        ts = list(G["tik_full"].get(1, {}))
        return L + table(["бумага"] + [f"h{h} full" for h in HS] + ["2019"], [[t] + [n(G["tik_full"].get(h, {}).get(t)) for h in HS] + [NO] for t in ts])
    ts = list(rows[0]["tikf"].index)
    return L + table(["бумага"] + [f"h{h} {w}" for h in HS for w in ("full", "2019")],
                     [[t] + [num(r[k][t]) for r in rows for k in ("tikf", "tik9")] for t in ts])


def by_year(pics: dict) -> list:
    rows = [[SHORT[k], f"h{r['h']}", ver(r)] + [n(r["m17y"].get(y), 3) if r["m17y"] is not None else NO for y in YEARS]
            for k in ("A", "B", "obshchaya_osn") if k in pics for r in pics[k]["rows"]]
    return table(["картина", "h", "версия"] + [str(y) for y in YEARS], rows)


def all_pairs(cs: list, T: dict) -> list:
    """Первые TOP_PAIRS пар по возрастанию B; полный список — `svodka/VSE_PARY.csv`."""
    rows = []
    for c in by_b(cs, T)[:TOP_PAIRS]:
        v = O.vklady(c.fact, T)
        b = O.mera(v)
        rows.append([c.key[0], c.key[1]] + [p(otkl(c.fact[(w, h)], T[(w, h)])) for h in HS for w in ("full", "test2019")]
                    + [q(b), O.planka(b), huzhe_txt(v), O.note(c.key[0])])
    return table(["ступень", "форма"] + [f"h{h} {w}" for h in HS for w in ("full", "2019")]
                 + ["B", "планка", "числа хуже цели больше чем на 5 %", "примечание"], rows)


def reference(G: dict, T: dict, t0: dict | None, t0p: dict | None = None) -> list:
    """Справка: UPR8.XG5.I5 (действует в R14 для h5) и Т0 (общая модель в базовой спецификации; в выбор не входит; пара открыта — шесть чисел и мера `t0p`)."""
    rows = []
    for w in G0.WINS:
        f = G["i5"]["fact"][w]
        if ("full", 5) in f and ("test2019", 5) in f:
            ff, f9 = f[("full", 5)], f[("test2019", 5)]
            rows.append([f"{G0.I5}, {G0.WIN_NAMES[w]}", "h5", num(ff), num(f9), p(otkl(ff, T[("full", 5)])), p(otkl(f9, T[("test2019", 5)])),
                         n(G["i5"]["d1"][w].get(5)), q(max(O.vklad(ff, T[("full", 5)]), O.vklad(f9, T[("test2019", 5)])))])
    for r in (t0p or {"rows": []})["rows"]:
        rows.append([f"{r['stupen']}, {r['forma']} (общая модель по всем бумагам в базовой спецификации; справка)", f"h{r['h']}", n(r["ff"]), n(r["f9"]),
                     p(r["of"]), p(r["o9"]), n(r["d1"]), f"{q(r['b'])} (М17 dev {num(r['dev'])})"])
    if t0p:
        rows.append([f"{t0p['rows'][0]['stupen']}, {t0p['rows'][0]['forma']} — картина в целом", "все h", "", "", "", "", "", f"B = {q(t0p['B'])}, планка «{t0p['planka']}»"])
    for h, v in ({} if t0p else (t0 or {})).items():
        rows.append(["T0, exp (общая модель в базовой спецификации; full и 2019 не открыты — пары нет в POPYTKI.csv)", f"h{h}", NO, NO, "", "", "", f"М17 dev {num(v)}"])
    if not t0 and not t0p:
        rows.append(["T0, exp (общая модель в базовой спецификации)", "h1, h5, h22", NO, NO, "", "", "", "dev: нет в csv, ячейки не готовы"])
    return table(["строка", "h", "М17 full", "М17 2019", "откл. full", "откл. 2019", "D1 full", "мера h / dev"], rows)


def krugi_block(rounds: list, T: dict) -> list:
    """Узкая таблица «ход по кругам» (`otchet_krugi`: круг | лучшая пара | B), список кругов с фразами карточки и пояснение; полная таблица — `svodka/KRUGI.csv`."""
    L = X.table(K.NARROW, K.narrow_rows(rounds)) + ["", "Подробности по каждому кругу (шесть отклонений, планка, накопленная B) — `svodka/KRUGI.csv`.", ""] + K.detail_lines(rounds) if rounds else [NO]
    return L + ["", "Круг — поле `krug` в `POPYTKI.csv` как записано (формы Т2с к уже открытым ступеням и остаток круга 2 записаны тем кругом, в котором открыты). Лучшая пара круга — "
                "по правилу картины А среди пар этого круга (наименьшая B; при разнице меньше 0,1 п. п. — лучшая по М17 dev); справки и T0 в выбор не входят. "
                "Накопленная B — картина А по всем парам кругов с номером не больше данного (числа те же, что в `krug_N/STUPENI.csv`). Фразы «что проверялось» — дословно из `KARTOCHKA_STUPENEJ.md`."]


def caveats(pics: dict, cnt: dict, T: dict) -> list:
    """Оговорки: только из данных и карточки; чисел, вписанных руками, нет."""
    a = pics.get("A")
    ext = ""
    if a is not None:
        n_in = n_inputs(a["rows"][0]["stupen"])
        ext = (f" В версии {ver(a['rows'][0])} деревья получают {n_in} входов ({len(OWN_NAMES)} собственных + производные w0, m0): внешних признаков нет." if n_in == len(OWN_NAMES) + 2
               else f" Версия {ver(a['rows'][0])}: {n_in} входов деревьев (состав — `KARTOCHKA_STUPENEJ.md`).")
    return [
        "- Форма прогноза: доля поправки c·s² (формы Т2п, Т2с…) выбрана по числам ворот (мере близости), а не по dev — подгонка одного параметра формы под числа ворот (карточка, запись про формы Т2с): "
        f"среди открытых форм берётся форма с наименьшей мерой, при равной мере (разница меньше {pc(O.STEP)} п. п.) — лучшая по dev.",
        f"- Версия выбрана среди {cnt['popytki']} попыток по числам ворот; честной половины нет — B есть потолок, не оценка на новых данных.",
        X.margin_line(pics.get("A"), T),
        "- Окно full — строгое: пары с датой цели после 31.12.2025 не читаются (снимок матрицы обрезан по дате прогноза); сравнение с прежними версиями — по их строгому окну.",
        "- IRAO, 20.01.2015: данные не правятся, считается как есть; рядом — «М16 без IRAO» (списка задетых пар в `gl3-v-harj` нет).",
        "- Срез времени: собственные признаки (rv, volume дня t) с 22.06.2020 включают вечернюю сессию (до 23:40), внешние — по 18:50 (`KARTA_TIK.md` п. 2); единого среза нет, решения владельца о нём "
        "в журнале нет (`proverki/VERIFY_TIK_T16.md`, замечание 1)." + ext,
        "- Выбранные значения гиперпараметров прижаты к краю диапазонов таблицы 2.6 (сноска ² в `tabl/TABL_GIPERPARAMETRY_TIK.md`).",
        "- Т13 и позднее — XGBoost с начальным приближением от линейной HAR своей бумаги: отступление от «чистой» базовой спецификации принято владельцем (X-011).",
    ]


def report(pics: dict, cs: list, T: dict, G: dict, cnt: dict, t0: dict | None, t0p: dict | None = None, rounds: list | None = None) -> str:
    L = ["# Отчёт: XGBoost по каждому тикеру (правило близости X-013)", ""]
    L += ["Статус: разработка; окна full и 2019 открыты по решению владельца; цели — `docs/plany/xgb/itog/TSELI.csv`. Генератор: "
          "`python3 -m models_v2.gl3v.xgbtik.otchet_run --svodka` (сверка без записи: `--svodka --check`). Числа — М17 (среднее по 17 бумагам), QLIKE; проценты.", ""]
    L += ["## 1. Результат", ""] + X.head_lines(pics, cs, T, cnt) + result_lines(pics, cnt) + [""]
    L += ["## 2. Ход по кругам", ""] + krugi_block(rounds or [], T) + [""]
    L += ["## 3. Оговорки", ""] + caveats(pics, cnt, T) + [""]
    L += ["## 4. Две картины рядом и общая модель", ""] + compare_table(pics, T) + [""]
    L += ["Общая модель — числа из csv листа spec (`S2_ITOG.csv`, `S2_2019.csv`, `S2_GODY.csv`, `S2_BUMAGI.csv`): основное окно — как в их отчёте, строгое — "
          "без пар с датой цели после 31.12.2025, как у версий по тикерам. Окно 2019 цели из 2026 года не содержит: одно число для обоих окон. "
          f"М16 общей модели — по `S2_BUMAGI.csv` (основное окно, full); строгое окно по бумагам, М16 за 2019, D1 за 2019 и по годам в строгом окне: {NO}.", ""]
    L += ["Справочно (в выбор не входят):", ""] + reference(G, T, t0, t0p) + [""]
    if "B" in pics:
        L += ["## 5. Лучшие версии по горизонтам (картина Б)", ""] + best_by_h(pics["B"], T) + [""]
    L += ["## 6. 17 бумаг × 3 горизонта: QLIKE full и 2019", ""]
    for k in ("A", "B"):
        if k in pics:
            L += [f"### {TITLES[k]}", ""] + tickers(pics[k]) + [""]
    if "obshchaya_osn" in pics:
        L += [f"### {TITLES['obshchaya_osn']}", ""] + tickers(pics["obshchaya_osn"], G) + [""]
    L += ["## 7. QLIKE по годам 2017–2025 (М17 года)", ""] + by_year(pics) + ["", f"Строгое окно общей модели по годам: {NO}.", ""]
    L += [f"## 8. Открытые пары по возрастанию B (первые {TOP_PAIRS})", "", f"Показаны первые {min(TOP_PAIRS, len(by_b(cs, T)))} из {len(by_b(cs, T))} пар; "
          "все пары — `svodka/VSE_PARY.csv`.", ""] + all_pairs(cs, T) + [""]
    L += ["## 9. Попытки, просмотры, пометки", ""]
    L += [f"- Попыток (строк `POPYTKI.csv`, пар «ступень, форма» впервые на full): {cnt['popytki']}; номер последней: {cnt['last']}.",
          f"- Повторных просмотров (строк `PROSMOTRY.csv`, считая запись этой сводки): {cnt['prosm']}; "
          f"открытий full всего (попытки + повторные просмотры): {cnt['popytki'] + cnt['prosm']}."]
    L += [f"- Круг {k}: попытки {a}; пар: {m}; ступени: {', '.join(s)}." for k, a, m, s in cnt["krugi"]]
    L += ["- Отложенная выборка не открывалась; оговорки — в разделе 3.",
          "- Двустороннее правило (до X-012) сохранено справочно: `krug_1/STUPENI.csv` (графы koridor_*, chisl_v_koridore_iz_6), `krug_1/VYBOR.csv`, `krug_1/OTCHET_KRUG_1.md`.", ""]
    return "\n".join(L) + "\n"
