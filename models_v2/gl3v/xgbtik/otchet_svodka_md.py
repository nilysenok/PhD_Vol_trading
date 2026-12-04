"""Текст OTCHET_TIK.md по форме владельца (X-011 «В следующем отчёте», X-012 «две картины рядом»); формулировки собираются из чисел."""
from __future__ import annotations

from . import otchet_obshchaya as G0, otchet_odnost as O
from .otchet_metrika import otkl
from .otchet_svodka_csv import TITLES, by_b
from .otchet_tablicy import HS, huzhe_txt, num, pc, pct

NO = "нет в csv"
SHORT = {"A": "А", "B": "Б", "obshchaya_osn": "общая, основное окно", "obshchaya_strog": "общая, строгое окно"}
YEARS = range(2017, 2026)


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


def result_lines(pics: dict) -> list:
    """(а) Первые строки: B картин А, Б и общей модели; числа хуже цели больше чем на 5 %."""
    L = ["Правило X-012 (одностороннее): вклад числа = max(0, факт / цель − 1); мера B = наибольший вклад из шести чисел (М17 full и М17 2019 на h1, h5, h22); "
         "ворота — B ≤ 5 %; планка — «5 %», «3 %», «2 %» или «нет».", ""]
    for k in ("A", "B", "obshchaya_osn", "obshchaya_strog"):
        if k not in pics:
            L.append(f"- {TITLES[k]}: {NO} (не хватает чисел) или нет открытых пар.")
            continue
        P = pics[k]
        who = ver(P["rows"][0]) if k == "A" else "; ".join(
            f"h{r['h']}: {r['stupen']}" + ("" if k.startswith("obshchaya") else f" · {r['forma']}") for r in P["rows"])
        L.append(f"- {TITLES[k]}: **B = {q(P['B'])}**, планка «{P['planka']}», в воротах (B ≤ 5 %): {'да' if P['vorota'] else 'нет'}; версия: {who}; "
                 f"числа хуже цели больше чем на 5 %: {P['huzhe']}.")
    bare = [f"{SHORT[k]} h{r['h']}" for k in ("A", "B") if k in pics for r in pics[k]["rows"] if r["stupen"] == "T13_0"]
    if bare:
        L.append(f"- Среди выбранных пар есть T13_0 ({', '.join(bare)}): ступень без деревьев, прогноз = линейная HAR своей бумаги (ŷ = опора).")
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
    rows = []
    for c in by_b(cs, T):
        v = O.vklady(c.fact, T)
        b = O.mera(v)
        rows.append([c.key[0], c.key[1]] + [p(otkl(c.fact[(w, h)], T[(w, h)])) for h in HS for w in ("full", "test2019")] + [q(b), O.planka(b), huzhe_txt(v)])
    return table(["ступень", "форма"] + [f"h{h} {w}" for h in HS for w in ("full", "2019")] + ["B", "планка", "числа хуже цели больше чем на 5 %"], rows)


def reference(G: dict, T: dict, t0: dict | None) -> list:
    """Справка: UPR8.XG5.I5 (действует в R14 для h5) и Т0 (общая модель в базовой спецификации; в выбор не входит)."""
    rows = []
    for w in G0.WINS:
        f = G["i5"]["fact"][w]
        if ("full", 5) in f and ("test2019", 5) in f:
            ff, f9 = f[("full", 5)], f[("test2019", 5)]
            rows.append([f"{G0.I5}, {G0.WIN_NAMES[w]}", "h5", num(ff), num(f9), p(otkl(ff, T[("full", 5)])), p(otkl(f9, T[("test2019", 5)])),
                         n(G["i5"]["d1"][w].get(5)), q(max(O.vklad(ff, T[("full", 5)]), O.vklad(f9, T[("test2019", 5)])))])
    for h, v in (t0 or {}).items():
        rows.append(["T0, exp (общая модель в базовой спецификации; full и 2019 не открыты — пары нет в POPYTKI.csv)", f"h{h}", NO, NO, "", "", "", f"М17 dev {num(v)}"])
    if not t0:
        rows.append(["T0, exp (общая модель в базовой спецификации)", "h1, h5, h22", NO, NO, "", "", "", "dev: нет в csv, ячейки не готовы"])
    return table(["строка", "h", "М17 full", "М17 2019", "откл. full", "откл. 2019", "D1 full", "мера h / dev"], rows)


def report(pics: dict, cs: list, T: dict, G: dict, cnt: dict, t0: dict | None) -> str:
    L = ["# Отчёт: XGBoost по каждому тикеру (правило близости X-012)", ""]
    L += ["Статус: разработка; окна full и 2019 открыты по решению владельца; цели — `docs/plany/xgb/itog/TSELI.csv`. Генератор: "
          "`python3 -m models_v2.gl3v.xgbtik.otchet_run --svodka` (сверка без записи: `--svodka --check`). Числа — М17 (среднее по 17 бумагам), QLIKE; проценты.", ""]
    L += ["## 1. Результат", ""] + result_lines(pics) + [""]
    L += ["## 2. Две картины рядом и общая модель", ""] + compare_table(pics, T) + [""]
    L += ["Общая модель — числа из csv листа spec (`S2_ITOG.csv`, `S2_2019.csv`, `S2_GODY.csv`, `S2_BUMAGI.csv`): основное окно — как в их отчёте, строгое — "
          "без пар с датой цели после 31.12.2025, как у версий по тикерам. Окно 2019 цели из 2026 года не содержит: одно число для обоих окон. "
          f"М16 общей модели — по `S2_BUMAGI.csv` (основное окно, full); строгое окно по бумагам, М16 за 2019, D1 за 2019 и по годам в строгом окне: {NO}.", ""]
    L += ["Справочно (в выбор не входят):", ""] + reference(G, T, t0) + [""]
    if "B" in pics:
        L += ["## 3. Лучшие версии по горизонтам (картина Б)", ""] + best_by_h(pics["B"], T) + [""]
    L += ["## 4. 17 бумаг × 3 горизонта: QLIKE full и 2019", ""]
    for k in ("A", "B"):
        if k in pics:
            L += [f"### {TITLES[k]}", ""] + tickers(pics[k]) + [""]
    if "obshchaya_osn" in pics:
        L += [f"### {TITLES['obshchaya_osn']}", ""] + tickers(pics["obshchaya_osn"], G) + [""]
    L += ["## 5. QLIKE по годам 2017–2025 (М17 года)", ""] + by_year(pics) + ["", f"Строгое окно общей модели по годам: {NO}.", ""]
    L += ["## 6. Все открытые пары по возрастанию B", ""] + all_pairs(cs, T) + [""]
    L += ["## 7. Попытки, просмотры, пометки", ""]
    L += [f"- Попыток (строк `POPYTKI.csv`, пар «ступень, форма» впервые на full): {cnt['popytki']}; номер последней: {cnt['last']}.",
          f"- Повторных просмотров (строк `PROSMOTRY.csv`, считая запись этой сводки): {cnt['prosm']}; "
          f"открытий full всего (попытки + повторные просмотры): {cnt['popytki'] + cnt['prosm']}."]
    L += [f"- Круг {k}: попытки {a}–{b} ({m} пар); ступени: {', '.join(s)}." for k, a, b, m, s in cnt["krugi"]]
    L += ["- Окно full — строгое: пары с датой цели после 31.12.2025 не читаются (снимок матрицы обрезан по дате прогноза); отложенная выборка не открывалась.",
          "- IRAO (20.01.2015): данные не правятся, считается как есть; рядом — строки «М16 без IRAO» (списка задетых пар в `gl3-v-harj` нет).",
          "- Т13 — XGBoost с начальным приближением от линейной HAR своей бумаги (решение владельца X-011).",
          "- Двустороннее правило (до X-012) сохранено справочно: `krug_1/STUPENI.csv` (графы koridor_*, chisl_v_koridore_iz_6), `krug_1/VYBOR.csv`, `krug_1/OTCHET_KRUG_1.md`.", ""]
    return "\n".join(L) + "\n"
