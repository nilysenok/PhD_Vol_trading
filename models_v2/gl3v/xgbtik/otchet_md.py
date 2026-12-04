"""Справочные строки (SPRAVKA.csv) и текст OTCHET_KRUG_N.md — по форме владельца X-009; формулировки собираются из чисел."""
from __future__ import annotations

import csv

from .otchet_metrika import otkl
from .otchet_tablicy import HS, num, order, pct, picks, to_csv, yn
from .otchet_vybor import in_band

CUR_NAMES = {"orig": "исходная печатная (xgboost_h*_annual)", "cur": "текущие версии проекта (I120 · XL6·К1 · L6)"}


def _s2(path) -> list:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def spravka(R: dict, T: dict, ctx, dev_csv=None) -> str:
    """Справка: Т0 (общая модель, exp; из расчёта, иначе dev из OCENKA_dev.csv) и строки S2_ITOG.csv (М17 и D1 full; 2019 в источнике нет)."""
    head = ["stroka", "istochnik"] + [f"h{h}_{s}" for h in HS for s in ("M17_dev", "M17_full", "D1_full", "otkl_full_pct", "spec_id")]
    rows = []
    if ("T0", "exp") in R:
        r = ["T0 общая модель, exp", "расчёт круга"]
        for h in HS:
            m = R[("T0", "exp")][h]
            r += [num(m["dev"]), num(m["full"]), num(m["d1"]), pct(otkl(m["full"], T[("full", h)])), ""]
        rows.append(r)
    elif dev_csv and dev_csv.exists():
        with open(dev_csv, newline="") as f:
            dev = {int(r["h"]): float(r["znachenie"]) for r in csv.DictReader(f)
                   if r["stupen"] == "T0" and r["forma"] == "exp" and r["metrika"] == "M17"}
        if dev:
            rows.append(["T0 общая модель, exp"] + ["OCENKA_dev.csv (full не открыт)"] + sum(([num(dev.get(h)), "", "", "", ""] for h in HS), []))
    s2 = _s2(ctx.s2itog)
    for kind in ("cur", "orig"):
        by = {int(r["h"]): r for r in s2 if r["spec"] == kind}
        r = [CUR_NAMES[kind], "S2_ITOG.csv"]
        for h in HS:
            x = by[h]
            r += ["", num(float(x["M17"])), num(float(x["D1"])), pct(otkl(float(x["M17"]), T[("full", h)])), x["spec_id"]]
        rows.append(r)
    return to_csv(head, rows)


def _cell(m_fact: float, target: float) -> str:
    return f"{num(m_fact)} ({pct(otkl(m_fact, target))} %, {yn(in_band(m_fact, target))})"


def _table(head: list, rows: list) -> list:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows]


def report(krug: int, R: dict, T: dict, sel: dict, cnt: dict, c) -> str:
    L = [f"# Отчёт круга {krug}: XGBoost по каждому тикеру", ""]
    L += ["Статус: разработка, окна full и 2019 открыты по решению владельца; цели — `docs/plany/xgb/itog/TSELI.csv`; "
          "коридор — |факт / цель − 1| ≤ 5 % (граница входит). Числа — М17 (среднее по 17 бумагам), QLIKE.", ""]
    last = cnt["pop"][-1] if cnt["pop"] else {}
    L += [f"**Номер последней попытки: {last.get('popytka', '—')}**; попыток (пар «ступень, форма» впервые на full): {cnt['popytki']}; "
          f"просмотров full (запусков открытия, считая повторные): {cnt['zapuski']}, из них повторных строк в PROSMOTRY.csv: {cnt['povtory']}. Открытые ступени: {', '.join(cnt['stupeni'])}.", ""]
    L += ["**Пометка IRAO (20.01.2015):** данные не правятся, IRAO считается как есть; рядом — М16 без IRAO.", ""]
    L += ["## 1. Ступени: М17 full и 2019, отклонение от цели, коридор", ""]
    rows = []
    for k in order(R):
        r = [k[0], k[1]]
        n = 0
        for h in HS:
            ff, f9 = R[k][h]["full"], R[k][h]["t19"]
            r += [_cell(ff, T[("full", h)]), _cell(f9, T[("test2019", h)])]
            n += in_band(ff, T[("full", h)]) + in_band(f9, T[("test2019", h)])
        rows.append(r + [f"{n} из 6"])
    cells = [f"h{h} {w}" for h in HS for w in ("full", "2019")]
    L += _table(["ступень", "форма"] + cells + ["в коридоре"], rows)
    L += ["", "Цели: " + "; ".join(f"h{h}: full {num(T[('full', h)], 3)}, 2019 {num(T[('test2019', h)], 3)}" for h in HS) + ".", ""]
    L += ["М17 dev, D1 full (рядом, не ворота) и М16 без IRAO (full / 2019):", ""]
    L += _table(["ступень", "форма"] + [f"h{h} {s}" for h in HS for s in ("dev", "D1 full", "М16 full", "М16 2019")],
                [[k[0], k[1]] + sum(([num(R[k][h]["dev"]), num(R[k][h]["d1"]), num(R[k][h]["m16_full"]), num(R[k][h]["m16_t19"])]
                                     for h in HS), []) for k in order(R)])
    L += ["", "## 2. Выбор (правило карточки п. 0.11)", ""]
    for kart, h, cand, st, why in picks(sel):
        word = "выбрана" if st == "vybrana" else "нет попадающих, ближайшая"
        L.append(f"- {kart}, h{h}: {word} — {cand.key[0]} ({cand.key[1]}); {why}; М17 dev {num(cand.dev[h])}.")
    if not picks(sel):
        L.append("- кандидатов нет (открыта только справка).")
    L += ["", "## 3. Потеря по бумагам: 17 × 3 (выбранная ступень)", ""]
    pk = picks(sel)
    if pk:
        kart = "obshchaya" if any(k2 == "obshchaya" and st == "vybrana" for k2, _, _, st, _ in pk) else "po_gorizontam"
        use = {h: cd.key for k2, h, cd, _, _ in pk if k2 == kart}
        L.append("Ступени: " + "; ".join(f"h{h} — {k[0]} ({k[1]})" for h, k in use.items()) + ". Полный список с обеими картинами — `TIKERY.csv`.")
        L.append("")
        ts = list(R[use[1]][1]["tik_full"].index)
        L += _table(["бумага"] + [f"h{h} {w}" for h in HS for w in ("full", "2019")],
                    [[t] + sum(([num(R[use[h]][h]["tik_full"][t]), num(R[use[h]][h]["tik_t19"][t])] for h in HS), []) for t in ts])
    L += ["", "## 4. QLIKE по годам 2017–2025 (пул года / М17 года; выбранные и Т1)", ""]
    keys = list(dict.fromkeys((cd.key, h) for _, h, cd, _, _ in pk))
    keys += [(("T1", "exp"), h) for h in HS if ("T1", "exp") in R and (("T1", "exp"), h) not in keys]
    yrs = list(range(2017, 2026))
    L += _table(["ступень", "форма", "h"] + [str(y) for y in yrs],
                [[k[0], k[1], h] + [f"{num(R[k][h]['pool'].get(y), 3)} / {num(R[k][h]['m17y'].get(y), 3)}" for y in yrs] for k, h in keys])
    L += ["", "## 5. Справка: Т0 и текущие версии проекта", "", "См. `SPRAVKA.csv` (М17 и D1 full; 2019 в источнике нет).", ""]
    return "\n".join(L) + "\n"
