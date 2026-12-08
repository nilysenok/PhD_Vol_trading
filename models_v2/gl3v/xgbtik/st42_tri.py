"""Лист ЗК-Л1: обязательная таблица «K14, опора без деревьев, версия» (блок X-032, п. 4) — М17 и шаги по h 1, 5, 22.

Ряды: K14 (`st37_data.k14_series`), опора без деревьев `T28lxc62g_0` в форме ВЕРСИИ (`VKLAD`), справкой — в лучшей по dev форме, если она иная (`opora_form`, `best_dev_form`), версия из `krug_11/VYBOR_K11.csv`.
Окна по году ДАТЫ прогноза: full А (2017–2025, rv > 0), full Б (цель не позже 31.12.2025), без 2022, тест 2019 (общий прогон K14), dev (цель не позже 31.12.2021; только М17).
Шаги: опора к K14 и версия к опоре — разность М17 в % и p теста разности потерь (Ньюи — Уэст, лаг max(5, h − 1), и тест проекта) на окнах full А, full Б, без 2022, 2019; dev — без теста.
Знак: отрицательная разность — первый ряд лучше (версия минус K14). Числа обязаны совпасть с `itog_x026/VKLAD.csv` (тест). Ничего не выбирается по full или 2019: форма опоры — версии или лучшая по dev.
"""
from __future__ import annotations

import pandas as pd

from models_v2.gl3v.xgbtik import sravn_core as C, st37_dm as D, st37_data as DT, st37_tabl as T

HS = DT.HS
LEVEL_WIN = ("full", "fullB", "bez2022", "2019", "dev")
STEP_WIN = ("full", "fullB", "bez2022", "2019")
WIN_RU = {**T.WIN_RU, "full": "full А"}
LEVEL_RU = {**WIN_RU, "bez2022": "без22"}


def opora_form(h: int, v: dict) -> str:
    """Форма опоры без деревьев в таблице: форма версии (как в `VKLAD`)."""
    return v["forma"]


def series_map(h: int, v: dict) -> tuple:
    """({код: ряд}, {код: (ступень, форма)}): k — K14, o — опора в форме версии, ob — опора в лучшей по dev форме (если иная), v — версия."""
    s, info = {"k": DT.k14_series(h)}, {"k": ("HAR-J K14", "")}
    fo = opora_form(h, v)
    s["o"], info["o"] = DT.stage_series(DT.OPORA, h, fo), (DT.OPORA, fo)
    fb = DT.best_dev_form(DT.OPORA, h)
    if fb != fo:
        s["ob"], info["ob"] = DT.stage_series(DT.OPORA, h, fb), (DT.OPORA, fb)
    s["v"], info["v"] = DT.stage_series(v["stupen"], h, v["forma"]), (v["stupen"], v["forma"])
    return s, info


def levels(W: pd.DataFrame, names: list) -> dict:
    """{код: {окно: М17}} в окнах full А, full Б, без 2022, 2019, dev."""
    WB = W[W["tdate"] <= C.CUT_FULL]
    return {k: {w: (D.m17_of(WB, k, "full") if w == "fullB" else D.m17_of(W, k, w)) for w in LEVEL_WIN} for k in names}


def steps(W: pd.DataFrame, pairs: list, h: int) -> list:
    """Шаги (a — к b): `evaluate` на окнах full А, full Б, без 2022, 2019; чтение Б — по строкам с целью не позже 31.12.2025."""
    WB = W[W["tdate"] <= C.CUT_FULL]
    out = []
    for a, b in pairs:
        for w in STEP_WIN:
            e = D.evaluate(WB if w == "fullB" else W, a, b, h, "full" if w == "fullB" else w)
            out.append({**e, "okno": w, "a": a, "b": b})
    return out


def horizon(h: int, v: dict) -> dict:
    """Все числа таблицы горизонта h; ряды, не совпавшие по строкам с K14, — отказ."""
    s, info = series_map(h, v)
    W = D.wide(s)
    if len(W) != len(s["k"]):
        raise D.Refusal(f"h{h}: общих строк {len(W)}, у K14 {len(s['k'])}")
    pairs = [("o", "k"), ("v", "o")] + ([("ob", "k"), ("v", "ob")] if "ob" in info else [])
    return {"info": info, "m17": levels(W, list(info)), "steps": steps(W, pairs, h), "n_rows": len(W)}


def compute() -> dict:
    """Читает входы, считает таблицу; М17 версии и K14 сверяются с `VYBOR_K11.csv` и README ряда (6 знаков), иначе отказ."""
    DT.prepare()
    vyb = DT.vybor()
    per_h = {h: horizon(h, vyb[h]) for h in HS}
    for h in HS:
        m = per_h[h]["m17"]
        want = {"full": vyb[h]["M17_full_A"], "fullB": vyb[h]["M17_full_B"], "2019": vyb[h]["M17_2019"], "dev": vyb[h]["M17_dev"]}
        for w, x in want.items():
            if round(m["v"][w], 6) != round(x, 6):
                raise D.Refusal(f"h{h}: М17 версии {w} {m['v'][w]:.6f} не совпал с VYBOR_K11.csv {x:.6f}")
        if round(m["k"]["full"], 6) != DT.K14_M17[h]:
            raise D.Refusal(f"h{h}: М17 K14 {m['k']['full']:.6f} не совпал с README ряда {DT.K14_M17[h]:.6f}")
    shas = {k: x for k, x in DT.input_shas().items() if "опоры st" not in k}
    return {"shas": shas, "version": vyb, "per_h": per_h}


NAMES = {"k": "K14", "o": "опора", "ob": "опора*", "v": "версия"}


def legend(res: dict, h: int) -> list:
    return [f"{NAMES[k]:7s}{st} · {fm}" if fm else f"{NAMES[k]:7s}{st}" for k, (st, fm) in res["per_h"][h]["info"].items()]


def level_rows(res: dict, h: int) -> list:
    m = res["per_h"][h]["m17"]
    rows = [f"{'М17':8s}" + "".join(f"{LEVEL_RU[w]:>8s}" for w in LEVEL_WIN)]
    rows += [f"{NAMES[k]:8s}" + "".join(f"{T.fc(m[k][w]):>8s}" for w in LEVEL_WIN) for k in m]
    rows += ["", f"{'к K14, %':8s}" + "".join(f"{LEVEL_RU[w]:>8s}" for w in LEVEL_WIN)]
    rows += [f"{NAMES[k]:8s}" + "".join(f"{T.fc(100 * (m[k][w] / m['k'][w] - 1), 1):>8s}" for w in LEVEL_WIN) for k in m if k != "k"]
    return rows


def step_rows(res: dict, h: int) -> list:
    rows = [f"{'шаг':14s}{'окно':9s}{'разн,%':>7s}{'p_NW':>8s}{'p_пр':>8s}"]
    for e in res["per_h"][h]["steps"]:
        rows.append(f"{NAMES[e['b']] + '>' + NAMES[e['a']]:14s}{WIN_RU[e['okno']]:9s}{T.fc(e['razn_pct'], 1):>7s}{T.fp(e['p_nw']):>8s}{T.fp(e['p_proekt']):>8s}")
    return rows


def render_md(res: dict) -> str:
    head = T.head_lines(res, "")[1:]
    out = ("# «K14, опора без деревьев, версия»: обязательная таблица (блок X-032, п. 4; лист ЗК-Л1)\n\n" + "\n\n".join(head[:3]) + "\n\n"
           + "Опора без деревьев = логарифмическая HAR по панели 17 бумаг (`T28lxc62g_0`, в форме версии); «K14» — только базовая HAR-J. М17, чтение А: год даты прогноза 2017–2025, rv > 0; «full Б» — цель не позже "
           "31.12.2025; «без 22» — full без дат 2022 года; «2019» — даты 2019 года общего прогона K14; dev — цель не позже 31.12.2021 (без теста). Шаг: отрицательный % — первый ряд лучше (версия минус K14); "
           "p — разность потерь, Ньюи — Уэст (лаг max(5, h − 1)) и тест проекта. «опора*» — сноска: опора в лучшей по dev форме (по `OCENKA_dev_L2.csv`, выбор по dev — потолок), только если форма иная.\n\n"
           "Источники и sha256 входов:\n" + "\n".join(f"- {s}" for s in head[4:]) + "\n\n")
    for h in HS:
        out += f"## h{h}\n\n" + T.fence(legend(res, h)) + "\n" + T.fence(level_rows(res, h)) + "\nШаги (тест разности потерь):\n\n" + T.fence(step_rows(res, h)) + "\n"
    return out


def render_csv(res: dict) -> str:
    rows = []
    for h in HS:
        P = res["per_h"][h]
        for k, (st, fm) in P["info"].items():
            for w, x in P["m17"][k].items():
                rows.append({"tip": "uroven", "h": h, "ryad": NAMES[k], "stupen": st, "forma": fm, "okno": w, "m17": x, "razn_pct": 100.0 * (x / P["m17"]["k"][w] - 1.0), "p_nw": None, "p_proekt": None, "baza": "K14"})
        for e in P["steps"]:
            st, fm = P["info"][e["a"]]
            rows.append({"tip": "shag", "h": h, "ryad": NAMES[e["a"]], "stupen": st, "forma": fm, "okno": e["okno"], "m17": e["m17_a"], "razn_pct": e["razn_pct"], "p_nw": e["p_nw"], "p_proekt": e["p_proekt"], "baza": NAMES[e["b"]]})
    return T.csv_text(pd.DataFrame(rows), T.head_lines(res, "TRI_STROKI.csv: tip=uroven — М17 ряда (razn_pct — к K14), tip=shag — шаг ряда к baza с тестом разности потерь; окна full, fullB, bez2022, 2019, dev"))


def render(res: dict) -> dict:
    return {"TRI_STROKI.md": render_md(res), "TRI_STROKI.csv": render_csv(res)}
