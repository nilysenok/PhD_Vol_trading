"""Тексты SRAV.md и CSV. Каждая строка документа — не шире 60 знаков (проверяет `width_ok`)."""
from __future__ import annotations

import pandas as pd

from . import spec

WIDTH = 60
LABEL = {v: lab for v, _, lab in spec.VARIANTS} | {"h1PO": "h1 PO", "h1P": "h1 P"}
T19L = LABEL | {"h5": "h5 N+O", "h22": "h22 P б/с", "h22k": "h22 P с/с"}  # подписи строк теста 2019
GROUP = {"NH": ("Новая LightGBM (a) против HAR-J (b)", "нов/H"), "OH": ("Прежняя LightGBM (a) против HAR-J (b)", "пр/H"),
         "NO": ("Новая (a) против прежней LightGBM (b)", "нов/пр")}


def f6(x: float) -> str:
    return f"{x:.6f}".replace(".", ",")


def f4(x: float) -> str:
    return f"{x:.4f}".replace(".", ",")


def pc(x: float) -> str:
    return f"{x:+.2f}".replace(".", ",")


def pv(x: float) -> str:
    return "<0,0001" if x < 1e-4 else f4(x)


def table(head: list, body: list) -> list:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in body]


def m17_tab(rows: list) -> list:
    return table(["вар.", "М17 a", "М17 b", "Δ%", "бумаг"], [[LABEL[r["variant"]], f6(r["m17_a"]), f6(r["m17_b"]), pc(r["diff_pct"]), f"{r['tickers_better']}/17"] for r in rows])


def dm_tab(rows: list) -> list:
    return table(["вар.", "DM", "p", "T", "лаг"], [[LABEL[r["variant"]], f"{r['dm']:+.2f}".replace(".", ","), pv(r["p2"]), r["T"], r["lag"]] for r in rows])


def pick(res: list, **kw) -> list:
    return [r for r in res if all(r[k] == v for k, v in kw.items())]


def section_window(res: dict, win: str) -> list:
    out = [f"## {win}: 2017–2025, чтение А" if win == "full" else f"## {win}: 2017–2025 без 2022, чтение А", ""]
    for code, (title, _) in GROUP.items():
        rows = pick(res["rows"], pair=code, window=win, reading="A")
        out += [f"### {title}", ""] + m17_tab(rows) + [""] + dm_tab(rows) + [""]
    return out


def section_b(res: dict) -> list:
    out = ["## Чтение Б рядом (цель ≤ 31.12.2025)", "", "А — по году даты прогноза; Б — плюс дата цели", "не позже конца 2025 года. Δ% и p.", ""]
    for win in spec.WINDOWS:
        body = []
        for code, (_, short) in GROUP.items():
            for r in pick(res["rows"], pair=code, window=win, reading="A"):
                b = pick(res["rows"], pair=code, window=win, reading="B", variant=r["variant"])[0]
                body.append([f"{short} {LABEL[r['variant']]}", pc(r["diff_pct"]), pc(b["diff_pct"]), pv(r["p2"]), pv(b["p2"])])
        out += [f"### {win}", ""] + table(["пара", "Δ% А", "Δ% Б", "p А", "p Б"], body) + [""]
    return out


def section_t19(res: dict) -> list:
    rows = pick(res["rows"], pair="T19")
    out = ["## Тест 2019 (отдельный прогон) против HAR-J T2019", "", "a — итоговая версия теста, b — HAR-J (строки test2019).", ""]
    body = [[T19L[r["variant"]], f6(r["m17_a"]), f6(r["m17_b"]), pc(r["diff_pct"]), f"{r['tickers_better']}/17"] for r in rows]
    body += [[LABEL[v], "нет ряда", "", "", ""] for v in res["t19_missing"]]
    out += table(["вар.", "М17 a", "М17 b", "Δ%", "бумаг"], body) + [""]
    out += table(["вар.", "DM", "p", "T", "лаг"], [[T19L[r["variant"]], f"{r['dm']:+.2f}".replace(".", ","), pv(r["p2"]), r["T"], r["lag"]] for r in rows]) + [""]
    if res["t19_missing"]:
        out += ["h1: ряд теста 2019 не сохранён (лист В33-RYADY).", "Печатается «нет ряда»; повторный `--write` подхватит", "файл `data/regen/gl3v_lgbm/nh/ryady/*T2019*h1*.parquet`", "со столбцами date, ticker, rv, f, versiya (PO | P).", ""]
    return out


def section_years(res: dict) -> list:
    out = []
    for h, vs in ((1, ["h1"]), (5, ["h5"]), (22, ["h22", "h22k"])):
        ys = {v: pick(res["years"], variant=v) for v in vs}
        out += [f"## По годам: h{h}, новая (a) против HAR-J (b)", ""]
        if h != 22:
            body = [[r["year"], f4(r["m17_a"]), f4(r["m17_b"]), pc(r["diff_pct"])] for r in ys[vs[0]]]
            out += table(["год", "М17 a", "М17 b", "Δ%"], body) + [""]
        else:
            body = [[a["year"], f4(a["m17_a"]), f4(k["m17_a"]), f4(a["m17_b"]), pc(a["diff_pct"]), pc(k["diff_pct"])] for a, k in zip(ys["h22"], ys["h22k"])]
            out += table(["год", "б/с", "с/с", "HAR-J", "Δ% б", "Δ% с"], body) + [""]
    return out


def section_prelude(res: dict) -> list:
    out = ["# Новая опора: LightGBM против новой HAR-J (В33-SRAV)", "", "Статус: разработка. Обучений нет, ряды готовые; строки", "позже 03.02.2026 не читались (макс. дата 2025-12-30);", "отложенная выборка не открывалась.", "Знак: плюс — LightGBM лучше (Δ% = 100·(1 − a/b)).", "", "## Определения (одни на отчёт, импорт `lgbm_srav`)", ""]
    out += table(["что", "принято"], [
        ["потеря", "QLIKE шкалы О (`evalq.qlike`)"], ["М17", "среднее по 17 бумагам от QLIKE бумаги"], ["ряд D_t", "Σ_i (b−a)_{i,t} / (17·n_i), по датам окна"],
        ["дисперсия", "Ньюи–Уэст, ядро Бартлетта"], ["лаг", "h−1+⌈4(T/100)^(2/9)⌉"], ["поправка", "малой выборки HLN"], ["закон", "t Стьюдента, T−1; p двустороннее"],
        ["где", "`srav.calc.window_row`"], ["ядро", "`stat.core.dm_m17`"], ["зёрна h5", "потеря строки — среднее по зёрнам"],
        ["чтение А", "строка — по году даты прогноза"], ["чтение Б", "А плюс дата цели ≤ 31.12.2025"]]) + [""]
    out += ["D_t: a, b — потери двух моделей; i — бумага (17),",
            "n_i — число строк бумаги i в окне (`stat.core.d_series`).",
            "Σ_t D_t = М17(b) − М17(a); бумаги взвешены обратно числу",
            "своих строк. Это не разность средних по 17 бумагам потерь",
            "дня: при простом среднем по бумагам дня статистика h1",
            "была бы 2,23 вместо 2,25 (оценка проверяющего, не из",
            "этого пакета).", ""]
    out += ["## Версии", ""] + table(["вар.", "новая", "прежняя"], [[LABEL[v], spec.NEW_ID[v], spec.OLD_ID[v]] for v, _, _ in spec.VARIANTS]) + [""]
    out += ["## Строки: одни и те же у всех рядов горизонта", "", "rv ≤ 0 вне счёта (4 строки на ряд full). Вне пересечения:", ""]
    out += table(["ряд", "строк", "вне", "Δtp"], [[f"{s['group']} {s['series']}", s["rows_pos"], s["outside"], "–" if s["tp_mismatch"] is None else int(s["tp_mismatch"])] for s in res["sverka"]]) + [""]
    return out


def notes(res: dict) -> list:
    return ["## Оговорки", "",
            "- p без поправки на число сравнений; не критерий отбора.",
            "  С поправкой Бонферрони по четырём парам «новая LightGBM", "  против HAR-J» на full наименьшее p 0,0136 × 4 = 0,054:", "  на уровне 5 % ни одна пара не значима.",
            "- «Без 2022» — анализ чувствительности: год исключён после", "  просмотра результатов, проверкой исходной гипотезы не", "  является.", "- «Без 2022»: строки 2022 убраны, D_t склеен; лаг HAC на",
            "  стыке 2021/2023 берёт соседние даты (малый артефакт).", "- Версии отобраны на dev 2017–2021; full — не честная", "  половина для них; числа full — ворота, не отбор.",
            "- Тест 2019: числа открыты ранее (Л-040); здесь — пересчёт", "  из рядов, новых открытий нет.", "- Б: дата цели tp — из ряда HAR-J; у новых рядов tp равна",
            "  tp HAR-J (Δtp = 0); у прежних рядов tp не читалась.", "- DM — один ряд D_t на пару; бумаг лучше — по М17 окна.", ""]


def md(res: dict) -> str:
    out = section_prelude(res) + section_window(res, "full") + section_window(res, "без 2022") + section_b(res) + section_t19(res) + section_years(res) + notes(res)
    return "\n".join(out).rstrip() + "\n"


def width_ok(text: str) -> int:
    """Наибольшая ширина строки в знаках."""
    return max(len(s) for s in text.splitlines())


def csvs(res: dict) -> dict:
    return {"SRAV.csv": pd.DataFrame(res["rows"]), "SRAV_GODA.csv": pd.DataFrame(res["years"]), "SRAV_SVERKA.csv": pd.DataFrame(res["sverka"])}
