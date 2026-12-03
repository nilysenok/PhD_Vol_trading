"""Таблицы 3.1–3.5 (тест 2019): оригинал / воспроизведённый / исправленный (точная версия) / итоговый (рекомендованная версия). Числа — из файлов."""
from __future__ import annotations

import re

from . import spec
from .readers import Inputs, num

COLS = ("таблица", "строка", "столбец", "оригинал", "воспроизведённый", "исправленный", "итоговый", "статус", "источник", "агрегация", "n", "объяснение")
T19_SRC = "TAB/T2019/T2019.csv"
T19_AGG = "тест 2019, М17 (среднее по 17 бумагам); обучение ≤ 2018, оценка 2019"
LATER = "будет после цикла 4 (Р4-T4C4)"
LABEL = {"HAR-J": "HAR-J", "XGBoost": "XGBoost", "LightGBM": "LightGBM", "Гибрид": "Гибридная", "LSTM": "LSTM", "GRU": "GRU", "GJR-GARCH": "GJR-GARCH"}


def mk(t, row, col, orig=None, rep=None, fix=None, fin=None, status="", src="", agg="", n="", expl="") -> dict:
    if isinstance(rep, str) and re.fullmatch(r"-?\d+(\.\d+)?", rep.strip()):
        rep = float(rep)  # число из CSV — как число, формат вывода единый
    return dict(zip(COLS, (t, row, col, orig, rep, fix, fin, status, src, agg, n, expl)))


def t19v(inp: Inputs, model: str, h: int) -> tuple:
    """(точная, рекомендованная) строки T2019.csv; у M7-рядов и «точная = рекомендованная» — одна и та же строка."""
    return inp.t2019(model, h, ("exact", "both", "m7", "hyb", "res")), inp.t2019(model, h, ("rec", "both", "m7", "hyb", "res"))


def cell19(inp: Inputs, t: str, block: str, row: str, col: str, model: str, h: int) -> dict:
    """Клетка теста 2019: оригинал и воспроизведение (docx-номер `block`), исправленная и итоговая версия — T2019.csv."""
    ex, rc = t19v(inp, model, h)
    rep, st, src = inp.r(block, row, col)
    got = rc or ex
    status = st if got else f"{st}; {LATER}"
    expl = "" if got else "ряд гибрида теста 2019 считается после цикла 4"
    if got and got["tag"] in ("hyb", "res"):  # гибрид: подписи по (47), (58), (63); строка T2019.csv (лист Р4-T2019H)
        status = (f"{st}; посчитано (D1 над B0 = L)" if got["tag"] == "hyb" else f"{st}; {got['version']}, расчёта нет")
        expl = got["note"]
    n = got["n"] if got else ""
    return mk(t, row, f"{col}", inp.o(block, row, col), rep, num(ex["qlike_m17"]) if ex else None, num(rc["qlike_m17"]) if rc else None,
              status, f"{src}; {T19_SRC}", T19_AGG, n, expl)


def t31(inp: Inputs, res) -> list:
    out = []
    for h in spec.HS:
        for m in ("HAR-J", "GJR-GARCH"):
            out.append(cell19(inp, "3.1", "3.1", f"H={h}", LABEL[m], m, h))
        a, b = (t19v(inp, m, h)[1] for m in ("HAR-J", "GJR-GARCH"))
        d = num(b["qlike_m17"]) - num(a["qlike_m17"])
        out.append(mk("3.1", f"H={h}", "GJR − HAR-J, абсолютная", None, None, None, d, "посчитано", T19_SRC, T19_AGG, a["n"],
                      "GJR M7 (отвергнутая многошаговая постановка) — не основа научного вывода (блок 11.1)"))
        out.append(mk("3.1", f"H={h}", "Разница GJR к HAR-J, %", inp.o("3.1", f"H={h}", "Разница, %"), inp.r("3.1", f"H={h}", "Разница, %")[0], None,
                      100.0 * d / num(a["qlike_m17"]), "посчитано", T19_SRC, T19_AGG, a["n"], "DM на тесте 2019 не считался: статистика — на full, табл. 3.7"))
    return out


def t33(inp: Inputs, res) -> list:
    return [cell19(inp, "3.3", "3.4", f"{m}", f"H = {h}", m, h) | {"строка": m, "столбец": f"H = {h}"} for m in ("HAR-J", "XGBoost", "LightGBM") for h in spec.HS] + [
        mk("3.3", m, f"H = {h}: преимущество к HAR-J, %", None, None, None,
           100.0 * (1 - num(t19v(inp, m, h)[1]["qlike_m17"]) / num(t19v(inp, "HAR-J", h)[1]["qlike_m17"])), "посчитано", T19_SRC, T19_AGG, 4284,
           "положительное — лучше HAR-J; утверждать «лучше на всех h» только при положительном знаке во всех трёх")
        for m in ("XGBoost", "LightGBM") for h in spec.HS]


def t34(inp: Inputs, res) -> list:
    out = []
    for m in ("XGBoost", "LightGBM", "HAR-J", "LSTM", "GRU"):
        for h in spec.HS:
            c = cell19(inp, "3.4", "3.5", m, "QLIKE H = 1" if h == 1 else f"H = {h}", m, h)
            c["столбец"] = f"H = {h}" + ("" if h == 1 else " (расширение: в оригинале нет)")
            out.append(c)
    keep = [m for m in ("LSTM", "GRU")]
    for h in spec.HS:
        x, hj = (num(t19v(inp, m, h)[1]["qlike_m17"]) for m in ("XGBoost", "HAR-J"))
        for m in keep:
            v = num(t19v(inp, m, h)[1]["qlike_m17"])
            out.append(mk("3.4", m, f"H = {h}: Δ к XGBoost / Δ к HAR-J, %", inp.o("3.5", m, "Δ vs XGBoost") if h == 1 else None, None, None,
                          f"{100 * (v / x - 1):+.1f} / {100 * (v / hj - 1):+.1f}".replace(".", ","), "посчитано", T19_SRC, T19_AGG, 4284,
                          "ряды LSTM/GRU теста 2019 — 4 284 ключа в T2019.csv (в печати 3 910): оценка на общей выборке; сравнение — рекомендованные версии бустингов и HAR-J "
                          "(с КЛ по FIX) против LSTM/GRU M7 без калибровки (КЛ0); вывод «бустинги лучше сетей»: "
                          + ("сохраняется" if v > min(x, num(t19v(inp, "LightGBM", h)[1]["qlike_m17"])) else "НЕ сохраняется")))
    return out


def t35(inp: Inputs, res) -> list:
    out = []
    for m in ("Гибрид", "LightGBM", "XGBoost", "HAR-J", "LSTM", "GRU", "GJR-GARCH"):
        for h in spec.HS:
            c = cell19(inp, "3.5", "3.6", LABEL[m], f"H = {h}", m, h) | {"строка": m}
            if m == "HAR-J":  # R14 (Ж-332): рядом с гибридом — сильнейшая (точная) HAR-J; простая (рекомендованная) — отдельной строкой
                ex, rc = t19v(inp, m, h)
                has = ex["series_id"] != rc["series_id"]  # (144) а: на h22 простой версии нет (точная = рекомендованная) — строки «HAR-J (простая)» нет, число точной под её подписью не ставится
                c |= {"итоговый": num(ex["qlike_m17"]), "объяснение": f"сильнейшая (точная) версия {ex['series_id']} рядом с гибридом (R14); " + (
                    "простая (рекомендованная) — строка «HAR-J (простая)»" if has else "простой версии на этом горизонте нет (точная и рекомендованная — один ряд)")}
                out.append(c)
                if not has:
                    continue
                out.append(mk("3.5", "HAR-J (простая)", f"H = {h}", None, None, None, num(rc["qlike_m17"]), "посчитано", f"{T19_SRC}", T19_AGG, rc["n"],
                              f"простая (рекомендованная) версия {rc['series_id']}; исходного числа диссертации у неё нет (число диссертации — у строки «HAR-J»)"))
                continue
            out.append(c)
    for h in spec.HS:
        rcs = {m: t19v(inp, m, h)[0 if m == "HAR-J" else 1] for m in spec.MODELS}  # HAR-J — точная (сильнейшая), как в строке таблицы
        vals = {m: num(r["qlike_m17"]) for m, r in rcs.items() if r and r["tag"] != "res"}  # резерв — копия чужого ряда, на первое место не претендует (47)
        best = min(vals, key=vals.get)
        kind = "посчитан" if rcs["Гибрид"] and rcs["Гибрид"]["tag"] == "hyb" else "резерв, в сравнение не входит (47)"
        if h == 5:  # (114): гибрид h5 выпуска R8 (P5½) на тесте 2019 не считался; строка — резерв HAR-C справочно
            kind = "P5½ (114) на тесте 2019 не считался; резерв HAR-C — справочно, в сравнение не входит (47)"
        out.append(mk("3.5", "первое место", f"H = {h}", None, None, None, best, f"гибрид: {kind}; (58): не вне выборки отбора", T19_SRC, T19_AGG, 4284,
                      "тест 2019 — историческая процедура, не подтверждение; исторические ориентиры гибрида (блок 11.5) — не таргеты основной выборки"))
    return out
