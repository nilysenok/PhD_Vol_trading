"""Таблица теста 2019: CSV и MD из строк расчёта (генератор; числа не вписываются вручную)."""
from __future__ import annotations

import csv
import io

from . import spec

FIELDS = ["model", "version", "tag", "h", "id", "kl", "series_id", "n_inputs", "seeds", "n", "n_tickers", "qlike_pool", "qlike_m17",
          "diss_t35", "diff_pool_vs_diss", "printed_pool", "printed_m17", "note"]
VERSION = {"exact": "точная", "rec": "рекомендованная", "both": "точная = рекомендованная", "m7": "M7, КЛ0",
           "ref": "справочно: прежняя точная (исходная полная, до (59))", "refr": "справочно: прежняя рекомендованная (заменена)", "hyb": "D1 (C2) над B0 = L, шаг Y = 2019"}
REF_NOTE = "справочно: роль «точная» до (59), теперь не наиболее точная; в выборе не участвует"
REFR_NOTE = "справочно: прежняя рекомендованная версия, заменена новым выпуском FIX (id пары — прежний, (105)); в выборе не участвует"
HARRV = {"T1S.S1", "T1S2.R1", "T1U.K6x0", "T1-U5-K6x0"}
HARRV_NOTE = "; HAR-RV без компоненты скачков — контроль, не замена HAR-J (101)"
HYB_NOTE = "гибрид h1: D1 над B0 = L, обучение t⁺ ≤ 2018-12-31, подбора на 2019 нет; D1 выбрана на dev 2018–2021, включающем 2019 (58)"
RES_NOTE = "резерв = {m} (47), (63): побитная копия ряда {i}, расчёта нет; в достижение целей не входит"
RES_NOTE_H5 = ("гибрид h5 — C7 ANC (109): на тесте 2019 не считался (ряд C7 ANC — скользящая валидация 2017–2025, не обучение ≤ 2018; (46)); "
               "строка — справочно резерв = {m} (47): побитная копия ряда {i}, расчёта нет; в достижение целей не входит")
HEAD = ("# Тест 2019: шесть моделей × три горизонта, исторические числа рядом (лист Р4-T2019)\n\n"
        "> **Тест 2019 — не вне выборки отбора** (толкование (58)): версии моделей выбирались на dev 2017–2021, а он включает 2019. "
        "Здесь параметры не подбирались: версии заданы манифестами `FIX/FIX_h*.json` (`T2019_FIX_SNAP.json` — журнал входов на момент записи; `--check` пересобирает таблицу из рядов по живым манифестам, допуск 0: текст таблицы и ряды совпадают побитно, число манифеста — с допуском 1,5·10⁻⁴), "
        "оценка — только строки 2019. «Справочно» — прежние версии роли «точная» до переиздания FIX по (59): исходные полные, не наиболее точные. "
        "Ряды теста 2019 считаются отдельно от М17 full (толкование (46)) и в выборе моделей не участвуют; «исходная» и «М17» — две агрегации, "
        "не смешиваются. Статус: «после аудита, разработка, тест 2019». Полная спецификация — `T2019_SPEC.md`, гибрид — `T2019_HYB_SPEC.md`: "
        "h1 — D1 над B0 = L, шаг 2019 (обучение t⁺ ≤ 2018-12-31, ряд не из полной выборки); h5, h22 — резерв (47), побитная копия ряда модели теста 2019, в достижение не входит; "
        "канал гибрида h5 с выпуска FIX R7 — C7 ANC (109), на тесте 2019 он не считался, строка h5 — копия резерва HAR-C, справочно.\n\n")


def build_rows(units_rows: list, printed: dict, hist: dict) -> list:
    """Строки CSV: версии моделей по h (+ строка гибрида «будет после цикла 4») с историческими числами и пересчётом печатных рядов."""
    out = []
    for r in units_rows:
        d = hist.get((r["model"], r["h"]))
        p = printed.get((r["model"], r["h"]))
        note = {"ref": REF_NOTE, "refr": REFR_NOTE, "hyb": HYB_NOTE, "res": (RES_NOTE_H5 if r["h"] == 5 else RES_NOTE).format(m=r["series_id"].removeprefix("резерв = "), i=r.get("res_id", ""))}.get(r["tag"], "")
        note += HARRV_NOTE if r["tag"].startswith("ref") and r["series_id"] in HARRV else ""
        out.append({"model": r["model"], "version": r["series_id"] if r["tag"] == "res" else VERSION[r["tag"]], "tag": r["tag"], "h": r["h"], "id": r["id"], "kl": r["kl"], "series_id": r["series_id"],
                    "n_inputs": r["n_inputs"], "seeds": r["seeds"], "n": r["n"], "n_tickers": r["n_tickers"],
                    "qlike_pool": f"{r['pool']:.4f}", "qlike_m17": f"{r['m17']:.4f}", "diss_t35": d,
                    "diff_pool_vs_diss": None if d is None else f"{r['pool'] - d:+.4f}",
                    "printed_pool": None if p is None else f"{p['pool']:.4f}", "printed_m17": None if p is None else f"{p['m17']:.4f}",
                    "note": note})
    have = {r["h"] for r in units_rows if r["model"] == "Гибрид"}
    for h in (h for h in spec.HS if h not in have):  # гибрид теста 2019 не посчитан (нет единицы)
        out.append({"model": "Гибрид", "version": "будет после цикла 4", "tag": "later", "h": h, "id": "", "diss_t35": hist.get(("Гибрид", h)),
                    "note": "ряд гибрида теста 2019 считается после цикла 4 (Р4-T4C4)"})
    tags = ("exact", "rec", "both", "ref", "refr", "m7", "hyb", "res", "later")
    key = lambda r: (spec.ORDER.index(r["model"]), tags.index(r["tag"]), r["h"])  # noqa: E731
    return sorted(out, key=key)


def to_csv(rows: list) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, FIELDS, lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({k: ("" if r.get(k) is None else r[k]) for k in FIELDS})
    return buf.getvalue()


def _fmt(x, nd: int | None = None) -> str:
    """Число — с десятичной запятой (float без `nd` — кратчайшая запись); текст (id ряда, КЛ) не трогается."""
    if x in (None, ""):
        return "—"
    s = (f"{x:.{nd}f}" if nd is not None else f"{x:g}") if isinstance(x, float) else str(x)
    try:
        float(s)
    except ValueError:
        return s
    return s.replace(".", ",")


def _table(rows: list, col: str, title: str) -> str:
    """Строки — модель/версия; столбцы — h; рядом табл. 3.5."""
    lines = [f"## {title}\n", "| Модель | Версия | h = 1 | h = 5 | h = 22 | табл. 3.5: h = 1 | h = 5 | h = 22 |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for m, label, tags in _display(rows):
        c = {r["h"]: r for r in rows if r["model"] == m and r["tag"] in tags}
        vals = [(_fmt(c[h].get(col)) if h in c and "later" not in tags else "—") for h in spec.HS]
        hist = [_fmt(next((r["diss_t35"] for r in rows if r["model"] == m and r["h"] == h and r["diss_t35"] is not None), None), 3) for h in spec.HS]
        lines.append(f"| {m} | {label} | " + " | ".join(vals + hist) + " |")
    return "\n".join(lines) + "\n\n"


def _display(rows: list) -> list:
    """Строки сводных таблиц: (модель, подпись версии, теги). Точная и рекомендованная — отдельные строки, `both` входит в обе."""
    out = []
    for m in dict.fromkeys(r["model"] for r in sorted(rows, key=lambda r: spec.ORDER.index(r["model"]))):
        all_tags = {r["tag"] for r in rows if r["model"] == m}
        tags = all_tags - {"ref", "refr"}
        if tags == {"later"}:
            out.append((m, "будет после цикла 4", ("later",)))
        elif tags <= {"hyb", "res"}:
            out.append((m, "h1 — D1 над B0 = L; h5 — C7 ANC на тесте 2019 не считался, справочно резерв (47); h22 — резерв (47)", ("hyb", "res")))
        elif tags == {"m7"}:
            out.append((m, VERSION["m7"], ("m7",)))
        elif tags == {"both"}:
            out.append((m, VERSION["both"], ("both",)))
        else:
            out += [(m, "точная", ("exact", "both")), (m, "рекомендованная", ("rec", "both"))]
        if "ref" in all_tags:
            out.append((m, VERSION["ref"], ("ref",)))
        if "refr" in all_tags:
            out.append((m, VERSION["refr"], ("refr",)))
    return out


def _numbers(rows: list) -> str:
    keys = list(dict.fromkeys((r["model"], r["version"]) for r in rows if r.get("n") not in (None, "")))
    lines = ["## Число наблюдений и версии\n", "| Модель | Версия | КЛ | вход. | зёрен | n (h = 1 / 5 / 22) | бумаг | ряд (h = 1 / 5 / 22) |", "|---|---|---|---:|---:|---|---:|---|"]
    for m, v in keys:
        c = {r["h"]: r for r in rows if (r["model"], r["version"]) == (m, v) and r.get("n") not in (None, "")}
        g = lambda k: " / ".join(_fmt(c[h].get(k)) if h in c else "—" for h in spec.HS)  # noqa: E731
        lines.append(f"| {m} | {v} | {g('kl')} | {g('n_inputs')} | {g('seeds')} | {g('n')} | {g('n_tickers')} | {g('series_id')} |")
    return "\n".join(lines) + "\n\n"


def _printed(rows: list) -> str:
    lines = ["## Печатные ряды теста 2019, пересчёт (сверка с табл. 3.5)\n", "| Модель | h | печатный ряд, пул | печатный ряд, М17 | табл. 3.5 | печатный ряд − табл. 3.5 |", "|---|---:|---:|---:|---:|---:|"]
    seen = set()
    for r in rows:
        if r.get("printed_pool") and (r["model"], r["h"]) not in seen:
            seen.add((r["model"], r["h"]))
            d = float(r["printed_pool"]) - r["diss_t35"]
            lines.append(f"| {r['model']} | {r['h']} | {_fmt(r['printed_pool'])} | {_fmt(r['printed_m17'])} | {_fmt(r['diss_t35'], 3)} | {_fmt(f'{d:+.4f}')} |")
    return "\n".join(lines) + "\n\n"


def to_md(rows: list, boundary: list, rerun: list | None) -> str:
    b = ["## Граница шага 2019 (реальные пары)\n", "| h | режим | обучение, пар | t⁺ макс. | блок ранней остановки, пар | из них с t⁺ в 2019 | тест, пар |", "|---:|---|---:|---|---:|---:|---:|"]
    b += [f"| {x['h']} | {x['mode']} | {x['n_train']} | {x['train_tp_max']} | {x['n_val']} | {x['val_tp_in_2019']} | {x['n_test']} |" for x in boundary]
    rr = ["", "## Повторный расчёт HAR-J FINAL на шаге 2019\n", "| h | строк | макс. |Δ ln ŷ| | побитно |", "|---:|---:|---:|---|"]
    rr += [f"| {x['h']} | {x['n']} | {x['max_abs_diff']:.3g} | {'да' if x['bitwise'] else 'нет'} |" for x in (rerun or [])] if rerun else ["| — | не выполнен | — | — |"]
    return (HEAD + _table(rows, "qlike_pool", "Исходная агрегация диссертации: пул строк 2019, QLIKE") + _table(rows, "qlike_m17", "М17: среднее по 17 бумагам, QLIKE")
            + _numbers(rows) + _printed(rows) + "\n".join(b) + "\n" + "\n".join(rr) + "\n")
