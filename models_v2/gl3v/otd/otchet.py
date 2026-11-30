"""Отчёт владельцу выпуска FIX R10 (Р7-FX3, Ж-320): `docs/otchety/gl3v/OTCHET_R10.md`. Отчёт R9 (`OTCHET_2026-11-30.md`) — закрытый файл, этим генератором не сверяется.

`python3 -W ignore -m models_v2.gl3v.otd.otchet --write | --check | --check-known`. Все числа — из таблиц и рядов (манифесты FIX, `OTD`, `STAT`, `T4`), в текст генератора не вписываются (№ 138 / 151);
разделы (а)–(е): таблица семи моделей, сложность и граница Парето, прогресс гибрида по циклам, значимость гибрида, HAR-J до и после, что изменилось с R9.
Разделы (а), (в), (д) — те же построители, что у `otd.build` (одно определение); (б) — `STAT/SLOZHNOST.csv` и `SLOZHNOST_V2.csv`; (г) — `STAT/R10_ZNACH.csv` (`stat.r10_znach`); (е) — манифесты FIX текущего и предыдущего выпуска.
Номер выпуска — `REL`; манифест другого выпуска — отказ (отчёт пишется под свой выпуск, не под любой).
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

from . import harj, hyb_a, render, t1
from .render import Doc, Section
from .src import DASH, P, ROOT, OtdError, Src, fmt, md_row, num

REL = 10  # выпуск FIX, под который написан отчёт; предыдущий — REL − 1
OUT = P + f"OTCHET_R{REL}.md"
GEN_NEW = "python3 -W ignore -m models_v2.gl3v.otd.otchet --write | --check | --check-known"
SLOZ, SLOZ2, ZNACH = P + "STAT/SLOZHNOST.csv", P + "STAT/SLOZHNOST_V2.csv", P + f"STAT/R{REL}_ZNACH.csv"
COLS_B = ["Модель", "h", "Версия", "Роль", "КЛ", "QLIKE (М17 dev)", "Признаков", "Параметров", "Компонентов", "Деревьев (среднее)", "Время обучения, с", "Время прогноза, мс", "Рекомендована", "Парето по параметрам", "Парето по признакам"]
COLS_E = ["Модель", "h", f"R{REL - 1}: рекомендованная", f"М17 full R{REL - 1}", f"R{REL}: рекомендованная", f"М17 full R{REL}", "Δ, % (минус — лучше)", f"R{REL - 1}: точная", f"R{REL}: точная"]
CYC_FULL = {8: P + "T4/C8/C8_FULL_STATS.csv", 9: P + "T4/C9/C9_FULL_STATS.csv", 10: P + "T4/C10/C10_FULL_STATS.csv"}


def _sloz(src: Src) -> list:
    v1, v2 = src.csv(SLOZ), src.csv(SLOZ2)
    two = {(r["h"], r["model"], r["version"]): r for r in v2}
    rows = []
    for r in v1:
        o = two.get((r["h"], r["model"], r["version"]), {})
        rows.append([r["model"], r["h"], r["version"], r["role"].split(":")[0], r["kl"], fmt(num(r["m17_dev"])), r["features"] or DASH, r["params"] or DASH,
                     o.get("components") or DASH, fmt(num(r["trees_mean"]), 0) if num(r["trees_mean"]) is not None else DASH,
                     fmt(num(o.get("fit_s")), 4) if num(o.get("fit_s")) is not None else "не измерено", fmt(num(o.get("pred_ms")), 3) if num(o.get("pred_ms")) is not None else "не измерено",
                     r["recommended"], r["pareto_params"] or DASH, r["pareto_features"] or DASH])
    if not rows:
        raise OtdError("SLOZHNOST.csv пуст")
    return rows


def _prev_release(src: Src, h: int, cur: dict) -> dict:
    """Манифест FIX предыдущего выпуска (релиз − 1) из архива `FIX/arhiv/`; нет — отказ."""
    if int(cur["release"]) != REL:
        raise OtdError(f"FIX_h{h}.json: выпуск R{cur['release']}, а отчёт написан под R{REL} (генератор правят вместе с выпуском)")
    want = int(cur["release"]) - 1
    for p in sorted((src.root / P / "FIX/arhiv").glob(f"FIX_h{h}_*.json")):
        d = src.json(str(p.relative_to(src.root)))
        if d.get("release") == want and d.get("h", h) == h:
            return d
    raise OtdError(f"нет архива FIX_h{h}_*.json выпуска R{want}")


def _pick(d: dict, model: str, what: str):
    vs = [v for v in d["versions"] if v["model"] == model]
    if what == "rec":
        got = [v for v in vs if v["recommended"]]
    else:
        got = [v for v in vs if v["role"] == "exact"]
    return got[0] if len(got) == 1 else None


def _changes(src: Src) -> list:
    rows = []
    for h in (1, 5, 22):
        cur = src.json(P + f"FIX/FIX_h{h}.json")
        old = _prev_release(src, h, cur)
        for m in ("HAR-J", "XGBoost", "LightGBM"):
            a, b, ea, eb = _pick(old, m, "rec"), _pick(cur, m, "rec"), _pick(old, m, "exact"), _pick(cur, m, "exact")
            if not (a and b):
                continue
            d = (b["m17_full_cal"] / a["m17_full_cal"] - 1) * 100
            rows.append([m, str(h), f"{a['series_id']} ({a['kl']})", fmt(a["m17_full_cal"]), f"{b['series_id']} ({b['kl']})", fmt(b["m17_full_cal"]), fmt(d, 2),
                         f"{ea['series_id']} ({ea['kl']})" if ea else DASH, f"{eb['series_id']} ({eb['kl']})" if eb else DASH])
        ho, hc = old["hybrid"], cur["hybrid"]
        d = (hc["numbers"]["m17_full"] / ho["numbers"]["m17_full"] - 1) * 100
        rows.append(["Гибрид", str(h), f"{ho['id']} ({ho['stage']})", fmt(ho["numbers"]["m17_full"]), f"{hc['id']} ({hc['stage']})", fmt(hc["numbers"]["m17_full"]), fmt(d, 2), DASH, DASH])
    return rows


def _full_cycles(src: Src) -> Section:
    cols = ["Цикл", "h", "М17 full гибрида", "База B0 на full", "Источник"]
    rows = []
    for n, f in CYC_FULL.items():
        seen = set()
        for r in src.csv(f):
            if r["h"] in seen:
                continue
            seen.add(r["h"])
            rows.append([f"C{n}", r["h"], fmt(num(r["m17_hyb"])), DASH, f])
    for r in src.csv(hyb_a.C7_STATS):
        if r["base"] == "H":
            rows.append(["C7", r["h"], fmt(num(r["m17_F"])), DASH, hyb_a.C7_STATS])
    rows.sort(key=lambda r: (int(r[1]), int(r[0][1:])))
    return Section("(в2) М17 full гибрида по циклам (считался только принятый на dev ступень; окно full 2017–2025 — просмотр)", cols, rows,
                   note="Цикл без строки на горизонте — full не считался (ступень не принята или цикл не затрагивал горизонт). Ориентир цели — столбец «Цель» таблицы (а).", key=2, tag="(в2)")


def _formulas(src: Src) -> Section:
    """Формулы версий HAR-J выпуска R10 (те же версии, что в R9) — слова карточек листов (`T1/S7/S7_CARD.md`, `T1/C10/C10_DEV.md`); новых формулировок генератор не вводит."""
    s7, c10 = src.text(P + "T1/S7/S7_CARD.md"), src.text(P + "T1/C10/C10_DEV.md")
    rows = []
    for cand in ("E2", "P6"):
        r = md_row(s7, cand)
        if r is None or len(r) < 5:
            raise OtdError(f"S7_CARD.md: нет строки кандидата {cand}")
        rows.append(["T1S7.h5.Z.E2P6", cand, r[1], r[2], r[3], P + "T1/S7/S7_CARD.md"])
    for cand, sid in (("E1", "T1c10.E1"), ("J1a", "T1c10.J1a"), ("J1b", "T1c10.J1b")):
        r = md_row(c10, cand)
        if r is None or len(r) < 2:
            raise OtdError(f"C10_DEV.md: нет строки кандидата {cand}")
        rows.append([sid, cand, r[1], DASH, DASH, P + "T1/C10/C10_DEV.md"])
    return Section(f"(д2) Спецификации версий HAR-J выпуска R{REL} (слова карточек листов)", ["Версия", "Ступень", "Что изменено", "Описание члена", "Формула", "Источник"], rows, key=2, tag="(д2)",
                   note="Точная версия `T1-FULL-FINAL` и версии HAR-RV — `T1/S4/SPEC_MIN.md`; число признаков и параметров версий — таблица (д).")


def _znach(src: Src) -> Section:
    rows = [r for r in src.csv(ZNACH) if r["Окно"] == "full"]
    cols = ["h", "Семейство", "Гипотеза", "Канал гибрида", "База", "М17 гибрида", "М17 базы", "Δ, % (плюс — гибрид лучше)", "p (односторонний)", "p Холма", "m семейства", "Статус"]
    out = [[r["h"], r["Семейство"], r["Гипотеза"], r["Канал гибрида"], r["База"], r["М17 гибрида"], r["М17 базы"], r["Δ, % (плюс — гибрид лучше)"], r["p (односторонний)"], r["p Холма"], r["m семейства"], r["Статус"]]
           for r in sorted(rows, key=lambda r: (r["Семейство"], int(r["h"]), r["Гипотеза"]))]
    return Section(f"(г) Значимость гибрида против сильнейших самостоятельных моделей (окно full; DM, Холм по семейству; `STAT/R{REL}_ZNACH.md`)", cols, out, key=3, tag="(г)",
                   note="Основное семейство — точные версии, рекомендованные простые и справочные GJR / LSTM / GRU — отдельные семейства с отдельным Холмом (толкования (98), (121)). "
                        f"Окно dev и таблица «сильнейшая самостоятельная версия» — `STAT/R{REL}_ZNACH.md`. Статус — по принятому критерию, не по достижению цели (66).")


def build(src: Src) -> Doc:
    used: dict = {}  # вложенные `scope()` Src сравнивают словари по значению — входы собираются из отдельных последовательных областей
    d1, dh = t1.build(src), harj.build(src)
    used |= d1.used | dh.used
    with src.scope() as own:
        sa = d1.sections[0]
        sa = Section("(а) Семь моделей на трёх горизонтах", sa.cols, sa.rows, note="Текущая М17 — М17 full 2017–2025 рекомендованной версии выпуска FIX R10; «Лучшая версия» — точная (сильнейшая), «Простая версия» — простая. Подробные пояснения и источники — `OTD/OTD_T1.md`.", key=2, tag="(а)")
        rows_b = _sloz(src)
        sb = Section("(б) Сложность моделей: QLIKE, признаки, параметры, компоненты, время; граница Парето «точность — сложность»", COLS_B, rows_b, key=3, tag="(б)",
                     note="QLIKE — М17 dev (окно 2017–2021, шкала О). Парето — версия не доминируется другой версией того же горизонта и модели по паре (QLIKE, параметры) либо (QLIKE, признаки); "
                          "рисунки — `STAT/PARETO_h{1,5,22}.png`. Компонентов, время обучения и прогноза — из закрытой таблицы `STAT/SLOZHNOST_V2.csv` там, где измерялись; «не измерено» — измерителя нет (не оценка).")
        sc = hyb_a.cycles(src)
        sc = Section("(в) Прогресс гибрида по циклам C1–C10 по горизонтам: М17 dev, принято / нет, механизм (имя ступени)", sc.cols, sc.rows, note=sc.note, key=sc.key, tag="(в)")
        sc2 = _full_cycles(src)
        sg = _znach(src)
        sd = dh.sections[0]
        sd = Section("(д) HAR-J до и после исправления: формулы (по версиям), параметры, М17", sd.cols, sd.rows, note=sd.note, hide=sd.hide, key=sd.key, tag="(д)")
        sf = _formulas(src)
        se = Section(f"(е) Что изменилось с выпуском R{REL - 1} (рекомендованные и точные версии, канал гибрида; М17 full)", COLS_E, _changes(src), key=2, tag="(е)")
    used |= own
    notes = [
        f"Выпуск FIX R{REL} (ветка `gl3-v`): самостоятельные версии — как в R{REL - 1} (рекомендованные простые HAR-J h5 `T1S7.h5.Z.E2P6` и h22 `T1c10.J1b`, XGBoost h1 `T2S5.S1` и h5 `T2S5.K2`, LightGBM h5 `T3S4.h5.S1`); "
        "канал гибрида — цикл 10 (h1: HG, деревья над HH½ цикла 8; независимая проверка `VERIFY_C10` — воспроизведено с замечаниями), цикл 9 (h5, h22), как в R9. "
        "Прежние рекомендованные и точные версии сохранены отдельными строками манифестов. Отложенная выборка 2026 года не открывалась.",
        "Числа — только из таблиц и рядов; `--check` пересобирает отчёт из источников и сверяет побайтно. Первая цифра гибрида — потолок: каналы выбраны после просмотра (114); подтверждение — отложенная проверка (Ж7).",
    ]
    return Doc(f"OTCHET_R{REL}", f"Отчёт владельцу — выпуск FIX R{REL}, гибрид и самостоятельные модели", notes, [sa, sb, sc, sc2, sg, sd, sf, se], used)


def text(src: Src, head: str) -> str:
    return render.md_text(build(src), head).replace(render.GEN, GEN_NEW)


def cmd_write(root: Path = ROOT) -> int:
    try:
        t = text(Src(root), render.head_sha(Path(root)))
    except OtdError as e:
        print(f"ОТКАЗ: {e}")
        return 1
    (Path(root) / OUT).write_text(t, encoding="utf-8")
    print(f"записан {OUT}")
    return 0


def cmd_check(root: Path = ROOT) -> int:
    p = Path(root) / OUT
    if not p.is_file():
        print(f"ОТКАЗ: нет файла {OUT} (нужен --write)")
        return 1
    try:
        t = text(Src(root), "нет git")
    except OtdError as e:
        print(f"ОТКАЗ: {e}")
        return 1
    if render.norm(p.read_text(encoding="utf-8")) != render.norm(t):
        print(f"ОТКАЗ: {OUT} расходится с пересборкой из источников (нужен --write)")
        return 1
    print("сверка ок")
    return 0


def cmd_known() -> int:
    """Известный ответ: подменённое число отчёта ловится сверкой; в тексте генератора нет вписанных чисел отчёта (цифры только в именах файлов, версиях и номерах пунктов)."""
    src = Src(ROOT)
    t = text(src, "нет git")
    m = re.search(r"\| (\d,\d{4}) \|", t)
    if not m:
        print("ОТКАЗ: в отчёте не найдено число для подмены")
        return 1
    bad = t.replace(m.group(0), "| 9,9999 |", 1)
    if render.norm(bad) == render.norm(t):
        print("ОТКАЗ: подмена числа не ловится")
        return 1
    src_text = Path(__file__).read_text(encoding="utf-8")
    typed = re.findall(r"(?<![\w.`/-])0,\d{3,}(?![\w])", src_text)
    if typed:
        print(f"ОТКАЗ: в тексте генератора вписанные числа: {typed[:3]}")
        return 1
    print("известный ответ ок: подмена числа ловится; вписанных чисел в генераторе нет")
    return 0


def main(argv: list) -> int:
    cmds = {"--write": lambda: cmd_write(), "--check": lambda: cmd_check(), "--check-known": cmd_known}
    if len(argv) != 1 or argv[0] not in cmds:
        print(f"использование: {GEN_NEW} (неизвестный аргумент: {argv})", file=sys.stderr)
        return 2
    return cmds[argv[0]]()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
