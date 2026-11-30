"""Р7-FX3 / Р7-FX4: значимость гибрида против сильнейших самостоятельных моделей выпуска FIX R10 (Ж-320 п. 3; STAT_CARD, толкования (98), (121), (125), (127)).

`python3 -W ignore -m models_v2.gl3v.stat.r10_znach --write | --check`. Та же методика и те же функции, что у закрытого `stat.r9_znach` (одно определение: строки, сортировка, форматы числа, p, сильнейшая версия берутся оттуда);
отличаются выпуск (R10: канал гибрида h1 — HG цикла 10), файлы выходов и снимок входов: `STAT/R10_ZNACH.md`, `STAT/R10_ZNACH.csv`, `STAT/INPUTS/r10_znach_ZH.json`. Выходы R9 (`R9_ZNACH.*`) не трогаются.
Строки окон dev и full берёт из `STAT/FINAL_ZH1.csv`, `FINAL_ZH1R.csv`, `FINAL_ZH2.csv`, которые считает `stat.final`.
(127): рядом с full — DM и Холм на окне 2022–2025 (t⁺ ≥ 01.01.2022, вне окна выбора; не отложенная выборка 2026), тем же семейством; считает `stat.r10_oos` при `--write` по сохранённым рядам и снимку `final_FIX.json`
(сверка М17 full и подписей с источником — отказ при расхождении); результат лежит в снимке (ключ `OOS`). Основным статус не становится: статус — по full, столбец источника.
`--check` пересобирает отчёт из снимка (закрытый выпуск не зависит от последующих пересборок живых таблиц), расхождение живых таблиц со снимком — предупреждение, не отказ.
Числа в тексте не вписываются: все — из ячеек источника и снимка; вердикт — столбец статуса источника.
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

from . import r10_oos as O
from . import r9_znach as Z

ROOT, P, SRC, COLS = Z.ROOT, Z.P, Z.SRC, Z.COLS
SNAP = P + "STAT/INPUTS/r10_znach_ZH.json"
OUT_MD, OUT_CSV = P + "STAT/R10_ZNACH.md", P + "STAT/R10_ZNACH.csv"
ZnachError = Z.ZnachError
OOS_COLS = ["М17 гибрида, 2022–2025", "М17 базы, 2022–2025", "Δ, %, 2022–2025", "p, 2022–2025", "p Холма, 2022–2025"]
ALL_COLS = COLS + OOS_COLS
NOTE_OOS = ("Окно 2022–2025 (толкование (127)): пары с t⁺ ≥ 01.01.2022 — вне окна выбора (dev: t⁺ ≤ 31.12.2021); последние сессии 2021 года с целью в 2022 входят. "
            "Это не отложенная выборка 2026. DM (HLN) на D_t окна, односторонний «гибрид лучше»; Холм — тем же семейством и с тем же m, что на full; бутстрапа в этом окне нет. "
            "Основной статус — по full (столбец «Статус»); строка 2022–2025 — доказательство, критерии не меняются.")


def _oos_cells(o: dict | None) -> list:
    if not o or o.get("data") != "да":
        return ["—"] * len(OOS_COLS)
    return [Z._f(o["m17_new"]), Z._f(o["m17_base"]), Z._f(o["delta_pct"], 3), Z._p(o["p1"]), Z._p(o["p_holm"])]


def _oos_index(inp: dict) -> dict:
    return {(r["h"], r["hyp"]): r for r in inp["OOS"]["rows"]}


def build_rows(inp: dict) -> list:
    """Строки источника (`r9_znach.build_rows`) + 5 столбцов окна 2022–2025 (у full; у dev — «—»)."""
    oos = _oos_index(inp)
    return [r + (_oos_cells(oos.get((r[1], r[3]))) if r[0] == "full" else ["—"] * len(OOS_COLS)) for r in Z.build_rows(inp)]


def strongest(inp: dict) -> list:
    """Сильнейшая самостоятельная версия на full (как у R9) + показатели той же пары на окне 2022–2025."""
    oos = _oos_index(inp)
    return [r + _oos_cells(oos.get((r[1], r[4]))) for r in Z.strongest(inp)]


def text(inp: dict, head: str) -> tuple:
    rows, st = build_rows(inp), strongest(inp)
    live = sorted(k for k in inp if k in SRC)
    L = ["# R10 — значимость гибрида против сильнейших самостоятельных моделей (Ж-320 п. 3; окно 2022–2025 — толкование (127))", "",
         "Статус: **разработка, после аудита.** Окно full — 2017–2025 (просмотр); окно dev — 2017–2021; рядом с full — окно 2022–2025 (t⁺ ≥ 01.01.2022, вне окна выбора). Гибрид — канал блока `hybrid` манифеста FIX R10 (подпись канала — в `STAT/FINAL_ZH1.csv`).",
         f"Код: git {head}; модули `models_v2/gl3v/stat/r10_znach.py`, `r10_oos.py`. Генератор: `python3 -W ignore -m models_v2.gl3v.stat.r10_znach --write | --check`.",
         "Входы (sha256, 12 знаков): " + "; ".join(f"`{SRC[k]}` {inp[k]['sha'][:12]}" for k in live) + f"; окно 2022–2025 (расчёт при `--write`) {inp['OOS']['sha'][:12]}; снимок `{SNAP}`.", "",
         "Методика — `STAT/STAT_CARD.md`: DM Харви–Ледбеттера–Ньюбольда на разности потерь QLIKE (по бумаге-дню, лаг по горизонту), одностороннее «гибрид лучше», бутстрап по блокам; "
         "Холм — внутри семейства и окна, m — число строк семейства в этом окне (по своим строкам). Основное семейство — точные версии (толкование (98), (121), (126)); рекомендованные простые — отдельное семейство; "
         "GJR, LSTM, GRU — справочное семейство с отдельным Холмом (в основное не входит). Статус — столбец источника.", "", NOTE_OOS, "",
         "## Сильнейшая самостоятельная версия по М17 full на каждом горизонте", "",
         "| Окно | h | Сильнейшая самостоятельная | М17 базы | Гипотеза | Канал гибрида | М17 гибрида | Δ, % | p (односторонний) | p Холма | Статус | " + " | ".join(OOS_COLS) + " |", "|" + "---|" * (11 + len(OOS_COLS))]
    L += ["| " + " | ".join(str(c).replace("|", "¦") for c in r) + " |" for r in st]
    L += ["", "## Все сравнения", "", "| " + " | ".join(ALL_COLS) + " |", "|" + "---|" * len(ALL_COLS)]
    L += ["| " + " | ".join(str(c).replace("|", "¦") for c in r) + " |" for r in rows] + [""]
    buf = io.StringIO()
    w = Z.csv.writer(buf, lineterminator="\n")
    w.writerow(ALL_COLS)
    w.writerows(rows)
    return "\n".join(L), buf.getvalue()


def cmd_write(root: Path) -> int:
    try:
        inp = Z.read_live(root)
        oos = O.compute_oos(root)
        bad = O.consistency(inp, oos)
        if bad:
            raise ZnachError("окно 2022–2025 не сходится с источником: " + "; ".join(bad))
    except ZnachError as e:
        print(f"ОТКАЗ: {e}")
        return 1
    inp["OOS"] = {"sha": O.sha_rows(oos), "rows": oos}
    md, cs = text(inp, Z.head_sha(root))
    (root / SNAP).parent.mkdir(parents=True, exist_ok=True)
    (root / SNAP).write_text(json.dumps(inp, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    (root / OUT_MD).write_text(md, encoding="utf-8")
    (root / OUT_CSV).write_text(cs, encoding="utf-8")
    print(f"записаны: {OUT_MD}, {OUT_CSV}, {SNAP}")
    return 0


def cmd_check(root: Path) -> int:
    for rel in (SNAP, OUT_MD, OUT_CSV):
        if not (root / rel).is_file():
            print(f"ОТКАЗ: нет файла {rel} (нужен --write)")
            return 1
    inp = json.loads((root / SNAP).read_text(encoding="utf-8"))
    if "OOS" not in inp:
        print("ОТКАЗ: в снимке нет окна 2022–2025 (нужен --write)")
        return 1
    bad = [] if O.sha_rows(inp["OOS"]["rows"]) == inp["OOS"]["sha"] else ["строки окна 2022–2025 в снимке не совпали со своим sha"]
    bad += O.consistency(inp, inp["OOS"]["rows"])
    md, cs = text(inp, "нет git")
    if Z.norm((root / OUT_MD).read_text(encoding="utf-8")) != Z.norm(md):
        bad.append(f"{OUT_MD} расходится с пересборкой из снимка")
    if (root / OUT_CSV).read_text(encoding="utf-8") != cs:
        bad.append(f"{OUT_CSV} расходится с пересборкой из снимка")
    try:
        live = Z.read_live(root)
        if any(live[k]["sha"] != inp[k]["sha"] for k in live if k in inp):
            print("предупреждение: живые таблицы FINAL_ZH* изменены после снимка (закрытый выпуск сверяется со снимком)")
    except ZnachError:
        pass
    if bad:
        print("ОТКАЗ: " + "; ".join(bad))
        return 1
    print("сверка ок")
    return 0


def main(argv: list) -> int:
    cmds = {"--write": cmd_write, "--check": cmd_check}
    if len(argv) != 1 or argv[0] not in cmds:
        print("использование: python3 -W ignore -m models_v2.gl3v.stat.r10_znach --write | --check", file=sys.stderr)
        return 2
    return cmds[argv[0]](ROOT)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
