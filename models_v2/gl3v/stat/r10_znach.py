"""Р7-FX3: значимость гибрида против сильнейших самостоятельных моделей выпуска FIX R10 (Ж-320 п. 3; STAT_CARD, толкования (98), (121), (125)).

`python3 -W ignore -m models_v2.gl3v.stat.r10_znach --write | --check`. Та же методика и те же функции, что у закрытого `stat.r9_znach` (одно определение: строки, сортировка, форматы числа, p, сильнейшая версия берутся оттуда);
отличаются выпуск (R10: канал гибрида h1 — HG цикла 10), файлы выходов и снимок входов: `STAT/R10_ZNACH.md`, `STAT/R10_ZNACH.csv`, `STAT/INPUTS/r10_znach_ZH.json`. Выходы R9 (`R9_ZNACH.*`) не трогаются.
Ничего не считает заново: берёт строки `STAT/FINAL_ZH1.csv`, `FINAL_ZH1R.csv`, `FINAL_ZH2.csv`, которые считает `stat.final`. `--check` пересобирает отчёт из снимка (закрытый выпуск не зависит от последующих пересборок живых таблиц),
расхождение живых таблиц со снимком — предупреждение, не отказ. Числа в тексте не вписываются: все — из ячеек источника; вердикт — столбец статуса источника.
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

from . import r9_znach as Z

ROOT, P, SRC, COLS = Z.ROOT, Z.P, Z.SRC, Z.COLS
SNAP = P + "STAT/INPUTS/r10_znach_ZH.json"
OUT_MD, OUT_CSV = P + "STAT/R10_ZNACH.md", P + "STAT/R10_ZNACH.csv"
ZnachError = Z.ZnachError


def text(inp: dict, head: str) -> tuple:
    rows = Z.build_rows(inp)
    st = Z.strongest(inp)
    L = ["# R10 — значимость гибрида против сильнейших самостоятельных моделей (Ж-320 п. 3)", "",
         "Статус: **разработка, после аудита.** Окно full — 2017–2025 (просмотр); окно dev — 2017–2021. Гибрид — канал блока `hybrid` манифеста FIX R10 (подпись канала — в `STAT/FINAL_ZH1.csv`).",
         f"Код: git {head}; модуль `models_v2/gl3v/stat/r10_znach.py`. Генератор: `python3 -W ignore -m models_v2.gl3v.stat.r10_znach --write | --check`.",
         "Входы (sha256, 12 знаков): " + "; ".join(f"`{SRC[k]}` {v['sha'][:12]}" for k, v in sorted(inp.items())) + f"; снимок `{SNAP}`.", "",
         "Методика — `STAT/STAT_CARD.md`: DM Харви–Ледбеттера–Ньюбольда на разности потерь QLIKE (по бумаге-дню, лаг по горизонту), одностороннее «гибрид лучше», бутстрап по блокам; "
         "Холм — внутри семейства и окна, m — число строк семейства в этом окне (по своим строкам). Основное семейство — точные версии (толкование (98), (121)); рекомендованные простые — отдельное семейство; "
         "GJR, LSTM, GRU — справочное семейство с отдельным Холмом (в основное не входит). Статус — столбец источника.", "",
         "## Сильнейшая самостоятельная версия по М17 full на каждом горизонте", "",
         "| Окно | h | Сильнейшая самостоятельная | М17 базы | Гипотеза | Канал гибрида | М17 гибрида | Δ, % | p (односторонний) | p Холма | Статус |", "|" + "---|" * 11]
    L += ["| " + " | ".join(str(c).replace("|", "¦") for c in r) + " |" for r in st]
    L += ["", "## Все сравнения", "", "| " + " | ".join(COLS) + " |", "|" + "---|" * len(COLS)]
    L += ["| " + " | ".join(str(c).replace("|", "¦") for c in r) + " |" for r in rows]
    L += [""]
    buf = io.StringIO()
    w = Z.csv.writer(buf, lineterminator="\n")
    w.writerow(COLS)
    w.writerows(rows)
    return "\n".join(L), buf.getvalue()


def cmd_write(root: Path) -> int:
    try:
        inp = Z.read_live(root)
    except ZnachError as e:
        print(f"ОТКАЗ: {e}")
        return 1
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
    md, cs = text(inp, "нет git")
    bad = []
    if Z.norm((root / OUT_MD).read_text(encoding="utf-8")) != Z.norm(md):
        bad.append(f"{OUT_MD} расходится с пересборкой из снимка")
    if (root / OUT_CSV).read_text(encoding="utf-8") != cs:
        bad.append(f"{OUT_CSV} расходится с пересборкой из снимка")
    try:
        live = Z.read_live(root)
        if any(live[k]["sha"] != inp[k]["sha"] for k in inp):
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
