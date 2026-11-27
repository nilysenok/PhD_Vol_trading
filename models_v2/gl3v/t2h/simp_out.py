"""Р3-T2H: ряды калиброванной простой версии h = 1 на диск и отчёт `T2/FIX/SIMP_H1.md` (`--write` | `--check`; `--check` ничего не пишет)."""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import pandas as pd

from models_v2.gl3v.common import reestr
from models_v2.gl3v.kal import pit
from models_v2.gl3v.t2h import cal, simp
from models_v2.gl3v.upr import series, spec as S

DOC = simp.S.ROOT / "docs/otchety/gl3v/T2/FIX"
MD = DOC / "SIMP_H1.md"
F = lambda x, n=4: f"{x:.{n}f}".replace(".", ",")  # noqa: E731


cal_path, save_cal = simp.cal_path, simp.save_cal  # запись ряда КЛ2 — в `simp.compute` до строки res


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def row(name: str, x: dict, d: dict) -> list:
    a, b = x["full"]["a"], x["full"]["b"]
    return [name, F(x["goal"], 3), F(a["m17"]), F(b["m17"]), F(d["ratio"], 4), F(x["full"]["d1"]["a"]), F(x["full"]["d1"]["b"]), F(x["dev"]["a"]["m17"]), F(x["dev"]["b"]["m17"]),
            F(x["p1_dev"], 4), F(x["p1_full"], 4), "да" if d["ok_goal"] else "нет", "да" if d["ok_dev"] else "нет", d["recommended"]]


def tab(head: list, rows: list) -> str:
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def robust_rows(x: dict) -> list:
    out = []
    for w, lab in (("a", "точная T2-FULL + КЛ2"), ("b", "простая T2H.Kv + КЛ2")):
        r = x["full"][w]
        out.append([lab, F(r["m17"]), F(r["median"]), f"{F(r['max'])} ({r['max_ticker']})", F(r["loto"]["range"]), F(r["crisis"]["без 2020"]), F(r["crisis"]["без 2022"])]
                   + [F(r["by_year"][y], 3) for y in S.FULL_YEARS])
    return out


def build() -> str:
    raw, cl = simp.stats_raw(), simp.stats_cal()
    reg = {r["id"]: r for r in reestr.read() if r["kind"] == "reg" and r["id"] in (simp.CELL.uid, simp.CAL_ID) and r["h"] == str(simp.H)}
    head = ["вариант", "цель", "М17 full точная", "М17 full простая", "простая / точная", "D1 full точная", "D1 full простая", "М17 dev точная", "М17 dev простая",
            "p1 dev (точная лучше)", "p1 full", "цель достигнута простой", "dev: не хуже (p1 ≥ 0,05)", "рекомендованная"]
    t = tab(head, [row("без калибровки (как U)", raw, raw["decision"]), row("с КЛ2 у обеих сторон", cl, cl["decision"])])
    nb = {w: cl["full"]["b"][w] for w in ("n_impr", "n_worse", "n_eq")}
    years = tab(["ряд", "М17 full", "медиана бумаг", "худшая бумага", "LOTO размах", "без 2020", "без 2022"] + [str(y) for y in S.FULL_YEARS], robust_rows(cl))
    return "\n\n".join([
        "# SIMP_H1 — упрощение XGBoost h = 1 с КЛ2 (лист Р3-T2H, правило (10))",
        f"Статус: **исследовательский результат**, full 2017–2025; кандидат объявлен до счёта (K-v: {raw['params']['simple']} входов HARJ_D0 против {raw['params']['precise']}, спецификация записанного dev-ряда `T2-K-v` h1), "
        f"КЛ2 задана листом, не выбирается. Регистрация до счёта: `{simp.CELL.uid}` ({reg[simp.CELL.uid]['time']}), `{simp.CAL_ID}` ({reg[simp.CAL_ID]['time']}); N программы +2. Независимой проверки нет: статус (29) не присвоен.",
        "Правило (10): простая — М17 full ≤ цели и на dev не хуже точной (p1 ≥ 0,05, DM NW, «точная лучше»); рекомендованная — простая, если её М17 full не хуже точной больше чем на 2 %. "
        "Точная — `T2-FULL` h = 1 (среднее потерь трёх зёрен, толкование (9)). Dev с КЛ2 — строгое окно t⁺ ≤ 31.12.2021 (подвыборка калиброванного ряда по протоколу KAL).",
        "## 1. Правило (10)\n\n" + t,
        f"Без калибровки простая хуже точной на dev (p1 = {F(raw['p1_dev'], 4)} < 0,05) и не достигает цели: рекомендованная — точная. С КЛ2 у обеих сторон простая лучше и на full "
        f"({F(cl['full']['b']['m17'])} против {F(cl['full']['a']['m17'])}), и на dev не хуже по DM (p1 = {F(cl['p1_dev'], 4)}); рекомендованная — {cl['decision']['recommended']}. "
        f"Разность по бумагам (простая против точной): лучше {nb['n_impr']}, хуже {nb['n_worse']}, равно {nb['n_eq']}.",
        "## 2. Устойчивость с КЛ2 (М17 по годам даты прогноза)\n\n" + years,
        "## 3. Честная половина и оговорки\n\n"
        f"- Dev простая с КЛ2 хуже точной ({F(cl['dev']['b']['m17'])} против {F(cl['dev']['a']['m17'])}), на full лучше ({F(cl['full']['b']['m17'])} против {F(cl['full']['a']['m17'])}): знак разности меняется между dev и full — "
        "преимущество простой на full нельзя считать подтверждённым, это просмотр full.\n"
        "- КЛ2 выбрана по dev для точной (KAL), на простую перенесена без выбора. Другие КЛ на простой не считались.\n"
        f"- Dev-часть нового ряда full совпадает с записанным dev-рядом побитно: строк {raw['eq_simple']['n_dev']}, пропусков {raw['eq_simple']['n_missing']}, max |Δ| = {raw['eq_simple']['max_rel']:.1e}; то же у точной ({raw['eq_precise']['max_rel']:.1e}).\n"
        "- Одна пара «точная — простая» на ячейку — не статистика; цель 0,390 достигается и точной с КЛ2.",
        "## 4. Файлы и sha\n\n" + tab(["файл", "sha256"], [[str(cal_path(s).relative_to(S.ROOT)), sha(cal_path(s))] for s in S.SEEDS] +
                                    [[str(p.relative_to(S.ROOT)), sha(p)] for p in S.paths(simp.CELL.uid, simp.H)]),
    ]) + "\n"


def main() -> int:
    if sys.argv[1:] == ["--write"]:
        DOC.mkdir(parents=True, exist_ok=True)
        save_cal()
        MD.write_text(build(), encoding="utf-8")
        return 0
    if sys.argv[1:] == ["--check"]:
        ok = MD.read_text(encoding="utf-8") == build()
        print("OK" if ok else "РАСХОЖДЕНИЕ")
        return 0 if ok else 1
    raise SystemExit("--write | --check")


if __name__ == "__main__":
    raise SystemExit(main())
