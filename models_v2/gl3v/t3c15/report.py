"""T3C15: отчёты C15_DEV.md и C15_FULL.md (генератор; числа — из рядов dev (`razbor.ceilings`), таблицы мощности и реестра, ожидания — из `CANDIDATES.json`).

python3 -W ignore -m models_v2.gl3v.t3c15.report --write|--check dev|full    (--check ничего не пишет; неизвестный флаг — rc 2 без записи)
Решение листа — «направление исчерпано», если ни один кандидат не проходит правило карточки (разд. 3). Число регистраций `T3c15.*` — из реестра; если они есть, отчёт «ступеней нет» неверен — отказ.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

from models_v2.gl3v.common import reestr
from models_v2.gl3v.common.data import ROOT
from models_v2.gl3v.t3c15 import razbor

DOC = ROOT / "docs/otchety/gl3v/T3/C15"
CARD, CAND = DOC / "CARD.md", DOC / "CANDIDATES.json"
POW = ROOT / "docs/otchety/gl3v/T4/MOSHCHNOST.csv"
PATH = {"dev": DOC / "C15_DEV.md", "full": DOC / "C15_FULL.md"}
PREFIX = "T3c15"


def mde_min(h: int, path: Path = POW) -> tuple:
    """(наименьший, типичный) MDE(0,5), % — по цепочке ступеней LightGBM горизонта h из таблицы мощности (section = chain, family = lgb). «Типичный» — медиана по цепочке."""
    with open(path, encoding="utf-8") as f:
        v = sorted(float(r["mde50_pct"]) for r in csv.DictReader(f) if r["section"] == "chain" and r["family"] == "lgb" and int(r["h"]) == h)
    assert v, f"в таблице мощности нет цепочки LightGBM h{h}"
    return v[0], v[len(v) // 2]


def verdict(c: dict, mde: float) -> str:
    """Решение по кандидату: повтор — не рассматривается; середина ожидания строго выше MDE — к регистрации; иначе — ниже MDE, не регистрируется."""
    if c["repeat"]:
        return "повтор (131) — не рассматривается"
    return "к регистрации" if (c["exp_lo"] + c["exp_hi"]) / 2.0 > mde else "ниже MDE — не регистрируется"


def own_rows() -> list:
    return [r for r in reestr.read() if str(r["id"]).startswith(PREFIX + ".")]


def sha(*paths) -> str:
    return hashlib.sha256(b"".join(Path(p).read_bytes() for p in paths)).hexdigest()[:16]


def table(cands: list, num: dict) -> str:
    mde = {h: mde_min(h) for h in (1, 22)}
    head = ["id", "h", "механизм", "почему не повтор", "потолок из разбора dev (оракул)", "ожидание, % М17 (оценка)", "MDE(0,5): наименьший / типичный, %", "решение"]
    rows = [[c["id"], c["h"], c["name"], c["novel"], c["ceiling"].format(**num), f"{c['exp_lo']:+.1f} … {c['exp_hi']:+.1f}", f"{mde[c['h']][0]:.2f} / {mde[c['h']][1]:.2f}", verdict(c, mde[c["h"]][0])] for c in cands]
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def build(scope: str) -> str:
    n_reg = len(own_rows())
    if n_reg:
        raise SystemExit(f"в реестре есть строки {PREFIX}.* ({n_reg}): отчёт «ступеней не регистрировалось» неверен — ничего не записано")
    spec = json.loads(CAND.read_text(encoding="utf-8"))
    cands = spec["candidates"]
    left = [c["id"] for c in cands if verdict(c, mde_min(c["h"])[0]) == "к регистрации"]
    code = sha(Path(razbor.__file__), Path(__file__))
    ins = sha(CARD, CAND, POW, DOC / "RAZBOR.md")
    if scope == "full":
        return (f"# C15_FULL — LightGBM h1 и h22, цикл C15: full 2017–2025\n\nСтатус: оценка принятых ступеней; принятых нет — ступени C15 не регистрировались и не считались, full не читался. "
                f"Строк реестра `{PREFIX}.*`: {n_reg}. Карточка `CARD.md`; sha кода {code}, sha входов {ins}.\n")
    verdict_line = ("**Направление исчерпано на текущих данных:** ни один кандидат не проходит правило карточки (середина ожидания выше наименьшего MDE(0,5) цепочки LightGBM своего горизонта); ступени не регистрировались, обучение не запускалось."
                    if not left else f"**К регистрации по правилу карточки: {', '.join(left)}** — отчёт «направление исчерпано» неверен; регистрация и счёт не выполнялись (отдельный шаг).")
    num = razbor.ceilings()
    return (f"# C15_DEV — LightGBM h1 и h22, цикл C15: точность; кандидаты против MDE, dev 2017–2021\n\n"
            f"Статус: разработка 2017–2021 (строгое окно t⁺ ≤ 31.12.2021), исследовательский результат (потолок); full не читался. Карточка `CARD.md` (правило — разд. 3), разбор `RAZBOR.md`. "
            f"Строк реестра `{PREFIX}.*`: {n_reg} (ступени не регистрировались). sha кода {code}; sha входов (карточка, кандидаты, таблица мощности, разбор) {ins}.\n\n"
            f"{verdict_line}\n\nПравило: {spec['rule']}\n\n{table(cands, num)}\n\n"
            f"Значимость на 2022–2025: не оценивалась — ступеней нет, окно 2022–2025 не читалось; MDE на 2022–2025 считает лист Р8-STAT (`stat/*`).\n"
            f"Оракулы — потолок, подобран по самому окну; ожидания — оценки автора до счёта, не измерения; «потолок» не переносится в диссертацию.\n")


def main(argv: list) -> int:
    if len(argv) != 2 or argv[0] not in ("--write", "--check") or argv[1] not in PATH:
        print("usage: report --write|--check dev|full", file=sys.stderr)
        return 2
    txt = build(argv[1])
    p = PATH[argv[1]]
    if argv[0] == "--check":
        ok = p.exists() and p.read_text(encoding="utf-8") == txt
        print("ОК: отчёт совпал с пересборкой" if ok else "РАСХОЖДЕНИЕ: отчёт ≠ пересборке")
        return 0 if ok else 1
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(txt, encoding="utf-8")
    print(f"записано {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
