"""UPR11: командная строка. `--register CELL` (до счёта), `--dev CELL` (все ступени dev), `--choose CELL` (выбор по dev и ворота full), `--series CELL` (ряды выбранной ступени),
проверки `--card-check`, `--reg-check`, `--dec-check`, `--choice-check`, `--series-check` (только чтение). Потоки: `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2` задаёт вызывающий.
Неизвестный флаг — отказ без записи (класс № 212 в)."""
from __future__ import annotations

import json
import sys
from datetime import datetime

from models_v2.gl3v.common import reestr

from . import gates, lad, series, spec as S


def card_check() -> list:
    if not S.CARD.exists():
        return ["нет карточки"]
    cs = S.card_sha()[:16]
    rows = [r for r in reestr.read(S.registry()) if r["kind"] == "reg" and r["id"].startswith(S.PFX + ".")]
    return ["sha карточки в регистрации не совпадает с текущей (карточка правилась после регистрации)"] if any(f"карточка {cs}" not in r["note"] for r in rows) else []


def reg_check() -> list:
    bad = [f"не зарегистрировано {S.rid(c, k)}" for c in S.CELLS for k in S.ids_of(c) if not lad.registered(c, k)]
    for c in S.CELLS:
        regs = [r["time"] for r in reestr.read(S.registry()) if r["kind"] == "reg" and r["id"].startswith(f"{S.PFX}.{c}.")]
        files = list(S.OUT.glob(f"{S.PFX}.{c}.*.parquet"))
        if regs and files and datetime.fromtimestamp(min(p.stat().st_mtime for p in files)).isoformat(timespec="seconds") < min(regs):
            bad.append(f"{c}: ряд записан раньше регистрации")
        if lad.dec_path(c).exists():
            d = json.loads(lad.dec_path(c).read_text())
            res = {r["id"] for r in reestr.read(S.registry()) if r["kind"] == "res"}
            bad += [f"{s['id']}: посчитана, а результата в реестре нет" for s in d["steps"] if s["id"] not in res]
    return bad


def dec_check() -> list:
    """Решение клетки: все ступени посчитаны и зарегистрированы, скачки в каждой, ворота пересчитываются из записанных чисел."""
    bad = []
    for c in S.CELLS:
        p = lad.dec_path(c)
        if not p.exists():
            bad.append(f"нет решения {c}")
            continue
        d = json.loads(p.read_text())
        got = {s["id"] for s in d["steps"]}
        bad += [f"{c}: не посчитана {S.rid(c, k)}" for k in S.CAND[c] if S.rid(c, k) not in got]
        for s in d["steps"]:
            if not s["cfg"]["jump"]:
                bad.append(f"{s['id']}: ступень без скачков (Ж-323)")
            v = gates.verdict_dev(s["vs_base"]["loss_pct"], gates.cuts_pct(s["cx"], d["base"]["cx"]))
            if v != s["verdict"]:
                bad.append(f"{s['id']}: решение не пересчитывается из записанных чисел")
    return bad


def choice_check() -> list:
    """Выбор: порядок по dev (ключ без full); full посчитан только у ступеней до первой принятой; принятая — с М17 full ≤ цели."""
    bad = []
    for c in S.CELLS:
        p = lad.dec_path(c)
        if not p.exists() or "choice" not in json.loads(p.read_text()):
            bad.append(f"нет выбора {c}")
            continue
        d = json.loads(p.read_text())
        order = [s["id"] for s in sorted((s for s in d["steps"] if s["verdict"]["passed"]), key=gates.rank_key)]
        tried = d["choice"]["tried"]
        if [t["id"] for t in tried] != order[:len(tried)]:
            bad.append(f"{c}: порядок проверки full не совпадает с порядком выбора по dev (выбор не по full)")
        if any(t["ok"] for t in tried[:-1]):
            bad.append(f"{c}: full посчитан после принятой ступени")
        if set(d.get("full", {})) != {t["id"] for t in tried}:
            bad.append(f"{c}: full записан не у тех ступеней, что проверялись")
        for t in tried:
            if t["ok"] != gates.full_ok(t["m17_full"], d["target"]):
                bad.append(f"{c}: {t['id']}: ворота full не пересчитываются")
        w = d["choice"]["winner"]
        if (w is None) != (not (tried and tried[-1]["ok"])):
            bad.append(f"{c}: победитель не согласован с последней проверкой")
        if not w and len(tried) != len(order):
            bad.append(f"{c}: победителя нет, но проверены не все допущенные ступени")
    return bad


CHECKS = {"--card-check": (card_check, "карточка раньше регистрации: ok"), "--reg-check": (reg_check, "зарегистрировано до счёта, результаты записаны: ok"), "--dec-check": (dec_check, "решения пересчитываются: ok"),
          "--choice-check": (choice_check, "выбор по dev, full только у проверенных: ok"), "--series-check": (series.check_all, "ряды выбранных: ok")}


def main(argv: list) -> int:
    if len(argv) == 1 and argv[0] in CHECKS:
        fn, ok = CHECKS[argv[0]]
        bad = fn()
        print("\n".join(bad) if bad else ok)
        return 1 if bad else 0
    if len(argv) == 2 and argv[0] in ("--register", "--dev", "--choose", "--series") and argv[1] in S.CELLS:
        cell = argv[1]
        if argv[0] == "--register":
            print("\n".join(lad.register_cell(cell)))
        elif argv[0] == "--dev":
            d = lad.run_cell(cell)
            print(cell, [(s["id"], round(s["vs_base"]["loss_pct"], 2), s["verdict"]["passed"]) for s in d["steps"]])
        elif argv[0] == "--choose":
            d = lad.choose_cell(cell)
            print(cell, "победитель:", d["choice"]["winner"], d["choice"]["tried"])
        else:
            print("\n".join(series.write(cell)))
        return 0
    print("использование: --register|--dev|--choose|--series CELL | --card-check | --reg-check | --dec-check | --choice-check | --series-check", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
