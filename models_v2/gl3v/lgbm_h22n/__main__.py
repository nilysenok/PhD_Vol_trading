"""CLI листа В10-H22M5. Из корня копии:

python3 -W ignore -m models_v2.gl3v.lgbm_h22n --data-root R (--known | --fit MEMBER | --status | --nest | --table | --check) [--budget МИН]
python3 -W ignore -m models_v2.gl3v.lgbm_h22n --check-cards

--known — проход схемы F3 (15 обучений, возобновляемо) и сверка с сохранёнными рядами; --fit H29|H30|H31 — обучение недостающих шагов в пределах бюджета (по умолчанию 8 минут; код 3 —
не всё готово, повторить); --status — состояние рядов; --nest — вложение (вес 0 → ENS побитно); --table — запись таблиц; --check — сверка с записанным, ничего не пишет.
Неизвестный аргумент, --full и несколько режимов — отказ (rc 2) без записи.
"""
from __future__ import annotations

import sys

from models_v2.gl3v.lgbm_h22n import known, members as M, outputs, run, store

MODES = ("--known", "--status", "--nest", "--table", "--check", "--check-cards")
USAGE = "использование: --data-root R (--known | --fit H29|H30|H31 | --status | --nest | --table | --check) [--budget МИН]; --check-cards"


def parse(a: list) -> tuple:
    """(режим, аргумент режима, data-root, бюджет секунд) или (None, сообщение, None, None)."""
    if "--full" in a:
        return None, "отказ: режим --full в этом листе не запускается (только dev)", None, None
    mode, arg, root, budget, i = [], None, None, 8 * 60.0, 0
    while i < len(a):
        if a[i] in MODES:
            mode.append(a[i])
        elif a[i] == "--fit" and i + 1 < len(a) and a[i + 1] in ("H29", "H30", "H31"):
            mode.append("--fit")
            arg, i = a[i + 1], i + 1
        elif a[i] == "--data-root" and i + 1 < len(a):
            root, i = a[i + 1], i + 1
        elif a[i] == "--budget" and i + 1 < len(a) and a[i + 1].replace(".", "", 1).isdigit():
            budget, i = 60.0 * float(a[i + 1]), i + 1
        else:
            return None, f"отказ: неизвестный аргумент {a[i]!r}", None, None
        i += 1
    if len(mode) != 1 or (root is None and mode[0] != "--check-cards"):
        return None, USAGE, None, None
    return mode[0], arg, root, budget


def main(a: list) -> int:
    mode, arg, root, budget = parse(a)
    if mode is None:
        print(arg)
        return 2
    if mode == "--check-cards":
        bad = outputs.cards_ok()
        print("cards: OK" if not bad else f"cards: РАСХОЖДЕНИЕ {bad}")
        return 1 if bad else 0
    if mode == "--known":
        return known.run(root, budget)
    if mode == "--fit":
        done, total, sec = store.run_member(arg, root, budget)
        print(f"{arg}: шагов {done}/{total} (моделей в шаге: {5 if arg == 'H31' else 1}), {sec:.0f} с" + ("" if done == total else "; повторить команду"))
        return 0 if done == total else 3
    if mode == "--status":
        for r in store.status(root):
            print(r)
        return 0
    if mode == "--nest":
        e, S = run.base_world(root, [])
        n = run.nest(e, S)
        print(f"nest: max |Δ| w0→ENS = {n['w0_pre_max_abs']}, ENS против сохранённого = {n['ens_vs_saved_max_abs']}, M17 ENS {n['m17_ens']:.6f}")
        return 0 if n["w0_pre_max_abs"] == 0.0 and n["ens_vs_saved_max_abs"] == 0.0 and abs(n["m17_ens"] - run.M17_ENS) < 5e-7 else 1
    R = run.build(root)
    print(R["rows"][["id", "M17_ряд_члена", "M17_ансамбль", "эффект_%", "итог"]].to_string() if "M17_ряд_члена" in R["rows"] else R["rows"].to_string())
    if mode == "--table":
        print("write:", *[p.name for p in outputs.write(R)])
        return 0
    bad = outputs.check(R)
    print("check: OK" if not bad else f"check: РАСХОЖДЕНИЕ {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
