"""CLI листа В15-H22H. Из корня копии:

python3 -W ignore -m models_v2.gl3v.lgbm_h22h --data-root R (--base | --pary | --known | --fit РЯД | --status | --nest | --table | --check) [--budget МИН]
python3 -W ignore -m models_v2.gl3v.lgbm_h22h --check-cards

--base — первая строка счёта: ENS.K 0,434424; --pary — список задетых пар IRAO против правила из панели; --known — известный ответ обучения (F3 и MON без исключения и опоры, шаги 2017 и 2021,
зерно 42, побитно); --fit — обучение недостающих шагов ряда в пределах бюджета (по умолчанию 8 минут; код 3 — не всё готово, повторить); --status — состояние рядов; --nest — вложение;
--table — запись таблиц; --check — сверка с записанным, ничего не пишет. Неизвестный аргумент, --full, --gate и несколько режимов — отказ (rc 2) без записи.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22a import load
from models_v2.gl3v.lgbm_h22h import har, members as M, outputs, score, store
from models_v2.gl3v.lgbm_h22n import panel

MODES = ("--base", "--pary", "--known", "--status", "--nest", "--table", "--check", "--check-cards")
KNOWN = (("F3k0", "T3c3.NOES.h22.s42.parquet", 2017), ("F3k0", "T3c3.NOES.h22.s42.parquet", 2021), ("MONk0", "T3c11.M22.h22.s42.parquet", 2017), ("MONk0", "T3c11.M22.h22.s42.parquet", 2021))
USAGE = "использование: --data-root R (--base | --pary | --known | --fit РЯД | --status | --nest | --table | --check) [--budget МИН]; --check-cards"


def parse(a: list) -> tuple:
    """(режим, аргумент режима, data-root, бюджет секунд) или (None, сообщение, None, None)."""
    if "--full" in a or "--gate" in a:
        return None, "отказ: режимы --full и --gate в этом листе не запускаются (только dev)", None, None
    mode, arg, root, budget, i = [], None, None, 8 * 60.0, 0
    while i < len(a):
        if a[i] in MODES:
            mode.append(a[i])
        elif a[i] == "--fit" and i + 1 < len(a) and a[i + 1] in M.SERIES:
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


def cmd_known(root) -> int:
    """Известный ответ: сохранённый ряд на строках года Y равен ряду этого кода побитно."""
    pr, X, y, cols = panel.build_matrix(root)
    excl = har.excluded(pr, har.read_pary())
    ok = True
    for name, rel, Y in KNOWN:
        mine = M.fit_step(name, pr, X, y, cols, Y, 42, excl)["test"].set_index(["date", "ticker"])["f"]
        saved = load.read_series(root, load.T3 + rel).set_index(["date", "ticker"])["f"].reindex(mine.index)
        d = float(np.abs(np.log(mine.to_numpy()) - np.log(saved.to_numpy())).max()) if not saved.isna().any() else float("inf")
        bit = bool(np.array_equal(mine.to_numpy(), saved.to_numpy()))
        print(f"known: {name} год {Y} seed 42 против {rel}: строк {len(mine)}, max |Δ ln F| = {d}, побитно: {bit}")
        ok = ok and d == 0.0 and bit
    print("known: DONE" if ok else "known: НЕ СОШЛОСЬ — стоп")
    return 0 if ok else 1


def cmd_pary(root) -> int:
    """Список PARY.csv (h22) против независимого пересчёта по правилу PRAVILO.md из панели."""
    mine, listed = har.rule_pairs(panel.build_panel(root)), har.read_pary()
    pr = panel.build_matrix(root)[0]
    inpr = int(har.excluded(pr, listed).sum())
    ok = mine == listed and inpr == len(listed)
    print(f"pary: правило {len(mine)}, список {len(listed)}, в панели пар h22 {inpr}; {'совпали' if ok else 'РАСХОДЯТСЯ'}; sha PARY.csv {har.PARY_SHA[:16]}")
    return 0 if ok else 1


def cmd_base(root) -> int:
    e, S, _ = score.world(root, [])
    b = score.base_check(e, S)
    ok = abs(b["m17"] - score.M17_BASE) <= score.TOL and b["dlnf"] <= 1e-12
    print(f"base: М17 dev ENS.K {b['m17']:.6f} (сохранённый ряд {b['m17_file']:.6f}; в задании {score.M17_BASE:.6f}, допуск {score.TOL:g}); max |Δ ln F| {b['dlnf']:.1e}; строк {b['rows']}; max t⁺ {b['max_tp']}")
    print("base: DONE" if ok else "base: НЕ СОШЛОСЬ — стоп")
    return 0 if ok else 1


def main(a: list) -> int:
    mode, arg, root, budget = parse(a)
    if mode is None:
        print(arg)
        return 2
    if mode == "--check-cards":
        bad = outputs.cards_ok()
        print("cards: OK" if not bad else f"cards: РАСХОЖДЕНИЕ {bad}")
        return 1 if bad else 0
    if mode == "--base":
        return cmd_base(root)
    if mode == "--pary":
        return cmd_pary(root)
    if mode == "--known":
        return cmd_known(root)
    if mode == "--fit":
        if outputs.cards_ok():
            print("отказ: карточки не зарегистрированы или изменены (--check-cards)")
            return 2
        done, total, sec = store.run_member(arg, root, budget)
        print(f"{arg}: шагов {done}/{total}, {sec:.0f} с" + ("" if done == total else "; повторить команду"))
        return 0 if done == total else 3
    if mode == "--status":
        for r in store.status(root):
            print(r)
        return 0
    if mode == "--nest":
        e, S, _ = score.world(root, [])
        n = score.nest(e, S)
        print(f"nest: max |Δ| вес 0 → ENS.K = {n['w0_vs_ensK_max_abs']}, M17 {n['m17']:.6f}")
        return 0 if n["w0_vs_ensK_max_abs"] == 0.0 and abs(n["m17"] - score.M17_BASE) <= score.TOL else 1
    R = score.build(root)
    pd.set_option("display.width", 250)
    print(R["rows"][["id", "M17", "эффект_%", "лет_лучше", "бумаг_лучше", "p_DM", "без_2020_%", "контроли_%", "итог"]].to_string())
    print("принятые ступени:", {k: v for k, v in R["accept"].items()})
    if mode == "--table":
        print("write:", *[p.name for p in outputs.write(R)])
        return 0
    bad = outputs.check(R)
    print("check: OK" if not bad else f"check: РАСХОЖДЕНИЕ {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
