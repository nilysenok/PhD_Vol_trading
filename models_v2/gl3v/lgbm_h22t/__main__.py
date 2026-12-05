"""CLI листа В15-H22T. Из корня копии:

python3 -W ignore -m models_v2.gl3v.lgbm_h22t --data-root R (--base | --known | --fit KIND [--seed S] [--budget МИН] | --status | --table | --check | --audit)
python3 -W ignore -m models_v2.gl3v.lgbm_h22t --check-cards

KIND: F3x | MONx | H40 | H41 | H42. --fit обучает недостающие шаги в пределах бюджета (по умолчанию 8 минут; код 3 — не всё готово, повторить). --base — строка 1 (ENS.K) и база с исключением;
--known — известный ответ общих моделей; --table — запись таблиц; --check — сверка с записанным, ничего не пишет; --audit — PIT-границы по метаданным шагов.
Неизвестный аргумент, --full, --gate и несколько режимов — отказ (rc 2) без записи.
"""
from __future__ import annotations

import sys

from models_v2.gl3v.lgbm_h22t import karty_t, mir_t, rjady
from models_v2.gl3v.lgbm_h22t import reglam as rg

MODES = ("--base", "--known", "--status", "--table", "--check", "--audit", "--check-cards")
USAGE = "использование: --data-root R (--base | --known | --fit F3x|MONx|H40|H41|H42 [--seed S] | --status | --table | --check | --audit) [--budget МИН]; --check-cards"


def parse(a: list) -> tuple:
    """(режим, аргумент режима, data-root, бюджет секунд, зёрна) или (None, сообщение, None, None, None)."""
    bad = lambda msg: (None, msg, None, None, None)  # noqa: E731
    if "--full" in a or "--gate" in a:
        return bad("отказ: режимы --full и --gate в этом листе не запускаются (только dev)")
    mode, arg, root, budget, seeds, i = [], None, None, 8 * 60.0, rg.SEEDS, 0
    while i < len(a):
        if a[i] in MODES:
            mode.append(a[i])
        elif a[i] == "--fit" and i + 1 < len(a) and a[i + 1] in rjady.KINDS:
            mode.append("--fit")
            arg, i = a[i + 1], i + 1
        elif a[i] == "--seed" and i + 1 < len(a) and a[i + 1].isdigit() and int(a[i + 1]) in rg.SEEDS:
            seeds, i = (int(a[i + 1]),), i + 1
        elif a[i] == "--data-root" and i + 1 < len(a):
            root, i = a[i + 1], i + 1
        elif a[i] == "--budget" and i + 1 < len(a) and a[i + 1].replace(".", "", 1).isdigit():
            budget, i = 60.0 * float(a[i + 1]), i + 1
        else:
            return bad(f"отказ: неизвестный аргумент {a[i]!r}")
        i += 1
    if len(mode) != 1 or (root is None and mode[0] != "--check-cards"):
        return bad(USAGE)
    return mode[0], arg, root, budget, seeds


def main(a: list) -> int:
    mode, arg, root, budget, seeds = parse(a)
    if mode is None:
        print(arg)
        return 2
    if mode == "--check-cards":
        bad = karty_t.cards_ok()
        print("cards: OK" if not bad else f"cards: РАСХОЖДЕНИЕ {bad}")
        return 1 if bad else 0
    if mode == "--fit":
        bad = karty_t.cards_ok()
        if bad:
            print(f"отказ: карточки не сверены с регистрацией: {bad}")
            return 1
        done, total, sec = rjady.run_kind(arg, root, budget, seeds)
        print(f"{arg}: шагов {done}/{total}, {sec:.0f} с" + ("" if done == total else "; повторить команду"))
        return 0 if done == total else 3
    if mode == "--status":
        for r in rjady.status(root):
            print(r)
        return 0
    if mode == "--known":
        ok, lines = mir_t.known_answer(root)
        print(*lines, sep="\n")
        print("known: DONE" if ok else "known: НЕ СОШЛОСЬ — стоп")
        return 0 if ok else 1
    if mode == "--base":
        b = mir_t.base_line(root)
        ok = abs(b["m17"] - mir_t.M17_BASE) <= mir_t.M17_TOL and b["dlnf_saved"] == 0.0 and b["bit_saved"] and b["dlnf_layers"] == 0.0
        print(f"base: ENS.K М17 dev {b['m17']:.6f} (известный {mir_t.M17_BASE}), max |Δ ln F| к сохранённому dev-ряду {b['dlnf_saved']}, побитно {b['bit_saved']}, к слоям листа {b['dlnf_layers']}, строк {b['rows']}")
        print("base: DONE" if ok else "base: НЕ СОШЛОСЬ — стоп")
        return 0 if ok else 1
    from models_v2.gl3v.lgbm_h22t import tablicy_t
    return tablicy_t.main(mode, root)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
