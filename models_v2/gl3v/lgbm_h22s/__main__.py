"""CLI листа В18-STAC. Из корня копии:

python3 -W ignore -m models_v2.gl3v.lgbm_h22s --data-root R (--base | --known | --fit [--worker k --workers n] [--budget МИН] | --status | --table | --check)
python3 -W ignore -m models_v2.gl3v.lgbm_h22s (--check-cards | --classify [--check])

--base — известные ответы ENS.K 0,434424 и H22-60.BAG 0,459742; --known — тождественная матрица и обучение шага 2017 побитно; --fit — обучения процесса k из n в пределах бюджета (по умолчанию
9 минут; код 3 — не всё готово, повторить); --status — состояние рядов; --table — запись таблиц (только при готовых 810); --check — сверка с записанным, ничего не пишет;
--classify — запись KLASSIFIKACIYA.csv (до регистрации) / --classify --check — сверка. Неизвестный аргумент, --full, --gate и несколько режимов — отказ (rc 2) без записи.
"""
from __future__ import annotations

import sys

MODES = ("--base", "--known", "--fit", "--status", "--table", "--check", "--check-cards", "--classify")
USAGE = "использование: --data-root R (--base | --known | --fit [--worker k --workers n] [--budget МИН] | --status | --table | --check); --check-cards; --classify [--check]"
NO_ROOT = ("--check-cards", "--classify")


def parse(a: list) -> tuple:
    """(режим, data-root, worker, workers, бюджет секунд, check) или (None, сообщение, …)."""
    if "--full" in a or "--gate" in a:
        return None, "отказ: режимы --full и --gate в этом листе не запускаются (только dev)", 0, 1, 0.0, False
    mode, root, w, n, budget, i = [], None, 0, 1, 9 * 60.0, 0
    while i < len(a):
        if a[i] in MODES:
            mode.append(a[i])
        elif a[i] in ("--data-root", "--worker", "--workers", "--budget") and i + 1 < len(a):
            v = a[i + 1]
            if a[i] == "--data-root":
                root = v
            elif v.replace(".", "", 1).isdigit():
                w, n, budget = (int(v), n, budget) if a[i] == "--worker" else (w, int(v), budget) if a[i] == "--workers" else (w, n, 60.0 * float(v))
            else:
                return None, f"отказ: {a[i]} {v!r}", 0, 1, 0.0, False
            i += 1
        else:
            return None, f"отказ: неизвестный аргумент {a[i]!r}", 0, 1, 0.0, False
        i += 1
    check = mode.count("--check") == 1 and "--classify" in mode
    if check:
        mode.remove("--check")
    if len(mode) != 1 or (root is None and mode[0] not in NO_ROOT) or not (0 <= w < n):
        return None, USAGE, 0, 1, 0.0, False
    return mode[0], root, w, n, budget, check


def main(a: list) -> int:
    mode, root, w, n, budget, check = parse(a)
    if mode is None:
        print(root)
        return 2
    from models_v2.gl3v.lgbm_h22s import known
    if mode == "--classify":
        return known.classify(check)
    if mode == "--check-cards":
        bad = known.cards_bad()
        print("cards: OK" if not bad else f"cards: РАСХОЖДЕНИЕ {bad}")
        return 1 if bad else 0
    if mode == "--base":
        return known.base(root)
    if mode == "--known":
        return known.run(root)
    from models_v2.gl3v.lgbm_h22s import store
    if mode == "--fit":
        done, total, sec = store.run(root, w, n, budget)
        print(f"процесс {w}/{n}: готово {done}/{total}, {sec:.0f} с" + ("" if done == total else "; повторить команду"))
        return 0 if done == total else 3
    if mode == "--status":
        for r in store.status(root):
            print(r)
        return 0
    from models_v2.gl3v.lgbm_h22s import outputs
    return outputs.main(mode, root)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
