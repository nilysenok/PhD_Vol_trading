"""CLI листа В23-LOSS. Из корня копии:

python3 -W ignore -m models_v2.gl3v.lgbm_h22l --data-root R (--base | --known | --fit [--worker k --workers n] [--budget МИН] | --status | --table | --check | --dump-check)
python3 -W ignore -m models_v2.gl3v.lgbm_h22l --check-cards

--base — известные ответы (ENS.K 0,434424; H22-60.BAG 0,459742; BAG8 0,459145; таблица H22-63); --known — путь обучения без изменений = действующий член побитно; --fit — обучения процесса k из n
в пределах бюджета (по умолчанию 9 минут; код 3 — не всё готово, повторить), 540 основных; --status — состояние рядов; --table — запись таблиц (по готовым ступеням); --check — сверка записанного,
ничего не пишет; --dump-check — параметры в каждой готовой модели (мета). Неизвестный аргумент, --full, --gate и несколько режимов — отказ (rc 2) без записи.
"""
from __future__ import annotations

import sys

MODES = ("--base", "--known", "--fit", "--status", "--table", "--check", "--dump-check", "--check-cards")
USAGE = "использование: --data-root R (--base | --known | --fit [--worker k --workers n] [--budget МИН] | --status | --table | --check | --dump-check); --check-cards"


def parse(a: list) -> tuple:
    """(режим, data-root, worker, workers, бюджет секунд) или (None, сообщение, 0, 1, 0)."""
    if "--full" in a or "--gate" in a:
        return None, "отказ: режимы --full и --gate в этом листе не запускаются (только dev)", 0, 1, 0.0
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
                return None, f"отказ: {a[i]} {v!r}", 0, 1, 0.0
            i += 1
        else:
            return None, f"отказ: неизвестный аргумент {a[i]!r}", 0, 1, 0.0
        i += 1
    if len(mode) != 1 or (root is None and mode[0] != "--check-cards") or not (0 <= w < n):
        return None, USAGE, 0, 1, 0.0
    return mode[0], root, w, n, budget


def main(a: list) -> int:
    mode, root, w, n, budget = parse(a)
    if mode is None:
        print(root)
        return 2
    from models_v2.gl3v.lgbm_h22l import known
    if mode == "--check-cards":
        bad = known.cards_bad()
        print("cards: OK" if not bad else f"cards: РАСХОЖДЕНИЕ {bad}")
        return 1 if bad else 0
    if mode in ("--base", "--known"):
        return {"--base": known.base, "--known": known.run}[mode](root)
    from models_v2.gl3v.lgbm_h22l import store
    if mode == "--fit":
        done, total, sec = store.run(root, w, n, budget)
        print(f"процесс {w}/{n}: готово {done}/{total}, {sec:.0f} с" + ("" if done == total else "; повторить команду"))
        return 0 if done == total else 3
    if mode == "--status":
        for r in store.status(root):
            print(r)
        return 0
    from models_v2.gl3v.lgbm_h22l import outputs
    return outputs.main(mode, root)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
