"""CLI листа В21-CLOCK. Из корня копии:

python3 -W ignore -m models_v2.gl3v.lgbm_h22k.clock --data-root R (--known | --fit [--stages fast|slow|all] [--worker k --workers n] [--budget МИН] | --status | --table | --check | --coverage)
python3 -W ignore -m models_v2.gl3v.lgbm_h22k.clock --check-cards

--known — известные ответы (BAG8 0,459145; таблица STAC по H22-63 из сохранённых рядов побитно); --fit — обучения процесса k из n в пределах бюджета (по умолчанию 9 минут; код 3 — не всё готово,
повторить); fast = H22-80, H22-81, C80, C81; slow = H22-82; --status — состояние рядов; --table — запись таблиц (ступени с готовыми 270 обучениями и контроли с готовыми 30); --check — сверка
с записанным, ничего не пишет; --coverage — покрытие блока до подстановки. Неизвестный аргумент, --full, --gate и несколько режимов — отказ (rc 2) без записи.
"""
from __future__ import annotations

import sys

MODES = ("--known", "--fit", "--status", "--table", "--check", "--check-cards", "--coverage")
USAGE = "использование: --data-root R (--known | --fit [--stages fast|slow|all] [--worker k --workers n] [--budget МИН] | --status | --table | --check | --coverage); --check-cards"


def parse(a: list) -> tuple:
    """(режим, data-root, worker, workers, бюджет секунд, stages) или (None, сообщение, …)."""
    bad = lambda msg: (None, msg, 0, 1, 0.0, "all")  # noqa: E731
    if "--full" in a or "--gate" in a:
        return bad("отказ: режимы --full и --gate в этом листе не запускаются (только dev)")
    mode, root, w, n, budget, stages, i = [], None, 0, 1, 9 * 60.0, "all", 0
    while i < len(a):
        if a[i] in MODES:
            mode.append(a[i])
        elif a[i] in ("--data-root", "--worker", "--workers", "--budget", "--stages") and i + 1 < len(a):
            v = a[i + 1]
            if a[i] == "--data-root":
                root = v
            elif a[i] == "--stages" and v in ("fast", "slow", "all"):
                stages = v
            elif a[i] != "--stages" and v.replace(".", "", 1).isdigit():
                w, n, budget = (int(v), n, budget) if a[i] == "--worker" else (w, int(v), budget) if a[i] == "--workers" else (w, n, 60.0 * float(v))
            else:
                return bad(f"отказ: {a[i]} {v!r}")
            i += 1
        else:
            return bad(f"отказ: неизвестный аргумент {a[i]!r}")
        i += 1
    if len(mode) != 1 or (root is None and mode[0] != "--check-cards") or not (0 <= w < n):
        return bad(USAGE)
    return mode[0], root, w, n, budget, stages


def main(a: list) -> int:
    mode, root, w, n, budget, stages = parse(a)
    if mode is None:
        print(root)
        return 2
    from models_v2.gl3v.lgbm_h22k.clock import known, store
    if mode == "--check-cards":
        bad = known.cards_bad()
        print("cards: OK" if not bad else f"cards: РАСХОЖДЕНИЕ {bad}")
        return 1 if bad else 0
    if mode == "--coverage":
        from models_v2.gl3v.lgbm_h22k.clock import matrix
        print(matrix.coverage(root).round(2).to_string())
        return 0
    if mode == "--known":
        return known.run(root)
    sel = {"fast": store.FAST, "slow": store.SLOW, "all": store.ORDER}[stages]
    if mode == "--fit":
        done, total, sec = store.run(root, w, n, budget, stages=sel)
        print(f"процесс {w}/{n}: готово {done}/{total}, {sec:.0f} с" + ("" if done == total else "; повторить команду"))
        return 0 if done == total else 3
    if mode == "--status":
        for r in store.status(root, stages=sel):
            print(r)
        return 0
    from models_v2.gl3v.lgbm_h22k.clock import outputs
    return outputs.main(mode, root)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
