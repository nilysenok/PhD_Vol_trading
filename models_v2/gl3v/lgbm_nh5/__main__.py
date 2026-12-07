"""python3 -m models_v2.gl3v.lgbm_nh5 order | equal | dev | --full --vid X --data-root P | --t19 --vid X --data-root P.

`order` — карточка раньше первого файла счёта; `equal` — известный ответ (вид N = сохранённый dev-ряд); `dev` — три вида на dev и таблица VIDY.
`--full` и `--t19` — одноразовые команды ворот (замок, отказ без строки «разрешено» в VOROTA.csv); их запускает только дирижёр; в этом листе на настоящих данных не запускались.
"""
from __future__ import annotations

import json
import sys

from models_v2.gl3v.lgbm_nh5 import spec


def cmd_order() -> int:
    files = list(spec.OUT.glob("*.parquet")) + list(spec.OUT.glob("*.csv"))
    first = min((p.stat().st_mtime for p in files), default=None)
    ok = spec.card_path().exists() and (first is None or spec.card_path().stat().st_mtime < first)
    print(f"карточка раньше первого файла счёта: {ok}")
    return 0 if ok else 1


def cmd_equal() -> int:
    from models_v2.gl3v.lgbm_nh5 import run
    W = run.load()
    S, c, meta, sec = run.known_answer(W)
    from models_v2.gl3v.lgbm_h5a import dev as h5dev
    m17 = h5dev.m17_of_series(S)
    print(json.dumps({k: v for k, v in c.items()}, ensure_ascii=False), f"М17 dev {m17:.6f} (ожидается {spec.REF_DEV}), строк {len(S)}, {sec} с")
    ok = c["keys_equal"] and c["max"] <= spec.DEV_TOL and abs(m17 - spec.REF_DEV) <= spec.M17_TOL
    print("equal:", "OK" if ok else "РАСХОЖДЕНИЕ")
    return 0 if ok else 1


def cmd_dev() -> int:
    from models_v2.gl3v.lgbm_nh5 import table
    return table.main()


def main(a: list) -> int:
    if a and a[0] in ("--full", "--t19"):
        from models_v2.gl3v.lgbm_nh5 import vorota
        return vorota.cli(a)
    cmds = {"order": cmd_order, "equal": cmd_equal, "dev": cmd_dev}
    if len(a) != 1 or a[0] not in cmds:
        print("использование: order | equal | dev | --full --vid X --data-root P | --t19 --vid X --data-root P")
        return 2
    return cmds[a[0]]()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
