"""python3 -m models_v2.gl3v.lgbm_nh22 <режим> [--data-root P] ...
--order | --fit --vids base,P,O,PO --bs 0|1,2,3,4 --worker k --workers n | --status | --status-bag | --known | --tables | --full --vid X | --t19 --vid X
`--full` и `--t19` — одноразовые (замок, строка разрешения дирижёра в docs/plany/lgbm/VOROTA.csv); на настоящих данных их запускает дирижёр. Неизвестный режим — отказ (rc 2).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

from models_v2.gl3v.lgbm_nh22 import spec as S

MODES = ("--sha", "--order", "--fit", "--status", "--status-bag", "--known", "--tables", "--full", "--t19")


def order() -> int:
    card, gates = [(S.DOC / n).stat().st_mtime for n in ("KARTOCHKA.md", "GATES.md")]
    files = [p.stat().st_mtime for p in S.RAW.glob("*.json")] if S.RAW.exists() else []
    ok = not files or max(card, gates) < min(files)
    print("order: OK" if ok else "order: НАРУШЕН — ряд старше карточки")
    return 0 if ok else 1


def status(root, bs) -> int:
    from models_v2.gl3v.lgbm_nh22 import store
    st = store.status(root, S.VIDS, bs)
    for v, (a, n) in st.items():
        print(f"{v}: {a} из {n}")
    return 0 if all(a == n for a, n in st.values()) else 3


def known(root) -> int:
    from models_v2.gl3v.lgbm_h22n import panel
    from models_v2.gl3v.lgbm_nh22 import world
    pr = panel.build_matrix(root)[0]
    res = world.known_answer(world.Ctx(root, pr))
    for k, (d, bit) in res.items():
        print(f"known: {k}: max |Δ ln F| = {d}, побитно: {bit}")
    worst = max(d for d, _ in res.values())
    print(f"known: худший {worst}; допуск {S.TOL_KNOWN}")
    print("known: DONE" if worst <= S.TOL_KNOWN else "known: НЕ СОШЛОСЬ — стоп")
    return 0 if worst <= S.TOL_KNOWN else 1


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    modes = [x for x in argv if x in MODES]
    if len(modes) != 1:
        print("отказ: нужен ровно один режим из", MODES)
        return 2
    argv.remove(modes[0])
    ap = argparse.ArgumentParser(prog="lgbm_nh22")
    ap.add_argument("--data-root", default=str(S.EXT))
    ap.add_argument("--vids", default="base")
    ap.add_argument("--bs", default="0")
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--vid", default=None)
    a = ap.parse_args(argv)
    a.mode = modes[0]
    root = Path(a.data_root)
    bs = tuple(int(x) for x in a.bs.split(","))
    if a.mode == "--order":
        return order()
    if a.mode == "--sha":
        from models_v2.gl3v.lgbm_nh22 import vorota
        print(vorota.closure_sha())
        return 0
    if a.mode == "--fit":
        from models_v2.gl3v.lgbm_nh22 import store
        vids = tuple(a.vids.split(","))
        if not set(vids) <= {S.BASE, *S.VIDS} or not 0 <= a.worker < a.workers <= 3:
            print("отказ: вид или номер процесса (не больше 3 процессов)")
            return 2
        done, total = store.run(root, vids, bs, a.worker, a.workers)
        print(f"fit: готово {done} из {total} своих заданий")
        return 0
    if a.mode in ("--status", "--status-bag"):
        return status(root, bs if a.mode == "--status" else S.B_BAG)
    if a.mode == "--known":
        return known(root)
    if a.mode == "--tables":
        from models_v2.gl3v.lgbm_nh22 import tables
        return tables.main(root)
    from models_v2.gl3v.lgbm_nh22 import vorota
    return vorota.main(a.mode, a.vid, root)


if __name__ == "__main__":
    sys.exit(main())
