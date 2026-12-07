"""python3 -m models_v2.gl3v.lgbm_nht6 --sha | --t19 --dry [--data-root P] | --t19 [--data-root P].

`--t19 --dry` — всё до границы оценки 2019 года на настоящих данных (цели 2019 года из памяти убраны, потерь нет, замка нет); пишет `DRY_P.json` в `data/regen/gl3v_lgbm/nh/t19r`.
`--t19` — одноразовая команда ворот `H5-T3.P.A.t19` (замок, строка «разрешено» в VOROTA.csv, sha); запускает только дирижёр после независимой проверки.
"""
from __future__ import annotations

import sys
from pathlib import Path

from models_v2.gl3v.lgbm_nht6 import data, frozen, gate, known, pipeline, spec

USAGE = "использование: --sha | --t19 --dry [--data-root P] | --t19 [--data-root P]"


def parse(a: list) -> tuple:
    flags, root, i = set(), spec.EXT, 0
    while i < len(a):
        if a[i] in ("--sha", "--t19", "--dry"):
            flags.add(a[i])
        elif a[i] == "--data-root" and i + 1 < len(a):
            root, i = Path(a[i + 1]), i + 1
        else:
            return None, None
        i += 1
    ok = flags in ({"--sha"}, {"--t19"}, {"--t19", "--dry"})
    return (flags, root) if ok else (None, None)


def _frozen(refs: dict | None) -> dict:
    return frozen.read_frozen((refs or {}).get("frozen_json"), (refs or {}).get("frozen_pq"))


def cmd_dry(root: Path, P: gate.Paths, loader, refs: dict | None = None) -> int:
    log: list = []
    res = pipeline.dry(loader(root, log), _frozen(refs), log, refs)
    P.out.mkdir(parents=True, exist_ok=True)
    gate.write_json(P.out / "DRY_P.json", {**res, "reads": log})
    k = res["known"]
    print(f"dry: строк 2019 года {res['rows_2019']}; обучающих строк по 2017: {k['n_train_by_2017']}, по 2018: {res['n_train_by_2018']}; цели 2019 в памяти: нет, потерь нет, замка нет")
    print(f"known_val18: ok={known.ok(k['val18'])} max={max(v['max'] for v in k['val18'].values()):.3e}; known_t19: ok={known.ok(k['t19_rows'])} max={max(v['max'] for v in k['t19_rows'].values()):.3e}")
    return 0 if k["ok"] else 1


def cmd_t19(root: Path, P: gate.Paths, loader, refs: dict | None = None) -> int:
    sha = gate.code_sha()
    if (bad := gate.preconditions(P, sha)):
        print("отказ --t19 (данные не читались, ничего не записано):", *bad, sep="\n  - ")
        return 3
    gate.start_lock(P, sha)
    log: list = []
    res = pipeline.opening(loader(root, log), _frozen(refs), log, P, sha, refs)
    print(f"{res['candidate']}: М17 теста 2019 {res['m17_t19_G']:.6f} (КЛ1 {res['m17_t19_F_kl1']:.6f}, сырой {res['m17_t19_raw']:.6f})")
    return 0


def main(a: list, P: gate.Paths | None = None, loader=None, refs: dict | None = None) -> int:
    """`refs` — подмена файлов опоры, эталонов и замороженных слоёв (только тесты)."""
    flags, root = parse(a)
    if flags is None:
        print(USAGE)
        return 2
    if flags == {"--sha"}:
        print(gate.code_sha())
        return 0
    P, loader = P or gate.Paths(), loader or data.load_prep
    return cmd_dry(root, P, loader, refs) if "--dry" in flags else cmd_t19(root, P, loader, refs)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
