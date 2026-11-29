"""id единиц T2019 при смене ролей FIX — толкование (105) (`FIX/RED_5h_RAZBOR.md`, «Решение по id T2019»).

Реестр хранит пары (id, h), а не ряды. Журнал привязок `TAB/T2019/T2019_IDS.csv` (только дополняется) говорит, какой ряд (id ряда + КЛ) стоит под парой.
Если роль текущего манифеста указывает на другой ряд, единица получает id с суффиксом выпуска FIX: `T2019.<модель>.<тег>.F<номер>`; прежняя пара остаётся историей.
Нет журнала — привязки берутся из архива `arhiv/*_c16f76d8.json` и снимка последнего `--write` (`T2019_FIX_SNAP.json`).
`python3 -m models_v2.gl3v.t2019.ids --write` дописывает в журнал привязки текущих единиц (до `--register`); `--show` печатает журнал.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DOC = ROOT / "docs/otchety/gl3v/TAB/T2019"
LEDGER = DOC / "T2019_IDS.csv"
COLS = ["id", "h", "series_id", "kl", "release", "source"]


def read(path: Path = LEDGER) -> dict | None:
    """{(id, h): (id ряда, КЛ)}; нет журнала — None."""
    if not Path(path).exists():
        return None
    with open(path, encoding="utf-8", newline="") as f:
        return {(r["id"], int(r["h"])): (r["series_id"], r["kl"]) for r in csv.DictReader(f)}


def seed(fix_dir: Path, snap: Path | None = None) -> list:
    """Исходные привязки: единицы архива `_c16f76d8` (первая регистрация), поверх них единицы снимка последнего `--write` (R4B); строки `(id, h, ряд, КЛ, выпуск, источник)`."""
    from . import spec  # noqa: PLC0415

    out = {}
    arh = Path(fix_dir) / spec.REF_DIR
    for h in spec.HS:
        for v in spec.fix_versions(h, arh, spec.REF_SUFFIX):
            out[(v["id"], h)] = (v["series_id"], v["kl"], "4", "архив c16f76d8")
    sp = Path(snap) if snap else DOC / spec.SNAP_NAME
    if sp.exists():
        for u in json.loads(sp.read_text(encoding="utf-8"))["units"]:
            if u.get("src") == "fix":
                out[(u["id"], u["h"])] = (u["series_id"], u["kl"], "4B", "снимок --write (R4B)")
    return [(i, h, *rest) for (i, h), rest in sorted(out.items())]


def history(fix_dir: Path) -> dict:
    """Привязки (id, h) → (ряд, КЛ): журнал, а без него — исходные привязки."""
    return read() or {(i, h): (s, k) for i, h, s, k, *_ in seed(fix_dir)}


def rename(units: list, hist: dict, release: int) -> list:
    """Единицы со своим id, если под этим id в реестре другой ряд (105): суффикс `.F<release>`; под суффиксным id другой ряд — ошибка."""
    out = []
    for u in units:
        mine = (u["series_id"], u["kl"])
        bound = hist.get((u["id"], u["h"]))
        if bound is not None and bound != mine:
            prior = sorted(i for (i, h), b in hist.items() if h == u["h"] and b == mine and i.startswith(u["id"] + ".F"))
            new = prior[-1] if prior else f"{u['id']}.F{release}"  # ряд уже стоит под суффиксным id прежнего выпуска (R6…) — id не меняется (105)
            other = hist.get((new, u["h"]))
            if other is not None and other != mine:
                raise ValueError(f"{new} h={u['h']}: под id уже стоит ряд {other}, а роль указывает на {mine}")
            u = {**u, "id": new}
        out.append(u)
    return out


def write(fix_dir: Path, path: Path = LEDGER) -> int:
    """Дописать привязки текущих единиц (после `rename`); существующие строки не меняются. Возвращает число добавленных."""
    from . import spec  # noqa: PLC0415

    have = read(path)
    rows = [] if have is not None else [dict(zip(COLS, r)) for r in seed(fix_dir)]
    known = dict(have or {}) | {(r["id"], int(r["h"])): (r["series_id"], r["kl"]) for r in rows}
    rel = spec.fix_manifest(1, fix_dir)["release"]
    new = [{"id": u["id"], "h": u["h"], "series_id": u["series_id"], "kl": u["kl"], "release": str(rel), "source": f"FIX R{rel}"}
           for h in spec.HS for u in spec.fix_versions(h, fix_dir) if (u["id"], u["h"]) not in known]
    allrows = rows + new
    if have is None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, COLS, lineterminator="\n")
            w.writeheader()
            w.writerows(allrows)
    elif new:
        with open(path, "a", encoding="utf-8", newline="") as f:
            csv.DictWriter(f, COLS, lineterminator="\n").writerows(new)
    return len(allrows)


def main(argv: list) -> int:
    from . import spec  # noqa: PLC0415

    if argv == ["--write"]:
        print(f"добавлено привязок: {write(spec.FIX_DIR)}")
        return 0
    if argv == ["--show"]:
        print(LEDGER.read_text(encoding="utf-8") if LEDGER.exists() else "журнала нет")
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
