"""Р5-T4C6R: регистрация пар цикла 6 в реестре ДО счёта (`common/reestr.py`). Единица N — пара (id, h); перечень — `ladder`.

  python3 -W ignore -m models_v2.gl3v.t4c6.reg                  сухой прогон (печатает пары, ничего не пишет)
  python3 -W ignore -m models_v2.gl3v.t4c6.reg --write          регистрация пар dev; повтор и незаявленный id — отказ до записи
  python3 -W ignore -m models_v2.gl3v.t4c6.reg full <h> <цепочка|-> [--write]   пары full (после dev)

K1, K1p не регистрируются (вопрос 2 пакета 29.11 без ответа, (79)). Неизвестный флаг — отказ без записи.
`params_sha` = sha256(карточки C6, ряды B0 цикла 5 (единицы dev и снимки full), импульс D1 (`T4C4K.full_h1`), панель признаков, бары M10, свод Д8, календарь); FIX в хэш НЕ входит
(FIX переиздаётся параллельно: B0 — пути рядов, не FIX). `code_sha` — модули пакета (без reg, run.py, rep*), `t4c2/rule.py`, `t4/c1_m10.py` и модули цикла 5, которые импортируют ступени.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

from models_v2.gl3v.common import data, reestr
from models_v2.gl3v.t4 import c1_m10 as M
from models_v2.gl3v.t4c2 import chan as C2
from models_v2.gl3v.t4c6 import ladder as LD

PKG = Path(__file__).parent
ROOT = C2.ROOT
CARDS = ROOT / "docs/otchety/gl3v/T4/C6"
OUT = ROOT / "data/regen/gl3v/T4"
SVOD = ROOT / "docs/issledovaniya/div_sverka_svod.csv"
CAL = ROOT / "data/calendar/torgovye_dni_moex.csv"
IMP = OUT / "T4C4K.full_h1.parquet"
C5 = PKG.parent / "t4c5"
EXTRA = (PKG.parent / "t4c2" / "rule.py", PKG.parent / "t4" / "c1_m10.py", *(C5 / n for n in ("h1_core.py", "h22_core.py", "px.py", "events.py", "h1_load.py", "run_chain.py", "run_in.py")),
         PKG.parent / "t4c2" / "final.py", PKG.parent / "t4" / "c1_fit.py", PKG.parent / "t4" / "c1_stage.py", PKG.parent / "kal" / "pit.py")
NOT_CODE = ("reg.py", "run.py")


class Refusal(Exception):
    """Отказ регистрации до записи."""


def card(h: int) -> Path:
    return CARDS / f"C6_CARD_h{h}.md"


def code_files() -> list:
    return sorted(p for p in PKG.glob("*.py") if p.name not in NOT_CODE and not p.name.startswith("rep"))


def code_sha() -> str:
    h = hashlib.sha256()
    for p in [*code_files(), *EXTRA]:
        h.update(f"{p.name}:{p.read_bytes().hex()}".encode())
    return h.hexdigest()


def inputs_of(hs: tuple = LD.HS) -> list:
    files = [SVOD, CAL, IMP, data.FEATURES_DISS] + [M.BARS / f"{t}.parquet" for t in data.TICKERS]
    for h in hs:
        files += [card(h), OUT / f"T4C5H{h}.unit_h{h}_O.pkl", OUT / f"T4C5H{h}.full_in_h{h}.pkl"]
    return sorted(set(files))


def params_sha(hs: tuple = LD.HS) -> str:
    fl = inputs_of(hs)
    if not all(p.exists() for p in fl):
        raise C2.NotFrozen(f"нет карточки C6, ряда B0 цикла 5, склада или календаря: регистрация невозможна ({[p.name for p in fl if not p.exists()][:3]})")
    return hashlib.sha256("".join(f"{p.name}:{C2.sha_file(p)}" for p in fl).encode()).hexdigest()


def _check(pairs: list, allowed: set) -> None:
    bad = [i for i, _ in pairs if i not in allowed]
    if bad or any(i.split(".", 1)[1].split(".")[0] in LD.DEFERRED for i, _ in pairs if "." in i):
        raise Refusal(f"не заявлено в лестнице C6 или отложено (K1, K1p): {bad[:3] or 'отложенный id'}")


def _write(pairs: list, scope: str, note: str, path: Path, dry: bool, sp: str, sc: str) -> list:
    if dry:
        return pairs
    done = {(r["id"], r["h"]) for r in reestr.read(path) if r["kind"] == "reg"}
    if any((i, str(h)) in done for i, h in pairs):
        raise reestr.RegistryError("часть пар цикла 6 уже зарегистрирована: регистрация не повторяется")
    for i, h in pairs:
        reestr.register(i, "T4", "C6", scope, sc, sp, f"{note}; {LD.status_of(h, i.split('.', 1)[1].removesuffix('.full'))}", path, h=h)
    return pairs


def register(path: Path = reestr.REESTR, dry: bool = True, pairs: list | None = None) -> list:
    declared = LD.all_registered()
    pairs = declared if pairs is None else pairs
    _check(pairs, {i for i, _ in declared})
    return _write(pairs, "dev", "гибрид цикл 6 (шкала О), dev", path, dry, params_sha(), code_sha())


def register_full(h: int, chain: list, path: Path = reestr.REESTR, dry: bool = True) -> list:
    pairs = [(i, h) for i in LD.full_ids(h, chain)]
    return _write(pairs, "full", f"гибрид цикл 6 h{h}, full 2017–2025", path, dry, params_sha(), code_sha())


def main(a: list) -> list:
    flags = [x for x in a if x.startswith("--") or (x.startswith("-") and x != "-")]
    if set(flags) - {"--write"}:
        raise SystemExit(f"неизвестный флаг {sorted(set(flags) - {'--write'})}: отказ без записи")
    dry = "--write" not in a
    pos = [x for x in a if x not in flags]
    if pos[:1] == ["full"]:
        if len(pos) != 3 or not pos[1].isdigit() or int(pos[1]) not in LD.HS:
            raise SystemExit("full <h> <цепочка через запятую|->: отказ без записи")
        return register_full(int(pos[1]), [] if pos[2] == "-" else pos[2].split(","), dry=dry)
    if pos:
        raise SystemExit(f"неизвестный аргумент {pos}: отказ без записи")
    return register(dry=dry)


if __name__ == "__main__":
    out = main(sys.argv[1:])
    for i, h in out:
        print(i, h)
    print("пар:", len(out))
