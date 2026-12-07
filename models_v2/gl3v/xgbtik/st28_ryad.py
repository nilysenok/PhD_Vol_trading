"""Круг 9 (лист К9-Л1): ряды опоры g и m на ВСЕ строки панели, h ∈ {1, 5, 22}; загрузчик и команды.

g — регрессия раз в год (якорь 01.01.y, цель закрыта до якоря, окно 62 мес.), m — раз в месяц (якорь — 1-е число месяца строки); части K14 — `st25_k14` через `st28_engine`.
Столбцы — как у `st25_ryad`: ticker, date, h, f, opora (= ln f, шкала base_margin), repl, yakor (год строки), pravilo (g | m | net), n_par.
Загрузчик: `load_opora(variant, h)` с проверкой sha256. Команды: `--write`, `--check`, `--sdvig` (Д1), `--dev` (таблица OPORY_dev, только цели ≤ 31.12.2021).
Панель — `st25_ryad.load_panel()` (до 31.12.2025; отложенная выборка не читается)."""
from __future__ import annotations

import sys

import pandas as pd

from . import st25_ryad as R25, st28_engine as E
from .consts import DIR, HORIZONS
from .store import sha_file

OUT_DIR = DIR / "opora_k14"
VARIANTS = ("g", "m")


def build(panel: pd.DataFrame, variant: str, h: int) -> tuple:
    """(кадр опоры, сведения якорей) варианта g | m на горизонт h."""
    return E.build(panel, variant, h)


def path(variant: str, h: int, root=OUT_DIR):
    return root / f"opora_{variant}_h{h}.parquet"


def sha_path(variant: str, h: int, root=OUT_DIR):
    return root / f"opora_{variant}_h{h}.sha256"


def write_all(panel: pd.DataFrame, root=OUT_DIR) -> list:
    root.mkdir(parents=True, exist_ok=True)
    out = []
    for v in VARIANTS:
        for h in HORIZONS:
            fr, _ = build(panel, v, h)
            f = path(v, h, root)
            fr.to_parquet(f, index=False)
            s = sha_file(f)
            sha_path(v, h, root).write_text(f"{s}  {f.name}\n")
            out.append((v, h, len(fr), s))
    return out


def load_opora(variant: str, h: int, root=OUT_DIR) -> pd.DataFrame:
    """Ряд опоры (g | m, h) из файла; sha256 файла сверяется с записанным (`.sha256`), иначе ValueError."""
    if variant not in VARIANTS:
        raise ValueError(f"вариант {variant!r}: g | m")
    f, s = path(variant, h, root), sha_path(variant, h, root)
    if not f.exists() or not s.exists():
        raise FileNotFoundError(f"нет ряда опоры {f}; `python3 -m models_v2.gl3v.xgbtik.st28_ryad --write`")
    have, want = sha_file(f), s.read_text().split()[0]
    if have != want:
        raise ValueError(f"{f.name}: sha256 {have[:16]}… не равен записанному {want[:16]}…")
    return pd.read_parquet(f)


def check_all(panel: pd.DataFrame, root=OUT_DIR) -> bool:
    ok = True
    for v in VARIANTS:
        for h in HORIZONS:
            try:
                saved = load_opora(v, h, root)
                fr, _ = build(panel, v, h)
                pd.testing.assert_frame_equal(fr, saved, check_exact=True)
                print(f"ok {v} h{h}: {len(fr)} строк, sha256 {sha_file(path(v, h, root))[:16]}…")
            except (AssertionError, ValueError, FileNotFoundError) as e:
                ok = False
                print(f"РАСХОЖДЕНИЕ {v} h{h}: {str(e)[:300]}")
    return ok


def main(argv: list) -> int:
    from . import st28_sverka as SV
    cmd = argv[0] if argv else ""
    if cmd not in ("--write", "--check", "--sdvig", "--dev"):
        print(__doc__)
        return 2
    p = R25.load_panel()
    if cmd == "--write":
        for v, h, n, s in write_all(p):
            print(f"записан {v} h{h}: {n} строк, sha256 {s}")
        return 0
    if cmd == "--check":
        return 0 if check_all(p) else 1
    if cmd == "--sdvig":
        return 0 if SV.sdvig(p) else 1
    return 0 if SV.dev_table(p) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
