"""Круг 8 (лист К8-Л1): ряды опоры П1 «K14» и П2 «K14+» на ВСЕ строки панели, h ∈ {1, 5, 22}; команды.

Строка (бумага, дата t года y) получает прогноз регрессии якоря y (`st25_k14`; обучение — только пары с датой не позже 31.12.(y−2) и целью, закрытой до 01.01.y) — одинаково для строк
обучения, валидации и прогноза деревьев: опора зависит от бумаги, даты и горизонта, а не от ячейки. Столбцы: ticker, date, h, f (прогноз RV), opora (= ln f — шкала base_margin ячеек пакета:
`st12_cell` «base_score = 0, base_margin = опора», цель деревьев ln(RV + EPS)), repl, yakor, pravilo (k14 / rannij / net), n_par. Панель — `common.data.load("full", "diss")` до 31.12.2025 (из неё собрана
`matrica_234.parquet`; цели строк конца декабря 2025 закрываются в январе 2026, не позже 03.02.2026 — основная панель, отложенная выборка не читается).
Команды: `--write` (ряды и sha256 рядом), `--check` (пересчёт и побитная сверка), `--sverka` (известный ответ: ряды K14 HAR-J), `--sdvig` (Д1), `--rannie` (строки ранних лет)."""
from __future__ import annotations

import sys

import pandas as pd

from . import st25_k14 as K, st25_p2 as P2
from .consts import DIR, HORIZONS, LAST_DATE
from .store import sha_file

OUT_DIR = DIR / "opora_k14"
VARIANTS = ("p1", "p2")
TP_LIMIT = pd.Timestamp("2026-02-03")  # цели строк конца 2025 года (основная панель; отложенная выборка с 02.03.2026 не читается)
COLS = ["date", "ticker", "rv", "close", "jump", "rsv_neg", "volume"]


def load_panel() -> pd.DataFrame:
    """Панель проекта до 31.12.2025 (отсортирована по бумаге и дате; индекс 0…n−1); цели и их даты — по панели полной отсечки (не позже 03.02.2026)."""
    from models_v2.gl3v.common import data
    p = data.load("full", "diss")
    p = p[p["date"] <= LAST_DATE]
    p = p[COLS + [f"{k}{h}" for k in ("y", "tp") for h in HORIZONS]].reset_index(drop=True)
    check_panel(p)
    return p


def check_panel(p: pd.DataFrame) -> None:
    if p["date"].max() > LAST_DATE or any(p[f"tp{h}"].max() > TP_LIMIT for h in HORIZONS):
        raise ValueError("панель вышла за 31.12.2025 / 03.02.2026")
    if not p.sort_values(["ticker", "date"], kind="stable").index.equals(p.index):
        raise ValueError("панель не отсортирована по (бумага, дата)")


def build(panel: pd.DataFrame, variant: str, h: int) -> tuple:
    """(кадр опоры, сведения якорей) варианта p1 / p2 на горизонт h."""
    if variant not in VARIANTS:
        raise ValueError(f"вариант {variant!r}: p1 | p2")
    return K.forecast(panel, h, P2.extra(panel) if variant == "p2" else None)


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
    """Ряд опоры (вариант, h) из файла; sha256 файла сверяется с записанным рядом (`.sha256`), иначе ValueError."""
    f, s = path(variant, h, root), sha_path(variant, h, root)
    if not f.exists() or not s.exists():
        raise FileNotFoundError(f"нет ряда опоры {f}; `python3 -m models_v2.gl3v.xgbtik.st25_ryad --write`")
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
    from . import st25_sverka as SV
    cmd = argv[0] if argv else ""
    if cmd not in ("--write", "--check", "--sverka", "--sdvig", "--rannie"):
        print(__doc__)
        return 2
    p = load_panel()
    if cmd == "--write":
        for v, h, n, s in write_all(p):
            print(f"записан {v} h{h}: {n} строк, sha256 {s}")
        return 0
    if cmd == "--check":
        return 0 if check_all(p) else 1
    if cmd == "--sverka":
        return 0 if SV.sverka(p) else 1
    if cmd == "--sdvig":
        return 0 if SV.sdvig(p) else 1
    SV.rannie(p)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
