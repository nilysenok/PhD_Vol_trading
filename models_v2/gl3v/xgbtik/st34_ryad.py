"""Круг 11 (лист К11-Л1): ряды семи новых опор (`st34_engine.NAMES`) на ВСЕ строки панели, h ∈ {1, 5, 22}; загрузчик и команды.

Столбцы — как у `st31_ryad`: ticker, date, h, f, opora (= ln f — шкала base_margin деревьев), repl, yakor (год строки), pravilo (имя опоры | net), n_par.
Загрузчик `load_opora(variant, h)`: новые имена — свой файл с проверкой sha256; `st` и прежние имена круга 10 — переадресация на `st31_ryad.load_opora`. Файлы лежат там же: `opora_k14/opora_{variant}_h{h}.parquet` + `.sha256`.
Панель — `st25_ryad.load_panel()` (до 31.12.2025). Команды: `--write [имена…]` (без имён — все семь; сначала можно `lpc62k lpc62g`), `--check` (пересчёт и побитная сверка), `--sdvig` (Д1),
`--sverka` (где ограничение скачка задело строки: счёт строк по годам и отличие от рядов круга 10), `--dev` (таблица OPORY_K11_dev, цель не позже 31.12.2021)."""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from . import st25_ryad as R25, st31_ryad as R31, st34_engine as E
from .consts import HORIZONS
from .st25_sverka import _corrs
from .store import sha_file

OUT_DIR = R31.OUT_DIR
VARIANTS = E.NAMES
OLD = {"lpc62k": "lp62k", "lpc62g": "lp62g", "lpceg": "lpeg", "l0c62g": "l062g"}  # одноимённые опоры круга 10 (без ограничения скачка)


def build(panel: pd.DataFrame, variant: str, h: int, pr=None) -> tuple:
    """(кадр опоры, сведения) нового варианта на горизонт h."""
    return E.forecast(panel, variant, h, pr)


def write_all(panel: pd.DataFrame, root=OUT_DIR, variants=VARIANTS) -> list:
    from . import st31_reg as G
    root.mkdir(parents=True, exist_ok=True)
    pr, out = G.prep(panel), []
    for v in variants:
        for h in HORIZONS:
            fr, _ = build(panel, v, h, pr)
            f = R31.path(v, h, root)
            fr.to_parquet(f, index=False)
            s = sha_file(f)
            R31.sha_path(v, h, root).write_text(f"{s}  {f.name}\n")
            out.append((v, h, len(fr), s))
    return out


def load_opora(variant: str, h: int, root=OUT_DIR) -> pd.DataFrame:
    """Ряд опоры (variant, h); sha256 файла сверяется с записанным, иначе ValueError; нет файла — FileNotFoundError. Не новое имя — `st31_ryad.load_opora` (`st` и 12 опор круга 10)."""
    if variant not in VARIANTS:
        return R31.load_opora(variant, h, root)
    f, s = R31.path(variant, h, root), R31.sha_path(variant, h, root)
    if not f.exists() or not s.exists():
        raise FileNotFoundError(f"нет ряда опоры {f}; `python3 -m models_v2.gl3v.xgbtik.st34_ryad --write`")
    have, want = sha_file(f), s.read_text().split()[0]
    if have != want:
        raise ValueError(f"{f.name}: sha256 {have[:16]}… не равен записанному {want[:16]}…")
    return pd.read_parquet(f)


def check_all(panel: pd.DataFrame, root=OUT_DIR, variants=VARIANTS) -> bool:
    from . import st31_reg as G
    ok, pr = True, G.prep(panel)
    for v in variants:
        for h in HORIZONS:
            try:
                saved = load_opora(v, h, root)
                fr, _ = build(panel, v, h, pr)
                pd.testing.assert_frame_equal(fr, saved, check_exact=True)
                print(f"ok {v} h{h}: {len(fr)} строк, sha256 {sha_file(R31.path(v, h, root))[:16]}…")
            except (AssertionError, ValueError, FileNotFoundError) as e:
                ok = False
                print(f"РАСХОЖДЕНИЕ {v} h{h}: {str(e)[:300]}")
    return ok


def sdvig(p: pd.DataFrame, root=OUT_DIR, variants=VARIANTS) -> bool:
    """Д1 (как `st31_ryad.sdvig`): корреляция ln f строки t с ln RV дня t+s, s = −2…+1, строки 2017–2021, по уровням и по приращениям; принято: максимум не при s = +1 и при s = 0 хотя бы у одной проверки."""
    ok, lr = True, np.log(p["rv"].where(p["rv"] > 0))
    fmt = lambda c: " ".join(f"{x:.4f}" for x in c)  # noqa: E731
    sel = p["date"].dt.year.between(2017, 2021).to_numpy()
    for v in variants:
        for h in HORIZONS:
            a = load_opora(v, h, root)["opora"]
            lv = _corrs(p, a.to_numpy(), lr, sel, False)
            dl = _corrs(p, a.groupby(p["ticker"], sort=False).diff().to_numpy(), lr, sel, True)
            good = int(np.argmax(lv)) != 3 and int(np.argmax(dl)) != 3 and 2 in (int(np.argmax(lv)), int(np.argmax(dl)))
            ok &= good
            print(f"{v} h{h}: s=-2..+1 | уровни {fmt(lv)} (макс s={(-2, -1, 0, 1)[int(np.argmax(lv))]}) | приращения {fmt(dl)} (макс s={(-2, -1, 0, 1)[int(np.argmax(dl))]}) -> {'ok' if good else 'НЕ НА МЕСТЕ'}")
    return ok


def clip_counts(panel: pd.DataFrame, variant: str, h: int, pr=None, old=None) -> dict:
    """Только счёт строк по годам: {год: (строк с опорой, скачок ограничен, опора отличается от одноимённой круга 10 побитно)}; без метрик. old — ряд круга 10 (кадр; по умолчанию файл)."""
    fr, info = build(panel, variant, h, pr)
    yr, has = fr["date"].dt.year.to_numpy(), fr["f"].notna().to_numpy()
    if variant in OLD:
        old = (R31.load_opora(OLD[variant], h) if old is None else old)["f"].to_numpy()
        dif = ~((fr["f"].to_numpy() == old) | (np.isnan(fr["f"].to_numpy()) & np.isnan(old)))
    else:
        dif = np.zeros(len(fr), bool)
    return {int(y): (int((has & (yr == y)).sum()), int((info["clip"] & (yr == y)).sum()), int((dif & (yr == y)).sum())) for y in np.unique(yr)}


def sverka(p: pd.DataFrame, variants=VARIANTS) -> bool:
    """Печать счёта строк по годам; известный ответ: отличие от круга 10 только там, где скачок ограничен."""
    from . import st31_reg as G
    pr, good = G.prep(p), True
    for v in variants:
        for h in HORIZONS:
            c = clip_counts(p, v, h, pr)
            print(f"{v} h{h}: " + "; ".join(f"{y}: {a}/{b}/{d}" for y, (a, b, d) in c.items()) + "  (с опорой / скачок ограничен / отличие от круга 10)")
            good &= all(d <= b for _, b, d in c.values())
    return good


def main(argv: list) -> int:
    cmd, names = (argv[0] if argv else ""), tuple(argv[1:]) or VARIANTS
    if cmd not in ("--write", "--check", "--sdvig", "--sverka", "--dev") or any(n not in VARIANTS for n in names):
        print(__doc__)
        return 2
    p = R25.load_panel()
    if cmd == "--write":
        for v, h, n, s in write_all(p, variants=names):
            print(f"записан {v} h{h}: {n} строк, sha256 {s}")
        return 0
    if cmd == "--check":
        return 0 if check_all(p, variants=names) else 1
    if cmd == "--sdvig":
        return 0 if sdvig(p, variants=names) else 1
    if cmd == "--sverka":
        return 0 if sverka(p, names) else 1
    from . import st34_dev as D
    return 0 if D.dev_table(p) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
