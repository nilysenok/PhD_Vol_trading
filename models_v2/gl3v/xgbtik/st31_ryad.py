"""Круг 10 (лист К10-Л1): ряды 12 опор `l{0,s,p}{62,e}{k,g}` и справки `st` на ВСЕ строки панели, h ∈ {1, 5, 22}; загрузчик и команды.

Столбцы — как у `st25_ryad` / `st28_ryad`: ticker, date, h, f, opora (= ln f — шкала base_margin деревьев; `f = exp(opora)`), repl, yakor (год строки), pravilo (имя опоры | net), n_par.
Загрузчик: `load_opora(variant, h)` с проверкой sha256; variant — одно из `VARIANTS` (12 имён и `st`). Панель — `st25_ryad.load_panel()` (до 31.12.2025; отложенная выборка не читается).
Команды: `--write`, `--check` (пересчёт и побитная сверка), `--sdvig` (Д1), `--st-sverka` (справка `st` против ячеек `T18gp_0`), `--dev` (таблица OPORY_K10_dev, цель не позже 31.12.2021)."""
from __future__ import annotations

import sys

import pandas as pd

from . import st25_ryad as R25, st31_engine as E, st31_st as ST
from .consts import DIR, HORIZONS
from .st25_sverka import _corrs
from .store import sha_file

OUT_DIR = DIR / "opora_k14"
VARIANTS = E.NAMES + (ST.NAME,)


def build(panel: pd.DataFrame, variant: str, h: int, pr=None) -> tuple:
    """(кадр опоры, сведения якорей) варианта из `VARIANTS` на горизонт h."""
    if variant == ST.NAME:
        return ST.forecast(panel, h)
    return E.forecast(panel, variant, h, pr)


def path(variant: str, h: int, root=OUT_DIR):
    return root / f"opora_{variant}_h{h}.parquet"


def sha_path(variant: str, h: int, root=OUT_DIR):
    return root / f"opora_{variant}_h{h}.sha256"


def write_all(panel: pd.DataFrame, root=OUT_DIR, variants=VARIANTS) -> list:
    from . import st31_reg as G
    root.mkdir(parents=True, exist_ok=True)
    pr, out = G.prep(panel), []
    for v in variants:
        for h in HORIZONS:
            fr, _ = build(panel, v, h, pr)
            f = path(v, h, root)
            fr.to_parquet(f, index=False)
            s = sha_file(f)
            sha_path(v, h, root).write_text(f"{s}  {f.name}\n")
            out.append((v, h, len(fr), s))
    return out


def load_opora(variant: str, h: int, root=OUT_DIR) -> pd.DataFrame:
    """Ряд опоры (variant, h) из файла; sha256 файла сверяется с записанным (`.sha256`), иначе ValueError; нет файла — FileNotFoundError."""
    if variant not in VARIANTS:
        raise ValueError(f"вариант {variant!r}: один из {VARIANTS}")
    f, s = path(variant, h, root), sha_path(variant, h, root)
    if not f.exists() or not s.exists():
        raise FileNotFoundError(f"нет ряда опоры {f}; `python3 -m models_v2.gl3v.xgbtik.st31_ryad --write`")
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
                print(f"ok {v} h{h}: {len(fr)} строк, sha256 {sha_file(path(v, h, root))[:16]}…")
            except (AssertionError, ValueError, FileNotFoundError) as e:
                ok = False
                print(f"РАСХОЖДЕНИЕ {v} h{h}: {str(e)[:300]}")
    return ok


def sdvig(p: pd.DataFrame, root=OUT_DIR, variants=VARIANTS) -> bool:
    """Д1 (как `st28_sverka.sdvig`): корреляция ln f строки t с ln RV дня t+s, s = −2…+1, строки 2017–2021, по уровням и по приращениям; принято: максимум не при s = +1 и при s = 0 хотя бы у одной проверки."""
    import numpy as np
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


def main(argv: list) -> int:
    cmd = argv[0] if argv else ""
    if cmd not in ("--write", "--check", "--sdvig", "--st-sverka", "--dev"):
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
        return 0 if sdvig(p) else 1
    if cmd == "--st-sverka":
        return 0 if ST.sverka(p, {h: load_opora(ST.NAME, h) for h in HORIZONS}) else 1
    from . import st31_dev as D
    return 0 if D.dev_table(p) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
