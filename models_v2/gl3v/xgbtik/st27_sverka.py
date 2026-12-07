"""К8-Л3: сверки готовых ячеек (читают файлы, ничего не считают заново).

  python3 -m models_v2.gl3v.xgbtik.st27_sverka --nol       T25x_0: ŷ = ряд опоры побитно (даты прогноза 2017–2021, цель ≤ 31.12.2021) и М17 dev формы exp = dev самой HAR-J K14 (отн. ≤ 1e-9)
  python3 -m models_v2.gl3v.xgbtik.st27_sverka --dekabr    якорь 2025: строки года без цели — 17 / 85 / 374 (только ЧИСЛА строк и конечность ŷ; значения прогнозов и метрики после 2021 не печатаются)
  python3 -m models_v2.gl3v.xgbtik.st27_sverka --trainrows число обучающих строк модели настройки и итоговой по якорям 2017…2021 (из json ячеек, бумаги суммой)
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data

from . import ocenka, st26_metrika as MK, st27_stages as S, store
from .consts import CELLS, HORIZONS
from .st25_ryad import load_opora

DEV_YEARS = tuple(range(2017, 2022))
EXPECT = {1: 17, 5: 85, 22: 374}


def k14_dev(h: int) -> float:
    """М17 dev самой HAR-J K14 (ряд из копии HAR-J, только чтение): даты прогноза 2017–2021, цель ≤ 31.12.2021."""
    fr = pd.read_parquet(MK.K14_DIR / MK.k14_file(h)).rename(columns={"tp": "tdate"})
    b = MK.select(fr, "B")
    return MK.mean_qlike(b[b["tdate"] <= MK.TMAX_DEV], MK.YEARS_DEV)


def nol(x: str = "k") -> bool:
    ok = True
    for h in HORIZONS:
        rows = ocenka.read_stage(f"T25{x}_0", h, DEV_YEARS, MK.TMAX_DEV, CELLS)
        if rows is None:
            print(f"T25{x}_0 h{h}: ячейки не готовы")
            return False
        op = load_opora(S.VARIANT[x], h).set_index(["ticker", "date"])["opora"]
        want = op.reindex(pd.MultiIndex.from_frame(rows[["ticker", "date"]])).to_numpy()
        same = bool(np.array_equal(rows["yhat"].to_numpy(), want))
        fr = pd.DataFrame({"date": rows["date"], "ticker": rows["ticker"], "rv": rows["rv"], "f": np.exp(rows["yhat"]), "tdate": rows["tdate"]})
        b = MK.select(fr, "B")
        got, ref = MK.mean_qlike(b[b["tdate"] <= MK.TMAX_DEV], MK.YEARS_DEV), k14_dev(h)
        rel = abs(got / ref - 1.0) if x == "k" else float("nan")
        ok &= same and (x != "k" or rel <= 1e-9)
        print(f"T25{x}_0 h{h}: строк {len(rows)}, yhat == opora побитно: {'да' if same else 'НЕТ'}; М17 dev {got:.6f}; HAR-J K14 dev {ref:.6f}; отн. расхождение {rel:.2e}" if x == "k"
              else f"T25{x}_0 h{h}: строк {len(rows)}, yhat == opora побитно: {'да' if same else 'НЕТ'}; М17 dev {got:.6f}")
    return ok


def dekabr(root=CELLS) -> bool:
    """Строки якоря 2025 без цели (rv пуст): число и конечность ŷ у каждой ступени и h; печатаются только числа строк."""
    ok = True
    for st, sp in S.ST27.items():
        for h in sp["hs"]:
            parts = []
            for t in data.TICKERS:
                pq, js = store.paths(st, t, h, 2025, root)
                if not (pq.exists() and js.exists()):
                    parts = None
                    break
                parts.append(pd.read_parquet(pq, columns=["rv", "yhat"]))
            if parts is None:
                continue
            d = pd.concat(parts)
            n = int(d["rv"].isna().sum())
            good = n == EXPECT[h] and bool(np.isfinite(d.loc[d["rv"].isna(), "yhat"]).all())
            ok &= good
            print(f"{st} h{h}: строк года 2025 {len(d)}, без цели {n} (ожидалось {EXPECT[h]}), ŷ конечен: {'да' if good else 'НЕТ'}")
    return ok


def trainrows(stage: str, h: int, root=CELLS) -> dict:
    """{якорь 2017…2021: (строк обучения настройки, итога, без опоры в окне итога)} — суммы по 17 бумагам (нет ячейки бумаги — пропуск)."""
    out = {}
    for y in DEV_YEARS:
        a = np.zeros(3, dtype=int)
        for t in data.TICKERS:
            js = store.paths(stage, t, h, y, root)[1]
            if js.exists():
                m = json.loads(js.read_text())
                a += [m["n_train_tune"], m["n_train_final"], m["n_no_opora_train"]]
        out[y] = tuple(int(v) for v in a)
    return out


def main(argv: list) -> int:
    S.register()
    cmd = argv[0] if argv else ""
    if cmd == "--nol":
        return 0 if all([nol("k")] + ([nol("kp")] if "--kp" in argv else [])) else 1
    if cmd == "--dekabr":
        return 0 if dekabr() else 1
    if cmd == "--trainrows":
        for h in HORIZONS:
            print(f"h{h}", {y: v for y, v in trainrows(f"T25k12_5", h).items()})
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
