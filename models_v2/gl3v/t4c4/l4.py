"""Р4-T4C4: ряд `US.L4` + КЛ1 (h5) по зёрнам одним файлом для кадра гибрида: наиболее точная версия LightGBM h5 по М17 dev (0,37415 против 0,37657 у `T3c5.U5`, `FIX_h5.json`).

Калиброванные кадры зёрен — `us.sel.calibrated_tp("L4", "KL1")` (КЛ1 по закрытым парам, `kal.calc`; только чтение сохранённых сырых рядов `Us.L4.h5.s42-44`, обучения нет).
Файл: date, ticker, rv, tp, f_s0, f_s1, f_s2 (прогнозы зёрен 42, 43, 44 после КЛ1); ключи и факт зёрен обязаны совпасть; строки с датой > 2025-12-31 или t+ > 2026-02-27 не пишутся (фильтр до записи; ключи FIX включают 85 пар с t+ в январе 2026).

  python3 -W ignore -m models_v2.gl3v.t4c4.l4 --write    пишет только новый файл (иное содержимое — отказ)
  python3 -W ignore -m models_v2.gl3v.t4c4.l4 --check    пересобирает и сверяет побитно с файлом, ничего не пишет
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from models_v2.gl3v.t4c4 import chan as CH

OUT = CH.ROOT / CH.L4_KL1
END, TP_END = pd.Timestamp("2025-12-31"), pd.Timestamp("2026-02-27")  # дата прогноза <= END; t+ <= TP_END: ключи FIX, толкование (60) (прежний файл с t+ <= END заменён новым именем)


def assemble(frames: list) -> pd.DataFrame:
    """Кадры зёрен (date, ticker, rv, f, tp) -> один кадр; ключи, факт и t⁺ зёрен совпадают; t⁺ ≤ 2025-12-31."""
    base = frames[0].sort_values(["date", "ticker"]).reset_index(drop=True)
    out = base[["date", "ticker", "rv", "tp"]].copy()
    for k, f in enumerate(frames):
        f = f.sort_values(["date", "ticker"]).reset_index(drop=True)
        if not (len(f) == len(base) and (f["date"].values == base["date"].values).all() and (f["ticker"].values == base["ticker"].values).all()
                and np.array_equal(f["rv"].to_numpy(), base["rv"].to_numpy()) and (f["tp"].values == base["tp"].values).all()):
            raise ValueError(f"L4+КЛ1: зерно {k}: ключи, факт или t⁺ не совпали с первым зерном")
        out[f"f_s{k}"] = f["f"].to_numpy(float)
    out = out[(out["tp"] <= TP_END) & (out["date"] <= END)].reset_index(drop=True)
    if (out[[c for c in out if c.startswith("f_s")]] <= 0).any().any():
        raise ValueError("L4+КЛ1: неположительный прогноз")
    return out


def build() -> pd.DataFrame:
    from models_v2.gl3v.us import sel  # noqa: PLC0415

    return assemble(sel.calibrated_tp("L4", "KL1"))


def main(argv: list) -> None:
    df = build()
    if "--check" in argv:
        old = pd.read_parquet(OUT)
        if not (len(old) == len(df) and all(np.array_equal(old[c].to_numpy(), df[c].to_numpy()) for c in df)):
            raise SystemExit("расхождение: файл не равен пересборке")
        print("ok (только проверка)", len(df))
    elif "--write" in argv:
        if OUT.exists():
            raise SystemExit(f"{OUT.name} уже есть: перезапись отказана")
        df.to_parquet(OUT, index=False)
        print("записано", OUT.name, len(df))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
