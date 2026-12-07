"""В36-PAKET: ряд и дневные потери h5 теста 2019 с дообучением на 2018 годе (`H5-T3.P.A`) — 6 новых файлов пакета.

Источник — `data/regen/gl3v_lgbm/nh/t19r/T19R_P.parquet` (готовый ряд прогона `H5-T3.P.A.t19`, зёрна 42–44; прогон не повторяется, `--t19` не запускается).
Только строки 2019 года (у модели нет вневыборочных строк 2018 года). Схема — как у `LGBM_NH_T2019_h5`: геометрическое среднее зёрен в `f`, потеря строки — среднее потерь зёрен.
Приём: М17 из файла потерь = 0,377300 до шести знаков, иначе отказ до записи. Существующие файлы не перезаписываются.
"""
from __future__ import annotations

import json
import sys

import pandas as pd

from models_v2.gl3v.lgbm_nhry import build, losses, spec

KEY = "T2019_h5A"
VERSIYA = "H5-T3.P.A.t19"
RECORDED = 0.377300
SRC = spec.NH / "t19r/T19R_P.parquet"
SRC_JSON = spec.NH / "t19r/T19R_P.json"


def file_names() -> dict:
    return {"ser": f"{spec.PREFIX}_{KEY}", "pot": f"{spec.PREFIX}_POTERI_{KEY}", "seeds": f"{spec.PREFIX}_ZERNA_{KEY}"}


def data_files() -> list:
    return sorted(f"{n}.{e}" for n in file_names().values() for e in ("parquet", "csv"))


def make() -> dict:
    d = spec.read(SRC, columns=["date", "ticker", "tp", "rv", "G", "seed"])
    seeds = d.rename(columns={"G": "f"})[["ticker", "date", "tp", "rv", "seed", "f"]]
    if not (pd.to_datetime(seeds["date"]).dt.year == 2019).all():
        raise RuntimeError("в ряде h5 с дообучением есть строки не 2019 года")
    ser = losses.series(losses.geo_of_seeds(seeds, "f"), VERSIYA, rol=True)
    loss = losses.seed_loss(seeds, "f").reindex(pd.MultiIndex.from_frame(ser[["ticker", "date"]])).to_numpy()
    zs = seeds.assign(versiya=VERSIYA).sort_values(["ticker", "date", "seed"]).reset_index(drop=True)
    return {"ser": ser, "pot": losses.poteri(ser, loss), "seeds": zs}


def accept(pot: pd.DataFrame) -> float:
    """М17 из файла потерь = записанному до шести знаков; иначе стоп (до записи файлов)."""
    a = losses.m17(pot, "A")
    if round(a, 6) != RECORDED:
        raise RuntimeError(f"СТОП: М17 {a:.9f} не равна {RECORDED:.6f}")
    return a


def load_made() -> dict:
    return {p: pd.read_parquet(spec.OUT / f"{n}.parquet") for p, n in file_names().items()}


def sums_lines() -> list:
    return [f"{build.sha256(spec.OUT / n)}  {n}" for n in data_files()]


def write_all() -> dict:
    m = make()
    accept(m["pot"])
    for n in data_files():
        if (spec.OUT / n).exists():
            raise FileExistsError(spec.OUT / n)
    for part, name in file_names().items():
        m[part].to_parquet(spec.OUT / f"{name}.parquet", index=False)
        m[part].to_csv(spec.OUT / f"{name}.csv", index=False)
    return m


def append_sums() -> list:
    """Дописывает суммы 6 файлов в конец `SHA256SUMS.txt`; прежние строки не меняются."""
    p = spec.DOCS / "SHA256SUMS.txt"
    old = p.read_text(encoding="utf-8")
    if any(n in old for n in data_files()):
        raise RuntimeError("суммы h5 теста 2019 с дообучением уже дописаны")
    new = sums_lines()
    p.write_text(old + "\n".join(new) + "\n", encoding="utf-8")
    return new


def json_m17() -> float:
    return float(json.loads(SRC_JSON.read_text(encoding="utf-8"))["m17_t19_G"])


def main() -> int:
    m = write_all()
    new = append_sums()
    print(f"новых файлов данных: {len(new)}; строк {len(m['ser'])}, зёрен {len(m['seeds'])}; М17 {losses.m17(m['pot']):.9f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
