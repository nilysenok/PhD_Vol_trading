"""Сборка пакета рядов: чтение готовых рядов ворот и ряда повтора h1 теста 2019 → файлы пакета (parquet и csv) + SHA256SUMS. Обучений нет."""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from models_v2.gl3v.lgbm_nhry import losses, spec

# ключ файла -> (ключ ворот в spec.GATES, h5-зёрна?)
KEYS = {"full_h1": "h1", "full_h5": "h5", "full_h22": "h22", "full_h22k1": "h22k1", "T2019_h1": "T19_h1", "T2019_h1P": "T19_h1P",
        "T2019_h5": "T19_h5", "T2019_h22": "T19_h22", "T2019_h22k1": "T19_h22k1"}


def _full_h5() -> tuple:
    d = spec.read(spec.SRC["h5"])
    seeds = d.assign(seed=d["seed_i"].map(dict(enumerate(spec.SEEDS))))[["ticker", "date", "tp", "rv", "seed", "F"]].rename(columns={"F": "f"})
    return losses.geo_of_seeds(seeds, "f"), seeds


def _t19_h5() -> tuple:
    d = spec.read(spec.SRC["T19_h5"])
    seeds = d.rename(columns={"G": "f"})[["ticker", "date", "tp", "rv", "seed", "f"]]
    return losses.geo_of_seeds(seeds, "f"), seeds


def _raw(key: str) -> tuple:
    """(ряд без схемы, зёрна или None) по ключу файла."""
    if key == "full_h1":
        return spec.read(spec.SRC["h1"], columns=["date", "ticker", "rv", "f", "tp"]), None
    if key == "full_h5":
        return _full_h5()
    if key in ("full_h22", "full_h22k1"):
        d = spec.read(spec.SRC["h22"])
        d = d[d["k1"] == (key == "full_h22k1")]
        return d.assign(f=d["F"])[["date", "ticker", "rv", "f", "tp"]], None  # `F` — итоговый прогноз ворот; столбец `f` файла — опора HAR-J
    if key in ("T2019_h1", "T2019_h1P"):
        vid = "PO" if key == "T2019_h1" else "P"
        d = pd.read_parquet(spec.h1t19_path(vid))
        spec.check_limit(d)
        return d, None
    if key == "T2019_h5":
        return _t19_h5()
    d = spec.read(spec.SRC["T19_h22"])
    return d.assign(f=d["f_k1"] if key == "T2019_h22k1" else d["f"])[["date", "ticker", "rv", "f", "tp"]], None


def make(key: str) -> dict:
    """{'ser', 'pot', 'seeds'(или None)} для ключа файла; у h5 потеря строки — среднее потерь зёрен."""
    raw, seeds = _raw(key)
    t19 = key.startswith("T2019")
    versiya = spec.GATES[KEYS[key]][2]
    ser = losses.series(raw, versiya, rol=t19)
    if seeds is None:
        return {"ser": ser, "pot": losses.poteri(ser), "seeds": None}
    sl = losses.seed_loss(seeds, "f")
    loss = sl.reindex(pd.MultiIndex.from_frame(ser[["ticker", "date"]])).to_numpy()
    zs = seeds.assign(versiya=versiya).sort_values(["ticker", "date", "seed"]).reset_index(drop=True)
    return {"ser": ser, "pot": losses.poteri(ser, loss), "seeds": zs}


def file_names(key: str) -> dict:
    n = {"ser": spec.series_name(key), "pot": f"{spec.PREFIX}_POTERI_{key}"}
    if KEYS[key].endswith("h5"):
        n["seeds"] = f"{spec.PREFIX}_ZERNA_{key}"
    return n


def write_all(out: Path = spec.OUT) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    made = {}
    for key in KEYS:
        m = made[key] = make(key)
        for part, name in file_names(key).items():
            m[part].to_parquet(out / f"{name}.parquet", index=False)
            m[part].to_csv(out / f"{name}.csv", index=False)
    return made


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    h.update(Path(p).read_bytes())
    return h.hexdigest()


def data_files(out: Path = spec.OUT) -> list:
    names = [f"{n}.{e}" for key in KEYS for n in file_names(key).values() for e in ("parquet", "csv")]
    return sorted(names)


def write_sums(out: Path = spec.OUT, docs: Path = spec.DOCS) -> list:
    """SHA256SUMS.txt (формат `shasum -c`, пути от каталога данных). Файлов повтора h1 теста 2019 (`H1T19_*`) там нет: это вход, не пакет."""
    docs.mkdir(parents=True, exist_ok=True)
    lines = [f"{sha256(out / n)}  {n}" for n in data_files(out)]
    from models_v2.gl3v.lgbm_nhry import y2026
    if all((out / n).exists() for n in y2026.data_files()):  # строки 2026 года (В34-RYADY2) дописываются после прежних 40
        lines += y2026.sums_lines()
    from models_v2.gl3v.lgbm_nhry import t19a
    if all((out / n).exists() for n in t19a.data_files()):  # затем 6 файлов h5 теста 2019 с дообучением (В36-PAKET)
        lines += t19a.sums_lines()
    (docs / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return lines


def main() -> int:
    from models_v2.gl3v.lgbm_nhry import sverka, texts
    made = write_all()
    lines = write_sums()
    res = sverka.numbers(made)
    keys = sverka.keys_harj(made)
    texts.write(made, res, keys, lines)
    print(f"собрано файлов данных: {len(lines)}; строк: " + ", ".join(f"{k} {len(m['ser'])}" for k, m in made.items()))
    return 0 if all(r["ok"] for r in res) else 1


if __name__ == "__main__":
    raise SystemExit(main())
