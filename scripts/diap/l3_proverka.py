"""L3: проверка файла прогнозов и манифест (SHA-256 входов и кода)."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "moex_volatility" / "results" / "final" / "strategies" / "data"
OHLCV = DATA / "ohlcv_daily_full.parquet"
VPRED_DISS = DATA / "vpred_aligned.parquet"
POLYA = ["date", "ticker", "sigma_h1", "sigma_h5", "sigma_h22"]
POSLEDNYAYA_DATA = pd.Timestamp("2026-02-03")
PERVAYA_DATA = pd.Timestamp("2017-01-03")  # прогнозы диссертации начинаются 03.01.2017 (spec §1)
KOD = ["scripts/diap/pereschet.py", "scripts/diap/l3_dvizhok.py", "scripts/diap/l3_proverka.py",
       "scripts/diap/l3_sverka.py"]
LEGACY = ["strategies_walkforward.py", "strategies_walkforward_v4.py",
          "strategies_walkforward_v4_1.py", "s5_rerun.py", "s5s6_rerun.py"]


class OtkazVhoda(Exception):
    """Файл прогнозов или манифест не прошли проверку."""


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blok in iter(lambda: f.read(1 << 20), b""):
            h.update(blok)
    return h.hexdigest()


def prochitat_prognozy(path):
    """Чтение parquet; нечитаемый файл — отказ с понятным текстом, а не трассировка."""
    import pyarrow
    try:
        return pd.read_parquet(path)
    except (pyarrow.ArrowInvalid, FileNotFoundError) as e:
        raise OtkazVhoda(f"прогнозы: файл {path} не читается как parquet ({type(e).__name__})") from e


def proverit_prognozy(df, tikery):
    """Формат, период, 17 бумаг, нет дат после 03.02.2026; иначе OtkazVhoda с понятным текстом."""
    if not isinstance(df, pd.DataFrame):
        raise OtkazVhoda("прогнозы: не таблица")
    lishnie = [c for c in POLYA if c not in df.columns]
    if lishnie:
        raise OtkazVhoda(f"прогнозы: нет полей {lishnie}; нужны {POLYA}")
    if not np.issubdtype(df["date"].dtype, np.datetime64):
        raise OtkazVhoda("прогнозы: поле date должно быть датой (datetime64)")
    if df["date"].max() > POSLEDNYAYA_DATA:
        raise OtkazVhoda(f"прогнозы: есть даты после 03.02.2026 (макс. {df['date'].max().date()}); "
                         "отложенная выборка не открывается")
    if df["date"].min() > PERVAYA_DATA:
        raise OtkazVhoda(f"прогнозы: период начинается {df['date'].min().date()}, нужно не позже "
                         f"{PERVAYA_DATA.date()}")
    est, nuzhno = set(df["ticker"].unique()), set(tikery)
    if est != nuzhno:
        raise OtkazVhoda(f"прогнозы: бумаги не совпадают; нет {sorted(nuzhno - est)}, "
                         f"лишние {sorted(est - nuzhno)}")
    if df.duplicated(["date", "ticker"]).any():
        raise OtkazVhoda("прогнозы: повторы (date, ticker)")
    vals = df[["sigma_h1", "sigma_h5", "sigma_h22"]].to_numpy(dtype=float)
    if np.isinf(vals).any() or (vals[~np.isnan(vals)] < 0).any():
        raise OtkazVhoda("прогнозы: sigma_* содержит inf или отрицательные значения")


def sobrat_manifest(prognozy_path, root=ROOT, ohlcv=OHLCV):
    kod = {p: sha256(root / p) for p in KOD}
    kod.update({f"legacy_c22a4b3/{f}": sha256(root / "scripts/diap/legacy_c22a4b3" / f)
                for f in LEGACY})
    return {"prognozy_sha256": sha256(prognozy_path), "ohlcv_daily_sha256": sha256(ohlcv),
            "kod_sha256": kod}


def proverit_manifest(manifest_path, prognozy_path, root=ROOT, ohlcv=OHLCV):
    """Манифест выхода должен совпасть с текущими прогнозами и кодом, иначе OtkazVhoda."""
    m = json.loads(Path(manifest_path).read_text())
    tek = sobrat_manifest(prognozy_path, root, ohlcv)
    for k in ("prognozy_sha256", "ohlcv_daily_sha256", "kod_sha256"):
        if m.get(k) != tek[k]:
            raise OtkazVhoda(f"манифест {manifest_path}: {k} не совпадает с текущим; "
                             "позиции получены на других входах или коде")
    return m
