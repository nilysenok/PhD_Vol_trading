"""Л6: счёт B, C, D по файлу прогнозов кодом коммита c22a4b367 (параметры, сетки, комиссии, период — как в коммите).

Импортирует perezapusk_lib (Л3) и metriki_lib (Л2) без правок; moex_volatility/** не меняется.
Единственный вход, отличный от исходного прогона, — таблица прогнозов (vpred).
"""
import hashlib
import io
import json
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metriki_lib as ml  # noqa: E402
import perezapusk_lib as L  # noqa: E402

ROOT = L.ROOT
C22A = ROOT / "docs" / "plany" / "trend" / "perezapusk" / "c22a"
C22A_SHA = ROOT / "docs" / "plany" / "trend" / "pereschet" / "c22a_sha.json"
COMMIT = "c22a4b367"
CODE_SHA = {"strategies_walkforward.py": "85fe8568053e2b6721c002a7271171f3a98d9cdeaf2680b6b0397e6f81526871",
            "strategies_walkforward_v4.py": "4ed96c72644e6ca19f895d59ffb84882330e34325e8d89f5d8953ca974ec03ea"}
PARAMS_SHA = "1c2bf08c9dae81ce6fa491afc9db890db594338e7d1fbed013060cec3727e093"  # params_digest кода c22a4b367, годы 2022-2025
_SWF = ["SIGNAL_GRIDS", "B_GRIDS_V3", "C_MIN_EXPOSURE", "C_MIN_TRADES_YR", "C_FALLBACK_EXPOSURE",
        "C_FALLBACK_TRADES_YR", "C_THRESHOLDS", "C_RANGE_BANDS", "C_LOOKBACKS", "C_HORIZONS", "C_DIRECTION",
        "C_TERM_FILTER", "C_HYSTERESIS", "D_TARGET_VOLS", "D_MAX_LEVS", "D_GAMMA", "D_VOL_FLOORS",
        "D_VOL_CAPS", "D_SMOOTH", "D_HORIZONS", "D_INV_LOOKBACKS", "COMMISSION", "WARMUP"]
_V4 = ["COMM_DAILY", "D_GATE_THRESHOLDS", "EXEC_GRID_DAILY", "RM_GRIDS_V4", "TREND_RM_GRID_V4"]
_G = {}


class PereschetError(SystemExit):
    pass


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def code_dir(commit=COMMIT):
    """Скрипты коммита во временном каталоге (git archive); sha двух основных файлов сверяется до импорта."""
    p = subprocess.run(["git", "archive", "--format=tar", commit, "moex_volatility/scripts"],
                       cwd=ROOT, capture_output=True)
    if p.returncode:
        raise PereschetError(f"git archive {commit}: {p.stderr.decode()}")
    d = Path(tempfile.mkdtemp(prefix="pereschet_src_"))
    tarfile.open(fileobj=io.BytesIO(p.stdout)).extractall(d)
    scripts = d / "moex_volatility" / "scripts"
    bad = [f for f, h in CODE_SHA.items() if sha_bytes((scripts / f).read_bytes()) != h]
    if bad:
        raise PereschetError(f"sha кода не совпал с c22a4b367: {bad}")
    return scripts


def params_digest(swf, v4):
    """sha по сетке сигналов S3/S4, сеткам B, C, D, ограничениям C, комиссиям и годам счёта."""
    parts = []
    for mod, names in ((swf, _SWF), (v4, _V4)):
        for n in names:
            v = getattr(mod, n, "ABSENT")
            if n == "SIGNAL_GRIDS" and isinstance(v, dict):
                v = {k: v.get(k) for k in ("S3", "S4")}
            parts.append(f"{n}={v!r}")
    parts.append(f"years={getattr(swf, 'BCD_TEST_YEARS', None)!r}/{getattr(swf, 'A_TEST_YEARS', None)!r}")
    return sha_bytes("\n".join(parts).encode())


def check_params(swf, v4, expected=None):
    got, exp = params_digest(swf, v4), PARAMS_SHA if expected is None else expected
    if got != exp:
        raise PereschetError(f"sha параметров ≠ ожидаемому ({got} вместо {exp}): сетка, комиссия или период изменены")
    return got


DATA_SHA = ROOT / "docs" / "plany" / "trend" / "pereschet" / "data_sha.json"


def check_data(data_dir, expected_file=None):
    """sha файлов данных, которые код c22a4b367 читает при счёте (кроме прогнозов): только ohlcv_daily_full.parquet
    (strategies_walkforward.py/_v4.py читают данные лишь в main(), который здесь не вызывается; s5_rerun —
    только в функциях S5). Несовпадение — отказ до счёта. Возвращает {файл: sha}."""
    pinned = json.loads(Path(expected_file or DATA_SHA).read_text())
    got = {f: L.sha256(Path(data_dir) / f) for f in pinned}
    bad = [f for f in pinned if got[f] != pinned[f]]
    if bad:
        raise PereschetError(f"sha данных не совпал с {Path(expected_file or DATA_SHA).name}: {bad} (цены изменены)")
    return got


def load_daily(swf, cut=L.CUTOFF):
    d = pd.read_parquet(swf.DATA_DIR / "ohlcv_daily_full.parquet")
    d["date"] = pd.to_datetime(d["date"])
    return L.clip_date(d, "date", cut)


def _work(ticker):
    t = time.time()
    rows, _ = L.run_ticker(_G["swf"], _G["v4"], _G["daily"], _G["vpred"], ticker, _G["strats"])
    return ticker, rows, round(time.time() - t, 1)


def run_all(scripts, vpred, tickers, workers=2, years=None, log=print, strats=L.STRATS):
    """Позиции A/B/C/D всех бумаг. vpred — уже проверенный и обрезанный DataFrame. Ничего не пишет."""
    if workers > 2:
        raise PereschetError("не более 2 процессов счёта")
    swf, v4 = L.load_modules(scripts)
    check_data(swf.DATA_DIR)
    if years is not None:
        for m in (swf, v4):
            m.A_TEST_YEARS = m.BCD_TEST_YEARS = list(years)
    vpred = vpred.copy()
    vpred["date"] = pd.to_datetime(vpred["date"])
    if vpred["date"].max() > L.CUTOFF:
        raise PereschetError("прогнозы после 27.02.2026 дошли до счёта")
    _G.update(swf=swf, v4=v4, daily=load_daily(swf), vpred=vpred, strats=tuple(strats))
    old_years = L.YEARS
    L.YEARS = tuple(years) if years is not None else old_years
    try:
        out, t0 = [], time.time()
        if workers == 1:
            res = map(_work, tickers)
        else:
            import multiprocessing as mp
            pool = mp.get_context("fork").Pool(workers)
            res = pool.imap_unordered(_work, tickers)
        for tk, rows, sec in res:
            log(f"{tk} {sec}s rows={len(rows)}")
            out.append(L.to_frame(rows))
        if workers != 1:
            pool.close()
            pool.join()
    finally:
        L.YEARS = old_years
    pos = pd.concat(out, ignore_index=True)
    pos["date"] = pd.to_datetime(pos["date"])
    return _sorted(pos), {"swf": swf, "v4": v4, "wall_sec": round(time.time() - t0, 1)}


def _sorted(pos):
    return pos.sort_values(["strategy", "approach", "ticker", "date"]).reset_index(drop=True)


def load_c22a(tickers, approaches="ABCD"):
    """Позиции Л3 (c22a) с проверкой sha каждого файла по c22a_sha.json."""
    shas = json.loads(C22A_SHA.read_text())
    fr = []
    for t in tickers:
        f = C22A / f"pos_{t}.parquet"
        if L.sha256(f) != shas.get(f.name):
            raise PereschetError(f"sha {f.name} не совпал с c22a_sha.json")
        fr.append(pd.read_parquet(f))
    d = pd.concat(fr, ignore_index=True)
    d["date"] = pd.to_datetime(d["date"])
    return _sorted(L.clip_date(d[d["approach"].isin(list(approaches))], "date"))


def diff_positions(a, b):
    """Строгая сверка (без допуска): ключи и значения. Возвращает счётчики расхождений."""
    k = L.KEYS
    m = a.merge(b, on=k, how="outer", suffixes=("_a", "_b"), indicator=True)
    both = m[m["_merge"] == "both"]
    return {"only_a": int((m["_merge"] == "left_only").sum()), "only_b": int((m["_merge"] == "right_only").sum()),
            "dpos": int((both["position_a"] != both["position_b"]).sum()),
            "dret": int((both["daily_gross_return_a"] != both["daily_gross_return_b"]).sum()), "n": len(both)}


def is_identical(d):
    return d["only_a"] == d["only_b"] == d["dpos"] == d["dret"] == 0 and d["n"] > 0


def merge_a(computed, ready):
    """A берётся готовым из Л3; пересчитанный A обязан совпасть (A от прогнозов не зависит)."""
    ca, ra = computed[computed["approach"] == "A"], ready[ready["approach"] == "A"]
    d = diff_positions(ca, ra)
    if not is_identical(d):
        raise PereschetError(f"A пересчитанный ≠ готовому из c22a: {d}")
    return _sorted(pd.concat([ready[ready["approach"] == "A"], computed[computed["approach"] != "A"]], ignore_index=True))


def summary(pos):
    """Показатели Л2 (metriki_lib): Шарп без ставки (net, комиссия 0,05 %), доходность, экспозиция, просадка."""
    rows = []
    for (strat, app), _ in pos.groupby(["strategy", "approach"]):
        for name, end in ml.PERIODS.items():
            ser = ml.per_ticker(pos, strat, app, end)
            if not ser:
                continue
            ew = ml.ew_frame(ser)
            port = ew["net"].mean(axis=1).to_numpy()
            rows.append({"strategy": strat, "approach": app, "period": name, "n_tickers": len(ser), "n_days": len(port),
                         "sharpe_mean_tickers": float(np.mean([ml.sharpe_plain(ml.net_returns(x)) for x in ser.values()])),
                         "sharpe_portfolio": ml.sharpe_plain(port), "return_pct_year": float(port.mean() * ml.BPY * 100),
                         "exposure_pct": float(ew["expo"].mean(axis=1).mean() * 100),
                         "maxdd_cumsum_pct": ml.max_dd_cumsum(port) * 100})
    return pd.DataFrame(rows)


def code_shas():
    here = Path(__file__).resolve().parent
    own = {n: L.sha256(here / n) for n in ("pereschet.py", "pereschet_lib.py", "pereschet_vhod.py", "pereschet_svod.py",
                                           "perezapusk_lib.py", "metriki_lib.py", "sharpe_pech_lib.py")}
    return {"commit": COMMIT, "commit_files": CODE_SHA, "own_files": own}
