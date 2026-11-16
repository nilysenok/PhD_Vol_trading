"""W3-K, склад внутридневного состояния (карточка `docs/otchety/harj_struct/W3/K/CARD.md`, разд. «Формула», «Входы»): по сессиям SBER M10 — три признака состояния дня s на 18:40.
Статус: DEVELOPMENT / HISTORICAL. Цели t⁺ не читаются: бары ≤ 18:40 (`Src().bars`), дни — `daily.build_daily`; сетка, профиль и тождество Σ y = RV — `wa_data` (импорт без правки).
- y_{s,j} = 1e4·r²_{s,j} (53 слота 10:00…18:40), pr — бар есть, RV_s = Σ_j y (≤ 1e-12 отн.); профиль m_{s,j} = K_s·p̄_j / Σ p̄ дня (`wa_data.profile`: 250 сессий < s), w_{s,j} = m_{s,j}/K_s (Σ w = 1).
- k1_s — архивный HAR-J с `target_date` = s (сделан на закрытии s−1), NaN — нет прогноза; rvp_s = RV предыдущей сессии склада (наивный уровень, ряд W3-K1c).
- z1 = ln(RV_s / k1_s) — неожиданность дня относительно HAR-J; z1n = ln(RV_s / rvp_s) — то же относительно наивного уровня (K1c).
- z2 = ln(Σ_j (y_j/RV)² / Σ_j w_j²) — концентрация дисперсии дня против профиля (≈ RQ/RV², шум измерения состояния).
- z3 = ln((s_L + 0,01·w_L) / (1,01·w_L)), s_L = Σ_{j∈L} y_j/RV, w_L = Σ_{j∈L} w_j, L = слоты 47…52 (последний час 17:50…18:40); w_L = 0 — NaN.
Склад — npz + json `{"v": "wk-1", code_sha256, bars_sha256, built_at}`; читатель отказывает при другой версии или sha кода.
API: `VERSION`, `OUT`, `SCR`, `ZCOLS`; `build(bars, index_days) -> dict`; `write(path, cut=None)`; `load(path=None) -> dict`; `code_sha()`; `info(st) -> list`.
Запуск: python3 -W ignore -m models_v2.s18.wk_data --write-scratch | --write (после регистрации) | --info"""
from __future__ import annotations

import datetime
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2 import daily as D
from models_v2.s16 import x1_w3_core as XC
from models_v2.s17.fwd_src import LAST_SESSION, Src
from models_v2.s18 import rr_data as RR
from models_v2.s18 import wa_data as WA

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/regen/harj_struct/W3/K/store/wk_store.npz"      # подкаталог: оценщик берёт *.parquet верхнего уровня
SCR = Path("/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/w3/k/wk_store.npz")
VERSION, SLOTS, TOL = "wk-1", WA.SLOTS, 1e-12
LAST, EPS_L = np.arange(47, 53), 0.01
ZCOLS = ("z1", "z2", "z3")
ARR = ("dates", "rv", "K", "k1", "rvp", "z1", "z1n", "z2", "z3", "n_flat")
CODE = ("models_v2/s18/wk_data.py", "models_v2/s18/wa_data.py", "models_v2/s16/x1_yb_feat.py", "models_v2/daily.py")


def code_sha() -> str:
    h = hashlib.sha256()
    for p in CODE:
        h.update((ROOT / p).read_bytes())
    return h.hexdigest()


def k1_by_target() -> pd.Series:
    a = pd.read_parquet(ROOT / XC.SRC["k1_a"], columns=["target_date", "sigma2"])
    n = pd.read_parquet(ROOT / XC.SRC["k1_n"], columns=["target_date", "sigma2"])
    h = pd.concat([a[a["target_date"] <= XC.ARCH_END], n], ignore_index=True)
    if h["target_date"].duplicated().any():
        raise SystemExit("wk: дубль target_date в K1")
    return pd.Series(h["sigma2"].to_numpy(float), index=pd.DatetimeIndex(h["target_date"]))


def features(y: np.ndarray, pr: np.ndarray, m: np.ndarray, K: np.ndarray) -> tuple:
    """(S, 53) -> (z2, z3): концентрация и последний час против профиля; только бары своей сессии и профиль прошлых."""
    rv = y.sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        sh = np.where(pr, y / rv[:, None], 0.0)
        w = np.where(pr, m / K[:, None], 0.0)
        z2 = np.log((sh ** 2).sum(1) / (w ** 2).sum(1))
        sL, wL = sh[:, LAST].sum(1), w[:, LAST].sum(1)
        z3 = np.where(wL > 0, np.log((sL + EPS_L * wL) / ((1.0 + EPS_L) * wL)), np.nan)
    return np.where(rv > 0, z2, np.nan), np.where(rv > 0, z3, np.nan)


def build(bars: pd.DataFrame, index_days) -> dict:
    dd, _ = D.build_daily(bars, index_days)
    t = WA.bars_table(bars, dd)                     # Σ 1e4·r² = RV побитно, иначе SystemExit
    days = pd.DatetimeIndex(dd.index)
    y, pr, _ = WA._grid(t, days)
    pbar, flat = WA.profile(y, pr)
    K = dd["n_bars"].to_numpy(int)
    if not np.array_equal(pr.sum(1), K):
        raise SystemExit("wk: число присутствующих слотов ≠ n_bars")
    m = np.where(pr, K[:, None] * pbar / pbar.sum(1)[:, None], 0.0)
    rv = dd["rv"].to_numpy(float)
    rel = np.max(np.abs(y.sum(1) / rv - 1.0))
    if not rel <= TOL:
        raise SystemExit("wk: Σ y ≠ RV (%.2e)" % rel)
    k1 = k1_by_target().reindex(days).to_numpy(float)
    rvp = np.r_[np.nan, rv[:-1]]
    with np.errstate(divide="ignore", invalid="ignore"):
        z1, z1n = np.log(rv / k1), np.log(rv / rvp)
    z2, z3 = features(y, pr, m, K)
    fin = lambda a: np.where(np.isfinite(a), a, np.nan)  # noqa: E731
    return dict(dates=days.to_numpy("datetime64[ns]"), rv=rv, K=K, k1=k1, rvp=rvp, z1=fin(z1), z1n=fin(z1n), z2=fin(z2), z3=fin(z3), n_flat=flat.sum(1))


def build_cut(cut=LAST_SESSION) -> tuple:
    src = Src()
    b = src.bars("SBER", cut)
    return build(b, src.index_days(cut)), b


def write(path: Path) -> dict:
    st, b = build_cut()
    md = dict(v=VERSION, code_sha256=code_sha(), bars_sha256=RR.bars_sha(b), built_at=datetime.datetime.now().isoformat(timespec="seconds"))
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise SystemExit("%s существует — перезапись отказана (новая версия — новый файл)" % path)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, meta=np.array(json.dumps(md)), **st)
    tmp.replace(path)
    return st


def load(path: Path | None = None) -> dict:
    path = path or (OUT if OUT.exists() else SCR)
    z = np.load(path, allow_pickle=False)
    md = json.loads(str(z["meta"]))
    if md.get("v") != VERSION or md.get("code_sha256") != code_sha():
        raise SystemExit("wk_store %s: версия %s / код %s ≠ %s / текущий — пересобрать" % (path, md.get("v"), md.get("code_sha256", "")[:12], VERSION))
    st = {k: z[k] for k in ARR}
    st["dates"] = pd.DatetimeIndex(st["dates"])
    st["meta"], st["path"] = md, str(path)
    return st


def info(st: dict) -> list:
    bad, x = [], XC.load()[["d", "t_plus"]]
    pos = st["dates"].get_indexer(pd.DatetimeIndex(x["d"]))
    bad += [] if (pos >= 0).all() else ["день d пары вне склада"]
    Z = np.column_stack([st[c] for c in ZCOLS])[pos]
    miss = [str(d.date()) for d in pd.DatetimeIndex(x["d"])[~np.isfinite(Z).all(1)]]
    bad += [] if miss == ["2022-04-29"] else ["дни D_M без z: %s (ожидается только 2022-04-29 — нет K1)" % miss]
    nn = ~np.isfinite(st["z1n"][pos])
    bad += [] if not nn.any() else ["дни D_M без z1n: %d" % nn.sum()]
    s17 = st["dates"] >= pd.Timestamp("2017-01-03")
    print("%s: сессий %d (%s…%s), с 2017-01-03 %d; сессий с 2017 без z1 %d, без z2 %d, без z3 %d; баров по правилу профиля %d; v %s, код %s"
          % (st["path"], len(st["K"]), st["dates"][0].date(), st["dates"][-1].date(), int(s17.sum()), int((s17 & ~np.isfinite(st["z1"])).sum()),
             int((s17 & ~np.isfinite(st["z2"])).sum()), int((s17 & ~np.isfinite(st["z3"])).sum()), int(st["n_flat"].sum()), st["meta"]["v"], st["meta"]["code_sha256"][:12]))
    ok = np.isfinite(Z).all(1)
    q = np.percentile(Z[ok], [1, 50, 99], axis=0)
    print("z на днях D_M (вне маски %d из %d): P1 / P50 / P99 по z1, z2, z3: %s" % (ok.sum(), len(ok), np.round(q.T, 3).tolist()))
    return bad


if __name__ == "__main__":
    if "--write-scratch" in sys.argv:
        print("записано %d сессий в %s" % (len(write(SCR)["K"]), SCR))
    elif "--write" in sys.argv:
        from models_v2.s18 import w1_reg
        w1_reg.require("K", "W3-K1")
        print("записано %d сессий в %s" % (len(write(OUT)["K"]), OUT))
    elif "--info" in sys.argv:
        b = info(load())
        print("--info: %s" % ("ok" if not b else "FAIL " + "; ".join(b)))
        sys.exit(1 if b else 0)
    else:
        raise SystemExit("укажите --write-scratch, --write или --info")
