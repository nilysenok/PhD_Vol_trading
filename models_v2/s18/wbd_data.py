"""W15-BD (вариант 02 Ж-300), кадр и канал направления K2/K3 (карточка `docs/otchety/harj_struct/W15/BD/CARD.md`, разд. 2–4; отличие — `W15/BD/DIFF.md`).
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD. Колонка rv архивов K2/K3 и W9-U1n не читается; реальная RV есть только в кадре `wk_walk.load` (rck) и в синтетике сразу заменяется NaN.
- Опора F⁰ — выпущенный W9-U1n (`W9_PATH`, sha `W9_SHA`; колонки d, t_plus, F). Не меняется и не пересчитывается. S-RCK — справочно (FR).
- K2 (XGBoost), K3 (LightGBM) — колонки sigma2_k2, sigma2_k3 архива `data/fwd/models/k23.parquet` (t⁺ ≤ 2026-02-27) и продолжения `new/k23.parquet` (sha `K23`), строка d — прогноз RV_{t⁺},
  выпущен на закрытии d (бары ≤ d 18:40). Выравнивание по (d, t⁺) с rck побитно, пропусков нет — иначе отказ.
- Канал: B = √(K2·K3), c = d = ½·ln(K2/K3); K2 = B·e^{d}, K3 = B·e^{−d} (допуск 1e-10). Обмен имён — c := σ·d, σ = ±1 (точное отрицание, B и |d| сохраняются побитно).
- `flip_months(D)` — образец обмена контроля W15-BDx: σ = −1 в месяцах с нечётным (12·год + месяц), +1 в остальных (без seed; объявлено в CARD до кода).
- `states(D, c)` — прежние состояния дня i для условного ожидания c: [c_{i−1}, mean(c_{i−5}…c_{i−1}), z1, z2, z3] (лаги — строки D_M до i; z — склад K `wk-1`, состояние дня d, как у W9);
  первые 5 строк D_M — NaN (нет лага).
- Маска BD (`mask_bd`) = маска W9 (`masks["main"]`: 2022-04-29, нет z1) ∪ первые 5 строк D_M (нет лага); все — до включения или копия W9. Одна маска у всех строк BD.
API: `W9_PATH`, `W9_SHA`, `K23`, `NLAG`; `load_w9(D)`, `load_k23(D)`, `load() -> dict`, `flip_months(D)`, `states(D, c)`, `stats(D) -> DataFrame`.
Запуск: python3 -W ignore -m models_v2.s18.wbd_data --stats (только входы, без rv)"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from models_v2.s18 import wf_data as WFD
from models_v2.s18 import wk_data as WKD
from models_v2.s18 import wk_walk as WK

W9_PATH = WKD.ROOT / "data/regen/harj_struct/W9/X/W9-U1n.parquet"
W9_SHA = "4e62699af63a764038a6659007b06ba20f4f5b9a95138272fb9bc4254eb42313"
K23 = {"a": (WKD.ROOT / "data/fwd/models/k23.parquet", "61f0548e385ebeb295e19f727bab80c3d0cbbe5f36e0419dc2aeaf6857d1e20d"),
       "n": (WKD.ROOT / "data/fwd/models/new/k23.parquet", "0ff9ca293639f53830de6be6edd98c20870c28f0d095c0d5d0a2a2e818df20fa")}
ARCH_END = pd.Timestamp("2026-02-27")
NLAG, TOL_ID = 5, 1e-10


def _same_pairs(f: pd.DataFrame, D: dict) -> bool:
    return len(f) == len(D["d"]) and np.array_equal(f["d"].to_numpy("datetime64[ns]"), D["d"]) and np.array_equal(f["t_plus"].to_numpy("datetime64[ns]"), D["tp"])


def load_w9(D: dict, check: bool = True) -> np.ndarray:
    """F W9-U1n (колонки d, t_plus, F; rv не читается); отказ при чужом sha, датах ≠ rck, F ≤ 0 или не конечен."""
    if check and WFD.sha_file(W9_PATH) != W9_SHA:
        raise SystemExit("W9-U1n: sha256 ≠ зафиксированному — отказ")
    w = pd.read_parquet(W9_PATH, columns=["d", "t_plus", "F"])
    if not _same_pairs(w, D):
        raise SystemExit("W9-U1n: d, t_plus ≠ rck побитно — отказ")
    F = w["F"].to_numpy(float)
    if not (np.isfinite(F).all() and (F > 0).all()):
        raise SystemExit("W9-U1n: F не конечен или ≤ 0 — отказ (подстановок нет, Д4)")
    return F


def load_k23(D: dict, check: bool = True) -> tuple:
    """(K2, K3) на датах D: архив с t⁺ ≤ 2026-02-27 + продолжение; колонки date, t_plus, sigma2_k2, sigma2_k3 (rv не читается). Отказ: чужой sha, дубль d, пропуск, t⁺ ≠ rck, K ≤ 0."""
    parts = []
    for k, (p, sha) in K23.items():
        if check and WFD.sha_file(p) != sha:
            raise SystemExit("%s: sha256 ≠ зафиксированному — отказ" % p.name)
        f = pd.read_parquet(p, columns=["date", "t_plus", "sigma2_k2", "sigma2_k3"]).rename(columns={"date": "d"})
        f["d"], f["t_plus"] = pd.to_datetime(f["d"]), pd.to_datetime(f["t_plus"])
        parts.append(f[f["t_plus"] <= ARCH_END] if k == "a" else f)
    k = pd.concat(parts, ignore_index=True)
    if k["d"].duplicated().any():
        raise SystemExit("k23: дубль d — отказ")
    m = pd.DataFrame({"d": D["d"]}).merge(k, on="d", how="left")
    if m["sigma2_k2"].isna().any() or m["sigma2_k3"].isna().any() or not np.array_equal(m["t_plus"].to_numpy("datetime64[ns]"), D["tp"]):
        raise SystemExit("k23: пропуск K2/K3 или t⁺ ≠ rck на датах D_M — отказ")
    K2, K3 = m["sigma2_k2"].to_numpy(float), m["sigma2_k3"].to_numpy(float)
    if not (np.isfinite(K2).all() and np.isfinite(K3).all() and (K2 > 0).all() and (K3 > 0).all()):
        raise SystemExit("k23: K2 или K3 не конечны или ≤ 0 — отказ")
    return K2, K3


def channel(K2: np.ndarray, K3: np.ndarray) -> tuple:
    """(B, d): B = √(K2·K3), d = ½·ln(K2/K3); тождество K2 = B·e^{d}, K3 = B·e^{−d} с допуском 1e-10 — иначе отказ."""
    B, d = np.sqrt(K2 * K3), 0.5 * np.log(K2 / K3)
    if not (np.allclose(B * np.exp(d), K2, rtol=TOL_ID, atol=0) and np.allclose(B * np.exp(-d), K3, rtol=TOL_ID, atol=0)):
        raise SystemExit("тождество K2 = B·e^d, K3 = B·e^−d нарушено — отказ")
    return B, d


def load(check: bool = True) -> dict:
    """Кадр прохода над W9: F0 := W9-U1n, FR — S-RCK (справочно), K2, K3, B, c = d, маска BD."""
    if not WKD.OUT.exists():
        raise SystemExit("нет склада %s (W3-K) — отказ" % WKD.OUT)
    D = WK.load(check=check, st=WKD.load(WKD.OUT))
    K2, K3 = load_k23(D, check)
    B, d = channel(K2, K3)
    mb = D["masks"]["main"].copy()
    mb[:NLAG] = True
    return dict(D, F0=load_w9(D, check), FR=D["F0"], K2=K2, K3=K3, B=B, c=d, mask_bd=mb)


def flip_months(D: dict) -> np.ndarray:
    """σ ∈ {+1, −1} по месяцу d: −1, если (12·год + месяц) нечётно. Детерминировано, от данных не зависит."""
    di = pd.DatetimeIndex(D["d"])
    return np.where((12 * di.year + di.month) % 2 == 1, -1.0, 1.0)


def states(D: dict, c: np.ndarray) -> np.ndarray:
    """(n, 5): c_{i−1}, mean(c_{i−5}…c_{i−1}), z1, z2, z3 дня i. Лаги — по строкам D_M строго до i (без переноса); первые NLAG строк — NaN."""
    c, n = np.asarray(c, float), len(c)
    S = np.full((n, 5), np.nan)
    S[1:, 0] = c[:-1]
    cs = np.r_[0.0, np.cumsum(c)]
    i = np.arange(NLAG, n)
    S[NLAG:, 1] = (cs[i] - cs[i - NLAG]) / NLAG
    S[:, 2:] = D["Z"]["main"]
    S[:NLAG, :2] = np.nan
    return S


def stats(D: dict) -> pd.DataFrame:
    """Расхождение каналов без rv: по годам t⁺ и всего — n, mean d, sd d, медиана |d|, доли |d| > 0,05 и > 0,10, доля K2 > K3, медиана |K2/K3 − 1|, автокорреляция d (лаг 1)."""
    d, y = D["c"], pd.DatetimeIndex(D["tp"]).year.astype(str).to_numpy(object)
    rows = []
    for g in sorted(set(y)) + ["все"]:
        s = d if g == "все" else d[y == g]
        rows.append(dict(period=g, n=len(s), mean_d=s.mean(), sd_d=s.std(ddof=1), med_abs_d=np.median(np.abs(s)), p90_abs_d=np.quantile(np.abs(s), 0.9), share_gt_005=np.mean(np.abs(s) > 0.05),
                         share_gt_010=np.mean(np.abs(s) > 0.10), share_k2_gt_k3=np.mean(s > 0), med_ratio_dev_pct=100 * np.median(np.abs(np.exp(2 * s) - 1)), acf1=np.corrcoef(s[1:], s[:-1])[0, 1]))
    return pd.DataFrame(rows)


def main(argv) -> int:
    if "--stats" in argv:
        D = load()
        D = dict(D, rv=np.full(len(D["d"]), np.nan), x=D["x"].assign(rv=np.nan))
        print("stats: расхождение каналов K2/K3 на %d датах D_M (без rv); d = ½·ln(K2/K3)" % len(D["d"]))
        print(stats(D).to_string(index=False, float_format=lambda v: "%.4f" % v))
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
