"""W4-O (Ж-279; карточка `docs/otchety/harj_struct/W4/O/CARD.md`): входы пары A/K — только сохранённые ряды и склады, только чтение.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD.
Каналы: A = W1-A1 (`W1/A/W1-A1.parquet`), K = W3-K1 (`W3/K/W3-K1.parquet`); оба — прогнозы вне выборки, не пересчитываются. h = ln(F_K / F_A).
Входы веса α (п. 6 блока, фиксированы карточкой; значения — как выпущены в день d строки, исторические признаки не пересчитываются более поздними параметрами, п. 8):
- x1 = h_d — расхождение A/K;
- x2 = y^A_d = L^dyn − L^G дня d от θ^{год(d)} (`wa_data.y_of(…, "dyn", год d)`) — доступное состояние фильтра A (тот же признак, что входит в C у A до стандартизации);
- x3 = ln σ̂_K,d = x̃_dᵀŝ_D — логарифм предсказанного масштаба ε | x у K в месяце D строки (параметры s = p4…p7 сохранённого ряда K и стандартизация K по его T);
  восстановление проверяется побитовым по смыслу совпадением ln A K (≤ 1e-12 абс.) на всех активных строках без маски; иначе отказ. Это характеристика распределения, а не неуверенность в параметрах.
Контроль с нарушенным временным соответствием: Xc_i = X_{i−252} (строки D_M, сдвиг назад без переноса; i < 252 — NaN). Будущее не переносится в прошлое.
Реальная RV здесь не читается (`load` без колонки rv); RV — только `wo_walk.load_rv` после регистрации.
API: `SHA`, `SHIFT`, `load(check=True) -> dict(d, tp, fa, fk, h, X, Xc, ok, okc, ls_k, y_a)`; `sigma_k(fk_frame, st) -> (ls, maxerr, n)`; `y_state(dates, wa_df) -> ndarray`; `sha_file(p)`.
Запуск: python3 -W ignore -m models_v2.s18.wo_data --info (только число строк и доли конечных входов, без значений h)"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.s16 import x1_ya_walk as YA
from models_v2.s18 import wa_data as WAD
from models_v2.s18 import wk_data as WKD
from models_v2.s18 import wk_model as WKM

ROOT = Path(__file__).resolve().parents[2]
H = ROOT / "data/regen/harj_struct"
PA, PK = H / "W1/A/W1-A1.parquet", H / "W3/K/W3-K1.parquet"
PWA, PWK = H / "W1/A/state/wa_state.parquet", H / "W3/K/store/wk_store.npz"
SHA = {PA: "6dc5a72b6c9ac0bd64b507dcdfdd1e1f51100ba8c383139ace6bf8e6b5a82c65", PK: "41941b326ec1173935eb1bd0490eb822a42099039c74ae7e4330202b92343ec1",
       PWA: "d2f65272faab975b2ef81b86c7c58cb080c65b74dfb2dc66d9c9b21e6bbb3704", PWK: "d377b46b168f986cecde321e186ef94622db3cb7119840621d7e678f1b5e9ae3"}
T_SHA = "09e01f40b0b7cad96605f3df411ccba151c7ecdaceac78b8b15114ea9523b5ca"
N_D, SHIFT, TOL_K = 2198, 252, 1e-12
KCOLS = ["d", "t_plus", "F", "lnA", "active", "masked", "refit", "n_pool", "n_train", "k"] + ["p%d" % i for i in range(8)]


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _tsha(tp) -> str:
    return hashlib.sha256(("\n".join(pd.DatetimeIndex(tp).strftime("%Y-%m-%d")) + "\n").encode()).hexdigest()


def y_state(dates, wa_df: pd.DataFrame) -> np.ndarray:
    """y^A дня d от θ^{год d}: значение, выпущенное фильтром A в день d (п. 8: не пересчитывается θ более поздних лет)."""
    d = pd.DatetimeIndex(dates)
    pos = pd.DatetimeIndex(wa_df["date"]).get_indexer(d)
    if (pos < 0).any():
        raise SystemExit("wa_state: нет сессии для %d дат d — отказ" % int((pos < 0).sum()))
    out = np.full(len(d), np.nan)
    for Y in np.unique(d.year):
        m = d.year == Y
        out[m] = WAD.y_of(wa_df, "dyn", int(Y))[pos[m]]
    return out


def sigma_k(k: pd.DataFrame, st: dict) -> tuple:
    """ln σ̂_K по строкам из сохранённых параметров K и его стандартизации; -> (ls, max |ln A_rec − ln A|, число сверенных строк). Отказ при несовпадении."""
    d, tp = pd.DatetimeIndex(k["d"]), np.asarray(k["t_plus"], "datetime64[ns]")
    pos = st["dates"].get_indexer(d)
    if (pos < 0).any():
        raise SystemExit("wk_store: нет сессии для дат d — отказ")
    Z = np.column_stack([st[c] for c in WKD.ZCOLS])[pos]
    mask = ~np.isfinite(Z).all(1)
    if not np.array_equal(mask, k["masked"].to_numpy(bool)):
        raise SystemExit("маска K ≠ строкам без z склада — отказ")
    ls, err, n = np.full(len(k), np.nan), 0.0, 0
    act = k["active"].to_numpy(bool)
    for a, b in zip(YA.month_starts(d), YA.month_starts(d)[1:] + [len(k)]):
        if not act[a]:
            continue
        P = YA.closed_pool(tp, d.to_numpy("datetime64[ns]"), d[a])
        T = P[~mask[P]]
        if len(P) != int(k["n_pool"].iloc[a]) or len(T) != int(k["n_train"].iloc[a]):
            raise SystemExit("K: пул месяца %s не восстановлен (n_pool / n_train) — отказ" % d[a].date())
        R = np.arange(a, b)
        R = R[~mask[R]]
        XT, XR = WKM.std(Z[T], Z[R])
        p = k[["p%d" % i for i in range(8)]].iloc[a].to_numpy(float)
        bb, s = p[:4], p[4:]
        hT, hR = XT @ bb + 0.5 * np.exp(2.0 * (XT @ s)), XR @ bb + 0.5 * np.exp(2.0 * (XR @ s))
        rec = float(k["k"].iloc[a]) + np.clip(hR, hT.min(), hT.max())
        e = float(np.max(np.abs(rec - k["lnA"].to_numpy(float)[R]))) if len(R) else 0.0
        err, n = max(err, e), n + len(R)
        ls[R] = XR @ s
    if not err <= TOL_K:
        raise SystemExit("K: ln A по восстановленным параметрам ≠ сохранённому (max %.3g > %.0e) — отказ" % (err, TOL_K))
    return ls, err, n


def shift_back(X: np.ndarray, k: int = SHIFT) -> np.ndarray:
    """X_{i−k} без переноса (не `np.roll`): первые k строк — NaN."""
    out = np.full_like(X, np.nan)
    out[k:] = X[:-k]
    return out


def load(check: bool = True) -> dict:
    if check:
        bad = [p.name for p, s in SHA.items() if sha_file(p) != s]
        if bad:
            raise SystemExit("sha256 входов ≠ карточке: %s — отказ" % bad)
    a = pd.read_parquet(PA, columns=["d", "t_plus", "F"])
    k = pd.read_parquet(PK, columns=KCOLS)
    if len(a) != N_D or not (a["d"].equals(k["d"]) and a["t_plus"].equals(k["t_plus"])) or _tsha(a["t_plus"]) != T_SHA:
        raise SystemExit("A / K: даты расходятся, не 2198 строк или sha t⁺ ≠ пакету — отказ")
    fa, fk = a["F"].to_numpy(float), k["F"].to_numpy(float)
    if not (np.isfinite(fa).all() and np.isfinite(fk).all() and (fa > 0).all() and (fk > 0).all()):
        raise SystemExit("F_A или F_K не конечен или ≤ 0 — отказ")
    wa, _ = WAD.load(PWA)
    st = WKD.load(PWK)
    ls, err, n = sigma_k(k, st)
    h = np.log(fk) - np.log(fa)
    y = y_state(a["d"], wa)
    X = np.column_stack([h, y, ls])
    Xc = shift_back(X)
    return dict(d=pd.DatetimeIndex(a["d"]), tp=a["t_plus"].to_numpy("datetime64[ns]"), fa=fa, fk=fk, h=h, X=X, Xc=Xc, ok=np.isfinite(X).all(1),
                okc=np.isfinite(Xc).all(1), ls_k=ls, y_a=y, k_err=err, k_rows=n)


if __name__ == "__main__":
    if "--info" in sys.argv:
        D = load()
        print("строк %d; конечные входы X: %d, Xc: %d; ln σ̂_K восстановлен на %d строках, max |Δ ln A| = %.2e" % (len(D["h"]), int(D["ok"].sum()), int(D["okc"].sum()), D["k_rows"], D["k_err"]))
    else:
        print(__doc__)
