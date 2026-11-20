"""DRe, лист E4a, контракт К5 (`"v": "dre2-frame-1"`): кадр окна M для звеньев Z8–Z12 с продлением вперёд. Статус: DEVELOPMENT; цены новых дат не читаются.

`frame_m(nodes, stub=1.0, arch_end_d=None) -> (x, issue)` — копия `x1_w3_core.load` (причина: там зашиты пути файлов и длина окна), принимающая кадры аргументом.
- `nodes.x1`, `nodes.k1`, `nodes.k23` — полные ряды в схемах сохранённых файлов (`x1.parquet`, `k1.parquet`, `k23.parquet`); строки выпуска несут rv = NaN.
- Строки с d <= `arch_end_d` (по умолчанию — последняя d сохранённых файлов) берутся из тех же файлов, что `x1_w3_core.SRC` (R-ARX); строки с d > `arch_end_d` — из nodes.
- Строка выпуска (не более одной, последняя; rv x1 = NaN) получает rv := stub (заглушка Д4); `issue` — её позиция, None — строки выпуска нет.
- Проверки как у `load`: дубли d / t⁺, K1–K3 на всех строках, совпадение t⁺, RV (кроме строки выпуска), M = √(K2·K3).
`arch_nodes()` — nodes из сохранённых файлов (для приёмки: `frame_m(arch_nodes())` = `x1_w3_core.load()` побитно).
Запуск: `python3 -W ignore -m models_v2.s19.dre2_frame --check-arx` (только чтение)."""
from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

from models_v2.s16 import x1_w3_core as C

V = "dre2-frame-1"
RAW = {"x1": ("x1_a", "x1_n", None), "k23": ("k23_a", "k23_n", {"date": "d"}), "k1": ("k1_a", "k1_n", {"target_date": "t_plus"})}


def arch_nodes() -> SimpleNamespace:
    """Сохранённые ряды целиком (схемы файлов, без переименований)."""
    r = lambda k: pd.read_parquet(C.ROOT / C.SRC[k])
    return SimpleNamespace(x1=pd.concat([r("x1_a"), r("x1_n")], ignore_index=True), k23=pd.concat([r("k23_a"), r("k23_n")], ignore_index=True),
                           k1=pd.concat([r("k1_a"), r("k1_n")], ignore_index=True), t_plus_exp=None)


def _conv(df: pd.DataFrame, ren=None) -> pd.DataFrame:
    df = df.rename(columns=ren) if ren else df.copy()
    df["d"], df["t_plus"] = pd.to_datetime(df["d"]), pd.to_datetime(df["t_plus"])
    return df


def _saved() -> tuple:
    """(x1, k23, k1) сохранённых файлов с теми же отборами, что в `x1_w3_core.load` (k: t⁺ <= ARCH_END для архивной части)."""
    x1 = pd.concat([C._rd(C.SRC["x1_a"]), C._rd(C.SRC["x1_n"])], ignore_index=True)
    ka, kn = C._rd(C.SRC["k23_a"], {"date": "d"}), C._rd(C.SRC["k23_n"], {"date": "d"})
    ha, hn = C._rd(C.SRC["k1_a"], {"target_date": "t_plus"}), C._rd(C.SRC["k1_n"], {"target_date": "t_plus"})
    return (x1, pd.concat([ka[ka["t_plus"] <= C.ARCH_END], kn], ignore_index=True), pd.concat([ha[ha["t_plus"] <= C.ARCH_END], hn], ignore_index=True))


def _join(saved: pd.DataFrame, new: pd.DataFrame, end) -> pd.DataFrame:
    """d <= end — сохранённые строки; d > end — строки nodes (общие столбцы файла сохранены; dtype как у файлов)."""
    out = pd.concat([saved[saved["d"] <= end], new[new["d"] > end][list(saved.columns)]], ignore_index=True)
    out["d"], out["t_plus"] = out["d"].astype(saved["d"].dtype), out["t_plus"].astype(saved["t_plus"].dtype)
    return out


def frame_m(nodes, stub: float = 1.0, arch_end_d=None) -> tuple:
    if not (np.isfinite(stub) and stub > 0):
        raise SystemExit("frame_m: заглушка rv должна быть конечной и > 0")
    sx, sk, sh = _saved()
    end = sx["d"].max() if arch_end_d is None else pd.Timestamp(arch_end_d)
    x = _join(sx, _conv(nodes.x1), end).sort_values("d").reset_index(drop=True)
    k, h = _join(sk, _conv(nodes.k23, RAW["k23"][2]), end), _join(sh, _conv(nodes.k1, RAW["k1"][2]), end)
    if x["d"].duplicated().any() or x["t_plus"].duplicated().any():
        raise SystemExit("x1: дубль d или t⁺")
    if k["d"].duplicated().any() or h["d"].duplicated().any():
        raise SystemExit("K: дубль d")
    iss = x["rv"].isna().to_numpy()
    if iss.sum() > 1 or (iss.any() and not iss[-1]):
        raise SystemExit("кадр: строка выпуска (rv = NaN) должна быть одна и последняя")
    x = x.merge(k[["d", "t_plus", "rv", "sigma2_k2", "sigma2_k3"]].rename(columns={"t_plus": "tp_k", "rv": "rv_k", "sigma2_k2": "K2", "sigma2_k3": "K3"}), on="d", how="left")
    x = x.merge(h[["d", "t_plus", "rv", "sigma2"]].rename(columns={"t_plus": "tp_h", "rv": "rv_h", "sigma2": "K1"}), on="d", how="left")
    for c in ("K1", "K2", "K3"):
        if x[c].isna().any():
            raise SystemExit("нет %s на %d датах" % (c, x[c].isna().sum()))
    if not ((x["tp_k"] == x["t_plus"]).all() and (x["tp_h"] == x["t_plus"]).all()):
        raise SystemExit("t⁺ расходится")
    for c in ("rv_k", "rv_h"):
        if not np.allclose(x.loc[~iss, c], x.loc[~iss, "rv"], rtol=1e-12, atol=0):
            raise SystemExit("RV расходится (%s)" % c)
    if not np.allclose(np.sqrt(x["K2"] * x["K3"]), x["M"], rtol=1e-10, atol=0):
        raise SystemExit("M ≠ √(K2·K3)")
    x["per"] = C.period(x["t_plus"])
    x = x.drop(columns=["tp_k", "tp_h", "rv_k", "rv_h"])
    x.loc[iss, "rv"] = float(stub)
    return x, (len(x) - 1 if iss.any() else None)


def check_arx() -> list:
    """ARX1: frame_m на сохранённых рядах = load() побитно; новые строки из nodes (arch_end_d = 2026-06-30) дают тот же кадр. Только чтение."""
    ref, bad, nd = C.load(), [], arch_nodes()
    for end in (None, "2026-06-30"):
        x, issue = frame_m(nd, arch_end_d=end)
        try:
            pd.testing.assert_frame_equal(x, ref, check_exact=True)
        except AssertionError as e:
            bad.append("frame_m(arch_end_d=%s) ≠ load(): %s" % (end, str(e).splitlines()[0]))
        bad += [] if issue is None else ["issue ≠ None без строки выпуска"]
    return bad


if __name__ == "__main__":
    if "--check-arx" not in sys.argv:
        sys.exit("укажите --check-arx")
    b = check_arx()
    print("dre2_frame --check-arx: %s" % ("ok" if not b else "FAIL " + "; ".join(b)))
    sys.exit(1 if b else 0)
