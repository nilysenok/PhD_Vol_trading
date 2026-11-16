"""W2-H, склад сессий (карточка `docs/otchety/harj_struct/W2/H/CARD.md`, разд. «Формула», «Входы»): бары SBER M10 основной сессии на сетке 53 слотов, профиль, уровень HAR-J.
Статус: DEVELOPMENT / HISTORICAL. Цели t⁺ не читаются: бары ≤ 18:40 (`Src().bars`), дни — `daily.build_daily` (как окно M); код `wa_data`, `daily` не правится (импорт).
- y_{s,j} = 1e4·r²_{s,j} (`wa_data._grid`: (100·r)²), pr — бар есть; Σ_j y = RV_s (гейт ≤ 1e-12 отн.); m — профиль `wa_data.profile` (250 сессий < s), m_{s,j} = K_s·p̄_j / Σ p̄ дня.
- k1_s — архивный HAR-J с `target_date` = s (сделан на закрытии s−1; `x1_w3_core.SRC` k1_a ≤ ARCH_END + k1_n), NaN — нет прогноза; rvp_s = RV_{s−1} (наивный уровень, ряд W2-H1e).
- perm_{s,·} — позиция → исходный слот: присутствующие слоты дня в порядке `default_rng([0, date.toordinal()]).permutation(K)` (как W1-A1b), отсутствующие — на месте.
- s_ya — доля последнего часа Y-A (`x1_ya_feat.day_features`) — только для условия L-H.
Склад — npz + json-метаданные `{"v": "wh-1", code_sha256, bars_sha256, built_at}`; читатель отказывает при другой версии или sha кода.
API: `VERSION`, `OUT`, `SCR`; `build(bars, index_days) -> dict`; `write(path)`; `load(path=None) -> dict`; `code_sha()`.
Запуск: python3 -W ignore -m models_v2.s18.wh_data --write-scratch | --write (после регистрации) | --info"""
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
from models_v2.s16 import x1_ya_feat as YA
from models_v2.s17.fwd_src import LAST_SESSION, Src
from models_v2.s18 import rr_data as RR
from models_v2.s18 import wa_data as WD

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/regen/harj_struct/W2/H/store/wh_store.npz"     # подкаталог: оценщик берёт *.parquet верхнего уровня
SCR = Path("/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/w2/h/wh_store.npz")
VERSION, SLOTS, TOL = "wh-1", WD.SLOTS, 1e-12
ARR = ("dates", "y", "pr", "m", "K", "rv", "seg", "k1", "rvp", "perm", "s_ya", "n_flat")


def code_sha() -> str:
    return hashlib.sha256((Path(__file__).parent / "wh_data.py").read_bytes()).hexdigest()


def k1_by_target() -> pd.Series:
    a = pd.read_parquet(ROOT / XC.SRC["k1_a"], columns=["target_date", "sigma2"])
    n = pd.read_parquet(ROOT / XC.SRC["k1_n"], columns=["target_date", "sigma2"])
    h = pd.concat([a[a["target_date"] <= XC.ARCH_END], n], ignore_index=True)
    if h["target_date"].duplicated().any():
        raise SystemExit("wh: дубль target_date в K1")
    return pd.Series(h["sigma2"].to_numpy(float), index=pd.DatetimeIndex(h["target_date"]))


def build(bars: pd.DataFrame, index_days) -> dict:
    dd, _ = D.build_daily(bars, index_days)
    t = WD.bars_table(bars, dd)                     # Σ 1e4·r² = RV побитно, иначе SystemExit
    days = pd.DatetimeIndex(dd.index)
    y, pr, _ = WD._grid(t, days)
    pbar, flat = WD.profile(y, pr)
    K = dd["n_bars"].to_numpy(int)
    if not np.array_equal(pr.sum(1), K):
        raise SystemExit("wh: число присутствующих слотов ≠ n_bars")
    m = np.where(pr, K[:, None] * pbar / pbar.sum(1)[:, None], 0.0)
    rv = dd["rv"].to_numpy(float)
    rel = np.max(np.abs(y.sum(1) / rv - 1.0))
    if not rel <= TOL:
        raise SystemExit("wh: Σ y ≠ RV (%.2e)" % rel)
    perm = np.tile(np.arange(SLOTS), (len(days), 1))
    for s, d in enumerate(days):
        P = np.flatnonzero(pr[s])
        perm[s, P] = P[np.random.default_rng([0, d.toordinal()]).permutation(K[s])]
    k1 = k1_by_target().reindex(days).to_numpy(float)
    rvp = np.r_[np.nan, rv[:-1]]
    s_ya = np.array([YA.day_features(y[s], pr[s])[0] for s in range(len(days))])
    return dict(dates=days.to_numpy("datetime64[ns]"), y=y, pr=pr, m=m, K=K, rv=rv, seg=dd["seg"].to_numpy(int), k1=k1, rvp=rvp, perm=perm, s_ya=s_ya, n_flat=flat.sum(1))


def write(path: Path) -> dict:
    src = Src()
    b = src.bars("SBER", LAST_SESSION)
    st = build(b, src.index_days(LAST_SESSION))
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
        raise SystemExit("wh_store %s: версия %s / код %s ≠ %s / текущий — пересобрать" % (path, md.get("v"), md.get("code_sha256", "")[:12], VERSION))
    st = {k: z[k] for k in ARR}
    st["dates"] = pd.DatetimeIndex(st["dates"])
    st["meta"], st["path"] = md, str(path)
    return st


def info(st: dict) -> list:
    bad, x = [], XC.load()[["d", "t_plus"]]
    pos = st["dates"].get_indexer(pd.DatetimeIndex(x["d"]))
    bad += [] if (pos >= 0).all() else ["день d пары вне склада"]
    rel = float(np.max(np.abs(st["y"].sum(1) / st["rv"] - 1.0)))
    bad += [] if rel <= TOL else ["Σ y ≠ RV: %.2e" % rel]
    m, pr = st["m"], st["pr"]
    bad += [] if (m[pr] > 0).all() and np.isfinite(m).all() and (m[~pr] == 0).all() else ["профиль m не > 0 / не конечен"]
    sm = float(np.max(np.abs(m.sum(1) - st["K"])))
    bad += [] if sm <= 1e-9 else ["Σ m дня ≠ K: %.2e" % sm]
    miss = [str(d.date()) for d in pd.DatetimeIndex(x["d"])[~np.isfinite(st["k1"][pos])]]
    bad += [] if miss == ["2022-04-29"] else ["дни D_M без K1: %s (ожидается только 2022-04-29)" % miss]
    s17 = st["dates"] >= pd.Timestamp("2017-01-03")
    print("%s: сессий %d (%s…%s), с 2017-01-03 %d, без K1 с 2017 %d; Σy/RV−1 ≤ %.1e; Σm−K ≤ %.1e; баров по правилу профиля %d; v %s, код %s"
          % (st["path"], len(st["K"]), st["dates"][0].date(), st["dates"][-1].date(), int(s17.sum()), int((s17 & ~np.isfinite(st["k1"])).sum()), rel, sm,
             int(st["n_flat"].sum()), st["meta"]["v"], st["meta"]["code_sha256"][:12]))
    return bad


if __name__ == "__main__":
    if "--write-scratch" in sys.argv:
        print("записано %d сессий в %s" % (len(write(SCR)["K"]), SCR))
    elif "--write" in sys.argv:
        from models_v2.s18 import w1_reg
        w1_reg.require("H", "W2-H1")
        print("записано %d сессий в %s" % (len(write(OUT)["K"]), OUT))
    elif "--info" in sys.argv:
        b = info(load())
        print("--info: %s" % ("ok" if not b else "FAIL " + "; ".join(b)))
        sys.exit(1 if b else 0)
    else:
        raise SystemExit("укажите --write-scratch, --write или --info")
