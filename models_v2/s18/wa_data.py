"""W1-A, склад состояний (карточка `docs/otchety/harj_struct/W1/A/CARD.md`, разд. «Формула», «Обучение», «Ряды»): по сессиям SBER — L^dyn, L^stat, L^perm от θ^Y каждого года Y и L^G.
Статус: DEVELOPMENT / HISTORICAL. Цели t⁺ не читаются: только бары SBER M10 ≤ 18:40 (`Src().bars`), дни — `daily.build_daily` (как окно M).
- r_k = `daily.intraday_returns` основной сессии (float64), a_k = 1e4·r²_k / m_k; тождество Σ_k 1e4·r²_k = RV_s побитно (тем же порядком операций, что `build_daily`).
- Профиль p̄_j — среднее r²_j/RV по ≤ 250 прошлым сессиям < s, где слот j есть (`x1_yb_feat.slot_roll`, lag 1, как Y4); слот с < 20 прошлыми наблюдениями (или p̄ ≤ 0) — p̄ := среднее p̄ годных присутствующих слотов дня (нет годных — все 1); число баров по правилу — `n_flat`. m_k = K_s·p̄_k / Σ p̄ дня.
- Сброс состояния: первая сессия склада и первая сессия после остановки 2022 (`seg`). θ^Y = `wa_filt.fit` по сессиям < 01.01.Y, правдоподобие с сессии `WARM`.
- perm: бары каждой сессии в порядке `default_rng([0, date.toordinal()]).permutation(K)` (r и m вместе), θ^Y_perm — ML на переставленных барах.
- s_ya — доля последнего часа Y-A (`x1_ya_feat.day_features`, сетка 53 слота, r в %) — только для условия L-A.
Склад: parquet, версия "wa-1" в метаданных (`v`, `code_sha256`, `bars_sha256`, `theta`, `fit`, `built_at`); читатель отказывает при другой версии или sha кода.
API: `YEARS`; `bars_table(bars, dd)`; `prepare(bars, index_days) -> dict`; `build(prep, years=YEARS) -> (DataFrame, meta)`; `write(path)`; `load(path) -> (DataFrame, meta)`; `y_of(df, kind, Y)` (L^kind_Y − L^G).
Запуск: python3 -W ignore -m models_v2.s18.wa_data --write-scratch | --write (после регистрации) | --info"""
from __future__ import annotations

import datetime
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from models_v2 import daily as D
from models_v2.s16 import x1_ya_feat as YA
from models_v2.s16 import x1_yb_feat as YB
from models_v2.s17.fwd_src import LAST_SESSION, Src
from models_v2.s18 import rr_data as RR
from models_v2.s18 import wa_filt as WF

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/regen/harj_struct/W1/A/state/wa_state.parquet"   # подкаталог: оценщик берёт *.parquet верхнего уровня как ряды
SCR = Path("/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/w1/a/wa_state.parquet")
VERSION, YEARS, KINDS = "wa-1", tuple(range(2018, 2027)), ("dyn", "stat", "perm")
SLOTS, PROF_WIN, MIN_OBS, T0 = 53, 250, 20, 600


def code_sha() -> str:
    h = hashlib.sha256()
    for n in ("wa_filt", "wa_data"):
        h.update((Path(__file__).parent / (n + ".py")).read_bytes())
    return h.hexdigest()


def bars_table(bars: pd.DataFrame, dd: pd.DataFrame) -> pd.DataFrame:
    """Бары основной сессии дней dd -> date, slot, r (float64); проверка Σ 1e4·r² = RV побитно."""
    m = D.main_session(bars).sort_values("begin").reset_index(drop=True)
    m = m[m["begin"].dt.normalize().isin(dd.index)].reset_index(drop=True)
    r = D.intraday_returns(m)
    mins = (m["begin"].dt.hour * 60 + m["begin"].dt.minute).to_numpy()
    rv = (r["r"] ** 2).groupby(r["date"]).sum() * D.SCALE
    if not np.array_equal(rv.reindex(dd.index).to_numpy(float), dd["rv"].to_numpy(float)):
        raise SystemExit("wa: Σ 1e4·r² ≠ RV build_daily (побитно)")
    if not ((mins - T0) % 10 == 0).all() or (mins < T0).any() or ((mins - T0) // 10 >= SLOTS).any():
        raise SystemExit("wa: бар вне сетки слотов 10:00…18:40")
    return pd.DataFrame({"date": r["date"].to_numpy(), "slot": (mins - T0) // 10, "r": r["r"].to_numpy(float)})


def _grid(t: pd.DataFrame, days: pd.DatetimeIndex) -> tuple:
    i = days.get_indexer(pd.DatetimeIndex(t["date"]))
    r2, pr = np.zeros((len(days), SLOTS)), np.zeros((len(days), SLOTS), bool)
    if (i < 0).any():
        raise SystemExit("wa: бар вне дней build_daily")
    r2[i, t["slot"]], pr[i, t["slot"]] = (100.0 * t["r"].to_numpy()) ** 2, True
    if pr.sum() != len(t):
        raise SystemExit("wa: два бара в одном слоте дня")
    return r2, pr, i


def profile(r2: np.ndarray, pr: np.ndarray) -> tuple:
    """-> (p̄ (S, 53) с правилом малой истории, флаг правила (S, 53))."""
    rv = r2.sum(1)
    share = np.where(pr, r2 / rv[:, None], 0.0)
    pbar = YB.slot_roll(share, pr, PROF_WIN, np.mean, 1)
    cnt = YB.slot_roll(np.ones_like(share), pr, PROF_WIN, len, 1)
    good = pr & np.isfinite(pbar) & (np.nan_to_num(cnt) >= MIN_OBS) & (np.nan_to_num(pbar) > 0.0)
    out, flat = np.ones_like(share), pr & ~good
    for s in range(len(rv)):
        g = good[s]
        if g.any():
            out[s] = np.where(g, pbar[s], pbar[s][g].mean())
    return np.where(pr, out, 0.0), flat


def prepare(bars: pd.DataFrame, index_days) -> dict:
    dd, _ = D.build_daily(bars, index_days)
    t = bars_table(bars, dd)
    days = pd.DatetimeIndex(dd.index)
    r2, pr, i = _grid(t, days)
    pbar, flat = profile(r2, pr)
    sl = t["slot"].to_numpy()
    K = dd["n_bars"].to_numpy(int)
    m = K[i] * pbar[i, sl] / (pbar.sum(1))[i]
    a = 1e4 * t["r"].to_numpy() ** 2 / m
    start = np.concatenate([[0], np.cumsum(K)]).astype(np.int64)
    if not (np.diff(i) >= 0).all() or start[-1] != len(t):
        raise SystemExit("wa: бары не упорядочены по сессиям")
    seg = dd["seg"].to_numpy(int)
    reset = np.r_[True, seg[1:] != seg[:-1]]
    pa_, pm = a.copy(), m.copy()
    for s, d in enumerate(days):
        p = np.random.default_rng([0, d.toordinal()]).permutation(K[s])
        pa_[start[s]:start[s + 1]], pm[start[s]:start[s + 1]] = a[start[s]:start[s + 1]][p], m[start[s]:start[s + 1]][p]
    s_ya = np.array([YA.day_features(r2[s], pr[s])[0] for s in range(len(days))])
    return dict(days=days, seg=seg, K=K, rv=dd["rv"].to_numpy(float), a=a, lm=np.log(m), pa=pa_, plm=np.log(pm), start=start, reset=reset,
                n_flat=flat.sum(1), s_ya=s_ya)


def build(prep: dict, years=YEARS) -> tuple:
    p, days = prep, prep["days"]
    df = pd.DataFrame({"date": days.to_numpy("datetime64[ns]"), "seg": p["seg"], "n_bars": p["K"], "rv": p["rv"], "LG": np.log(p["rv"] / p["K"]), "n_flat": p["n_flat"], "s_ya": p["s_ya"]})
    theta, info = {}, {}
    for Y in years:
        s_end = int((days < pd.Timestamp(Y, 1, 1)).sum())
        td, fd = WF.fit(p["a"], p["lm"], p["start"], p["reset"], s_end)
        tp, fp = WF.fit(p["pa"], p["plm"], p["start"], p["reset"], s_end)
        df["dyn_%d" % Y] = WF.filt(td, p["a"], p["lm"], p["start"], p["reset"])[1]
        df["perm_%d" % Y] = WF.filt(tp, p["pa"], p["plm"], p["start"], p["reset"])[1]
        df["stat_%d" % Y] = WF.static_root(p["a"], p["start"], td[3])
        theta[Y], info[Y] = dict(dyn=td.tolist(), perm=tp.tolist(), s_end=s_end), dict(dyn=fd, perm=fp)
        print("θ^%d dyn %s | perm %s (сессий %d)" % (Y, np.round(td, 4).tolist(), np.round(tp, 4).tolist(), s_end), flush=True)
    return df, dict(theta=theta, fit=info)


def write(path: Path) -> pd.DataFrame:
    src = Src()
    b = src.bars("SBER", LAST_SESSION)
    df, meta = build(prepare(b, src.index_days(LAST_SESSION)))
    md = {"v": VERSION, "code_sha256": code_sha(), "bars_sha256": RR.bars_sha(b), "theta": json.dumps(meta["theta"]), "fit": json.dumps(meta["fit"]),
          "built_at": datetime.datetime.now().isoformat(timespec="seconds")}
    tab = pa.Table.from_pandas(df, preserve_index=False)
    tab = tab.replace_schema_metadata({**(tab.schema.metadata or {}), **{k.encode(): v.encode() for k, v in md.items()}})
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise SystemExit("%s существует — перезапись отказана (новая версия — новый файл)" % path)
    tmp = path.with_suffix(".parquet.tmp")
    pq.write_table(tab, tmp)
    tmp.replace(path)
    return df


def read_meta(path: Path) -> dict:
    return {k.decode(): v.decode() for k, v in (pq.read_metadata(path).metadata or {}).items() if k != b"pandas"}


def load(path: Path | None = None) -> tuple:
    path = path or (OUT if OUT.exists() else SCR)
    md = read_meta(path)
    if md.get("v") != VERSION or md.get("code_sha256") != code_sha():
        raise SystemExit("wa_state %s: версия %s / код %s ≠ %s / текущий — пересобрать" % (path, md.get("v"), md.get("code_sha256", "")[:12], VERSION))
    return pd.read_parquet(path), dict(md, theta=json.loads(md["theta"]), fit=json.loads(md["fit"]), path=str(path))


def y_of(df: pd.DataFrame, kind: str, Y: int) -> np.ndarray:
    if kind not in KINDS:
        raise ValueError(kind)
    return df["%s_%d" % (kind, Y)].to_numpy(float) - df["LG"].to_numpy(float)


if __name__ == "__main__":
    if "--write-scratch" in sys.argv:
        print("записано %d сессий в %s" % (len(write(SCR)), SCR))
    elif "--write" in sys.argv:
        from models_v2.s18 import w1_reg
        w1_reg.require("A", "W1-A1")
        print("записано %d сессий в %s" % (len(write(OUT)), OUT))
    elif "--info" in sys.argv:
        df, md = load()
        print("%s: %d сессий %s…%s, v %s, код %s" % (md["path"], len(df), df["date"].iloc[0].date(), df["date"].iloc[-1].date(), md["v"], md["code_sha256"][:12]))
    else:
        raise SystemExit("укажите --write-scratch, --write или --info")
