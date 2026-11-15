"""W1-E-DATA (Ж-274, команда E; `docs/otchety/harj_struct/W1/E/CARD.md`, разд. 2, 6): склад меры синхронности внутридневной активности 16 акций.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD. Читает только бары 16 акций пула (`fwd_src.Src`: begin, close, volume, value) и `CM/feat.parquet` (календарь сессий, seg, c).
Цель t⁺, RV SBER, прогнозы — не читает. SBER и IMOEX в меру не входят.
Публичное API:
- `V` = "we-data-1" (версия формата склада); константы карточки: `NS` = 52 слота (10:00…18:30; бар 18:40 — аукцион, исключён), `MED_W, MED_MIN` = 20, 10; `MIN_BARS` = 30; `MIN_N` = 12;
  `ORTHO_W, ORTHO_MIN` = 252, 200; `CLIP` = 4; `U1_TOL` = 1,1; поворот контроля k ∈ [`K_LO`, `K_HI`] = [6, 46], rng = default_rng([0, i, d.toordinal()]).
- `stock_arrays(bars, days) -> dict(V (n, NS) value бара слота, vsum (n,) Σ value 10:00…18:40, ratio (n,) медиана value/(volume·close), n_dup)`; нет бара — NaN (Д4).
- `past_median(X, seg)` — медиана по 20 прошлым сессиям того же сегмента (без d), ≥ 10 значений, иначе NaN.
- `surprises(arrs, seg) -> (A (n, P, NS), ok_u (n, P))`: a = ln(v / медиана слота); день акции годен: ≥ 30 конечных a и U1′ (|ln(ratio / медиана ratio 20 прошлых)| ≤ ln 1,1).
- `rotate(A, days)` — поворот вектора 52 слотов каждой акции внутри дня (`np.take_along_axis`, без переноса между днями).
- `mean_corr(A) -> (rho, n_valid, n_pairs)`: средняя по парам корреляция Пирсона по общим слотам (≥ 30), годных акций ≥ 12.
- `turnover_shock(vsum, ok, seg)` — u_d N3.6 (набор бумаг P_d годен в d и в каждую из 20 прошлых сессий сегмента, |P_d| ≥ 12).
- `ortho(rho, X) -> (s, r2)`: МНК ρ на (1, X) по 252 прошлым позициям (≥ 200 конечных), s = clip(e_d/σ̂, ±4), σ̂ — ddof 5; r2 — R² окна.
- `build(cut, src) -> DataFrame` (индекс — сессии `feat.parquet`); `write(out)` — parquet + `we_feat.json` {"v", code_sha256, inputs, store_sha256, …}; `load(out=None)` — отказ при чужой версии, sha кода или склада.
Запуск: `python3 -W ignore -m models_v2.s18.we_data --write [--out DIR]` (по умолчанию scratchpad `w1/e/store` до регистрации)."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2 import daily as D
from models_v2.s4 import mkt
from models_v2.s17.fwd_src import LAST_SESSION, Src
from models_v2.s18 import cm_feat as CF
from models_v2.s18.c_data import POOL

V = "we-data-1"
NS, MED_W, MED_MIN, MIN_BARS, MIN_N = 52, 20, 10, 30, 12
ORTHO_W, ORTHO_MIN, CLIP, U1_TOL, K_LO, K_HI = 252, 200, 4.0, 1.1, 6, 46
ROOT = Path(__file__).resolve().parents[2]
SCR = Path("/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/w1/e/store")
OUT_REG = ROOT / "data/regen/harj_struct/W1/E/store"     # подкаталог: оценщик принимает за ряд любой *.parquet верхнего уровня W1/E
STORE, MANIFEST = "we_feat.parquet", "we_feat.json"
XCOLS = ("u", "avg", "rs", "lnc")


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def code_sha() -> str:
    return _sha(Path(__file__))


def stock_arrays(bars: pd.DataFrame, days: pd.DatetimeIndex) -> dict:
    b = D.main_session(bars)
    t = b["begin"]
    di = days.get_indexer(t.dt.normalize())
    mins = (t.dt.hour * 60 + t.dt.minute - 600).to_numpy()
    on = di >= 0
    val = b["value"].to_numpy(float)
    n = len(days)
    vsum = np.full(n, np.nan)
    g = pd.Series(val[on]).groupby(di[on]).sum()
    vsum[g.index.to_numpy()] = g.to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = val / (b["volume"].to_numpy(float) * b["close"].to_numpy(float))
    okr = on & np.isfinite(rel) & (rel > 0)
    ratio = np.full(n, np.nan)
    gr = pd.Series(rel[okr]).groupby(di[okr]).median()
    ratio[gr.index.to_numpy()] = gr.to_numpy()
    ok = on & (mins >= 0) & (mins % 10 == 0) & (mins // 10 < NS)
    Vm = np.full((n, NS), np.nan)
    di_s, sl = di[ok], mins[ok] // 10
    Vm[di_s, sl] = val[ok]
    n_dup = int(ok.sum() - len(np.unique(di_s * NS + sl)))
    return dict(V=Vm, vsum=vsum, ratio=ratio, n_dup=n_dup)


def past_median(X: np.ndarray, seg: np.ndarray) -> np.ndarray:
    X2 = X.reshape(len(X), -1)
    out = np.full(X2.shape, np.nan)
    for s in np.unique(seg):
        m = np.flatnonzero(seg == s)
        out[m] = pd.DataFrame(X2[m]).shift(1).rolling(MED_W, min_periods=MED_MIN).median().to_numpy()
    return out.reshape(X.shape)


def u1_ok(ratio: np.ndarray, seg: np.ndarray) -> np.ndarray:
    med = past_median(ratio, seg)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.abs(np.log(ratio / med)) <= np.log(U1_TOL)


def surprises(arrs: list, seg: np.ndarray) -> tuple:
    n, P = len(seg), len(arrs)
    A, okd = np.full((n, P, NS), np.nan), np.zeros((n, P), bool)
    for i, a in enumerate(arrs):
        M = past_median(a["V"], seg)
        with np.errstate(divide="ignore", invalid="ignore"):
            x = np.log(a["V"] / M)
        x[~np.isfinite(x)] = np.nan
        okd[:, i] = u1_ok(a["ratio"], seg) & (np.isfinite(x).sum(axis=1) >= MIN_BARS)
        x[~okd[:, i]] = np.nan
        A[:, i] = x
    return A, okd


def rot_offsets(days: pd.DatetimeIndex, i: int) -> np.ndarray:
    return np.array([np.random.default_rng([0, i, d.toordinal()]).integers(K_LO, K_HI + 1) for d in days])


def rotate(A: np.ndarray, days: pd.DatetimeIndex) -> np.ndarray:
    out, idx0 = np.empty_like(A), np.arange(NS)
    for i in range(A.shape[1]):
        idx = (idx0[None, :] - rot_offsets(days, i)[:, None]) % NS
        out[:, i] = np.take_along_axis(A[:, i], idx, axis=1)
    return out


def mean_corr(A: np.ndarray) -> tuple:
    n, P, _ = A.shape
    s, cnt = np.zeros(n), np.zeros(n, int)
    fin = np.isfinite(A)
    n_valid = fin.any(axis=2).sum(axis=1)
    for i in range(P):
        for j in range(i + 1, P):
            m = fin[:, i] & fin[:, j]
            k = m.sum(axis=1)
            with np.errstate(divide="ignore", invalid="ignore"):
                x, y = np.where(m, A[:, i], 0.0), np.where(m, A[:, j], 0.0)
                dx = np.where(m, x - (x.sum(axis=1) / k)[:, None], 0.0)
                dy = np.where(m, y - (y.sum(axis=1) / k)[:, None], 0.0)
                sxx, syy = (dx * dx).sum(axis=1), (dy * dy).sum(axis=1)
                r = (dx * dy).sum(axis=1) / np.sqrt(sxx * syy)
            use = (k >= MIN_BARS) & (sxx > 0) & (syy > 0)
            s += np.where(use, r, 0.0)
            cnt += use
    with np.errstate(invalid="ignore", divide="ignore"):
        rho = np.where((n_valid >= MIN_N) & (cnt > 0), s / cnt, np.nan)
    return rho, n_valid, cnt


def turnover_shock(vsum: np.ndarray, ok: np.ndarray, seg: np.ndarray) -> np.ndarray:
    n = len(seg)
    good = ok & np.isfinite(vsum) & (vsum > 0)
    u = np.full(n, np.nan)
    for t in range(n):
        w = np.arange(t - MED_W, t)
        if w[0] < 0 or (seg[w] != seg[t]).any():
            continue
        P = good[t] & good[w].all(axis=0)
        if P.sum() < MIN_N:
            continue
        u[t] = np.log(vsum[t, P].sum() / np.median(vsum[w][:, P].sum(axis=1)))
    return u


def ortho(rho: np.ndarray, X: np.ndarray) -> tuple:
    n = len(rho)
    Z = np.column_stack([np.ones(n), X])
    fin = np.isfinite(rho) & np.isfinite(Z).all(axis=1)
    s, r2 = np.full(n, np.nan), np.full(n, np.nan)
    for t in range(n):
        if not fin[t]:
            continue
        w = np.arange(max(0, t - ORTHO_W), t)
        w = w[fin[w]]
        if len(w) < ORTHO_MIN:
            continue
        b = np.linalg.lstsq(Z[w], rho[w], rcond=None)[0]
        res = rho[w] - Z[w] @ b
        sig = float(np.sqrt(res @ res / (len(w) - Z.shape[1])))
        s[t] = np.clip((rho[t] - Z[t] @ b) / sig, -CLIP, CLIP)
        r2[t] = 1.0 - float(res @ res) / float(((rho[w] - rho[w].mean()) ** 2).sum())
    return s, r2


def paper_rv(bars: pd.DataFrame, index_days) -> dict:
    """Как `mkt.paper` (rv дня и доходности баров годных дней), но с календарём IMOEX, переданным явно (`Src.index_days`, как `c_data`):
    `mkt.paper` берёт календарь "auto" из архивного файла IMOEX и после 27.02.2026 исключает все дни."""
    dly, _ = D.build_daily(bars, index_days=index_days)
    main = D.main_session(bars).sort_values("begin").reset_index(drop=True)
    r = D.intraday_returns(main)
    ok = r["date"].isin(dly.index).to_numpy()
    main, r = main[ok].reset_index(drop=True), r[ok].reset_index(drop=True)
    return {"rv": dly["rv"], "r": pd.Series(r["r"].to_numpy(), index=pd.DatetimeIndex(main["begin"]))}


def regressors(bars: dict, days, arrs, seg, feat, index_days) -> pd.DataFrame:
    papers = [paper_rv(bars[t], index_days) for t in POOL]
    lnrv = np.column_stack([np.log(p["rv"].reindex(days).to_numpy(float)) for p in papers])
    with np.errstate(invalid="ignore"):
        avg = pd.DataFrame(lnrv).mean(axis=1, skipna=True).to_numpy()
    rs = np.log(mkt.proxy_rv([p["r"] for p in papers], days)) - avg
    vsum = np.column_stack([a["vsum"] for a in arrs])
    okv = np.column_stack([u1_ok(a["ratio"], seg) for a in arrs])
    with np.errstate(divide="ignore"):
        lnc = np.log(feat["c"].to_numpy(float))
    return pd.DataFrame(dict(u=turnover_shock(vsum, okv, seg), avg=avg, rs=rs, lnc=np.where(np.isfinite(lnc), lnc, np.nan)), index=days)


def read_bars(cut=LAST_SESSION, src: Src | None = None) -> dict:
    src = src or Src()
    return {t: src.bars(t, cut) for t in POOL}


def build(cut=LAST_SESSION, src: Src | None = None, feat: pd.DataFrame | None = None, bars: dict | None = None) -> pd.DataFrame:
    """bars — готовые бары 16 акций (проверка PIT подаёт испорченные после d0); иначе читаются через `Src` до cut."""
    feat = CF.load_feat() if feat is None else feat
    days, seg = pd.DatetimeIndex(feat.index), feat["seg"].to_numpy()
    src = src or Src()
    bars = read_bars(cut, src) if bars is None else bars
    arrs = [stock_arrays(bars[t], days) for t in POOL]
    A, _ = surprises(arrs, seg)
    rho, nv, npair = mean_corr(A)
    rho_r, _, npair_r = mean_corr(rotate(A, days))
    X = regressors(bars, days, arrs, seg, feat, src.index_days(cut))
    s, r2 = ortho(rho, X[list(XCOLS)].to_numpy(float))
    s_r, r2_r = ortho(rho_r, X[list(XCOLS)].to_numpy(float))
    out = X.copy()
    out["rho"], out["rho_rot"], out["n_valid"], out["n_pairs"], out["n_pairs_rot"] = rho, rho_r, nv, npair, npair_r
    out["s"], out["s_rot"], out["r2"], out["r2_rot"] = s, s_r, r2, r2_r
    out.attrs["n_dup"] = {t: a["n_dup"] for t, a in zip(POOL, arrs)}
    return out


def input_shas(src: Src) -> dict:
    h = {}
    for t in POOL:
        for p in (src.archive_path(t), src.new_path(t)):
            if p.exists():
                h[str(p.relative_to(ROOT))] = _sha(p)
    h[str(CF.FEAT_PATH.relative_to(ROOT))] = _sha(CF.FEAT_PATH)
    return h


def write(out: Path = SCR, cut=LAST_SESSION) -> pd.DataFrame:
    out = Path(out)
    if out.resolve() not in (SCR.resolve(), OUT_REG.resolve()):
        raise SystemExit("склад W1-E пишется только в %s или %s" % (SCR, OUT_REG))
    if out.resolve() == OUT_REG.resolve() and not registered():
        raise SystemExit("до регистрации команды E склад в каталог выходов не пишется (регистратор отказывает при существующих выходах)")
    src = Src()
    df = build(cut, src)
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / (STORE + ".tmp"))
    (out / (STORE + ".tmp")).replace(out / STORE)
    man = dict(v=V, written_at=dt.datetime.now().strftime("%d.%m.%Y %H:%M:%S"), cut=str(pd.Timestamp(cut).date()), n=len(df), code_sha256=code_sha(),
               inputs=input_shas(src), store_sha256=_sha(out / STORE), n_dup=df.attrs["n_dup"],
               constants=dict(NS=NS, MED_W=MED_W, MED_MIN=MED_MIN, MIN_BARS=MIN_BARS, MIN_N=MIN_N, ORTHO_W=ORTHO_W, ORTHO_MIN=ORTHO_MIN, CLIP=CLIP, U1_TOL=U1_TOL, K=[K_LO, K_HI]))
    (out / (MANIFEST + ".tmp")).write_text(json.dumps(man, ensure_ascii=False, indent=1, sort_keys=True))
    (out / (MANIFEST + ".tmp")).replace(out / MANIFEST)
    return df


def registered() -> bool:
    from models_v2.s18 import w1_reg as WR
    k = json.loads(WR.CKPT.read_text()).get("S.W1.E.registered")
    return isinstance(k, dict) and "W1-E1" in k.get("ids", [])


def load(out: Path | None = None) -> pd.DataFrame:
    out = Path(out) if out is not None else (OUT_REG if (OUT_REG / STORE).exists() else SCR)
    man = json.loads((out / MANIFEST).read_text())
    bad = ["версия %s ≠ %s" % (man.get("v"), V)] * (man.get("v") != V)
    bad += ["sha кода we_data ≠ манифесту (склад устарел, Д5)"] * (man.get("code_sha256") != code_sha())
    bad += ["sha склада ≠ манифесту"] * (man.get("store_sha256") != _sha(out / STORE))
    if bad:
        raise SystemExit("склад W1-E %s: %s" % (out, "; ".join(bad)))
    return pd.read_parquet(out / STORE)


if __name__ == "__main__":
    if "--write" not in sys.argv:
        raise SystemExit("укажите --write [--out DIR]")
    o = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else SCR
    f = write(o)
    print("we_data: записано %d сессий в %s; ρ конечна %d, s конечна %d, s_rot конечна %d" % (len(f), o, np.isfinite(f["rho"]).sum(), np.isfinite(f["s"]).sum(), np.isfinite(f["s_rot"]).sum()))
