"""Общая часть диагностики листа В11-H22R6 (LightGBM h22, круг 3 гипотез: концентрация потери по строкам). Только dev: t⁺ ≤ 31.12.2021. Обучений бустинга нет.

База — `H22-11.ENS.K` (½ ln F3 + ½ ln MON → срез → пол → потолок → календарь «на d»), dev-ряд `data/regen/gl3v_lgbm/h22m/H22-11.ENS.K.h22.dev.parquet`, М17 dev 0,434424.
Кадр и слои — `models_v2.gl3v.lgbm_h22m.pipeline.build(..., "pit")` без правки; зёрна — тот же конвейер над ½ ln NOES_s + ½ ln MON_s.
Отказ (SystemExit): путь с full / fwd / OTL / запрещённым каталогом; строка с t⁺ > 31.12.2021; ряд с датой позже 30.11.2021. Дивидендные данные и слой K1 не используются.
Все числа — «потолок / диагностика»: варианты просмотрены на том же dev.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
EXT = Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v")
sys.path.insert(0, str(ROOT))
from models_v2.gl3v.common import stats  # noqa: E402
from models_v2.gl3v.lgbm_h22a import layers as Ly, load  # noqa: E402
from models_v2.gl3v.lgbm_h22c.env import gmix  # noqa: E402
from models_v2.gl3v.lgbm_h22m import pipeline, window as W  # noqa: E402

CUT = pd.Timestamp("2021-12-31")
LAST_D = pd.Timestamp("2021-11-30")
SEEDS = load.SEEDS
TICKERS = load.TICKERS
BAN = ("full", "fwd", "OTL", "PROTOKOL_OTLOZH", "VOROTA_REZULTAT", "plany/lgbm/itog", "plany/lgbm/srav", "plany/lgbm/t19", "ZHURNAL",
       "H22KF", "proverka/H22M", "div_", "dividend", "T4K1", "t4k1", "h22k", "ENSK1", ".env")
BASE_FILE = "data/regen/gl3v_lgbm/h22m/H22-11.ENS.K.h22.dev.parquet"
M17_BASE = 0.434424  # OTCHET_V10_KALK.md
MINP = Ly.MINP
SPIKE = (pd.Timestamp("2020-02-01"), pd.Timestamp("2020-04-30"))
YEARS = range(2017, 2022)
PANEL_COLS = ["date", "ticker", "rv", "n_bars", "volume", "jump"]
READ: list = []


def guard_path(rel: str) -> None:
    if any(b in rel for b in BAN):
        raise SystemExit(f"отказ: запрещённый вход {rel}")


def ql(y, f) -> np.ndarray:
    r = np.asarray(y, float) / np.asarray(f, float)
    return r - np.log(r) - 1.0


def read_panel_ext() -> pd.DataFrame:
    """Панель (date, ticker, rv, n_bars, volume, jump) 17 бумаг; даты > 31.12.2021 отсекаются предикатом при чтении."""
    rel = load.PANEL
    guard_path(rel)
    t = ds.dataset(EXT / rel).to_table(columns=PANEL_COLS, filter=ds.field("date") <= CUT.to_pydatetime()).to_pandas()
    t["date"] = pd.to_datetime(t["date"])
    if t["date"].max() > CUT:
        raise SystemExit("отказ: панель позже 31.12.2021")
    READ.append({"file": rel, "root": str(EXT), "строк": len(t)})
    return t[t["ticker"].isin(TICKERS)].reset_index(drop=True)


class K:
    """Кадр dev, ENS.K и её зёрна, закрытые пары, панель и календарные признаки, известные на d."""

    def __init__(self):
        log: list = []
        o = pipeline.build(str(EXT), W.DEV, W.CANDS["H22-11.ENS.K"], "pit", log)
        READ.extend({"file": r["file"], "root": str(EXT) if "kalendar" not in r["file"] else str(ROOT)} for r in log)
        self.o, self.e = o, o["e"]
        self.D = D = self.e.D
        if D["tp"].max() > CUT or D["date"].max() > LAST_D or D["tp"].isna().any():
            raise SystemExit("отказ: строка с t⁺ > 31.12.2021")
        self.rv = D["rv"].to_numpy(float)
        self.ens = np.asarray(o["f"], float)
        self.pre = o["S"]["ENS.pre"]
        self.tcal = pd.DatetimeIndex(o["tcal"])
        self.tp = pd.DatetimeIndex(D["tp"])
        guard_path(BASE_FILE)
        b = pd.read_parquet(ROOT / BASE_FILE)
        READ.append({"file": BASE_FILE, "root": str(ROOT), "строк": len(b)})
        if not (b[["date", "ticker"]].reset_index(drop=True) == D[["date", "ticker"]].reset_index(drop=True)).all().all():
            raise SystemExit("отказ: ключи базы не совпали с кадром")
        self.ens_file = b["f"].to_numpy(float)
        self.dlnf = float(np.abs(np.log(self.ens) - np.log(self.ens_file)).max())
        self.ens_s = {}
        for s in SEEDS:
            rel = load.T3 + f"T3c3.NOES.h22.s{s}.parquet"
            guard_path(rel)
            n = load.geo(str(EXT), [rel], D)
            READ.append({"file": rel, "root": str(EXT), "строк": len(D)})
            self.ens_s[s] = self.e.layers4(self.e.s3(gmix(n, D[f"m{s}"].to_numpy(), 0.5)), True)
        self.tk = D["ticker"].to_numpy()
        self.yr = D["yr"].to_numpy()
        self.codes, self.k = self.e.codes, self.e.k
        self.mask_spike = ~((self.tp >= SPIKE[0]) & (self.tp <= SPIKE[1]))
        self.mask_2020 = self.yr != 2020
        self.pr = self.e.pr
        self._grp()
        self.P = read_panel_ext()
        self._cal()
        self._panel_feats()

    # ---------- закрытые пары своей бумаги
    def _grp(self) -> None:
        d, tp = self.D["date"].to_numpy("datetime64[ns]"), self.tp.to_numpy("datetime64[ns]")
        self.g = []
        for t in TICKERS:
            sel = np.flatnonzero(self.tk == t)
            o = np.argsort(tp[sel], kind="stable")
            self.g.append((sel, o, np.searchsorted(tp[sel][o], d[sel], side="right")))
        self.n_t = self.gsum(np.ones(len(self.D)))

    def gsum(self, x: np.ndarray) -> np.ndarray:
        """Сумма x по закрытым парам (t⁺ ≤ d) своей бумаги."""
        out = np.zeros(len(self.D))
        x = np.asarray(x, float)
        for sel, o, n in self.g:
            cs = np.concatenate([[0.0], np.cumsum(x[sel][o])])
            out[sel] = cs[n]
        return out

    def psum(self, x: np.ndarray) -> np.ndarray:
        """Сумма x по закрытым парам пула (t⁺ ≤ d)."""
        return self.pr.csum(np.asarray(x, float))

    @property
    def n_p(self) -> np.ndarray:
        return self.pr.n

    def pit(self, make, grid, default=0.0) -> np.ndarray:
        """Значение из сетки по минимуму суммы QLIKE закрытых пар пула; меньше 60 пар — default."""
        return Ly.pit(self.pr, make, grid, default=default)

    # ---------- календарь, видимый на d
    def _cal(self) -> None:
        """По дате d (календарь «на d», `e.days` с known_from / known_to): rem — сессий года d после d; jn — номер сессии нового года, на которую падает
        d + 22 (0 — цель в том же году); для t⁺ по календарю на d: суббота, перерыв до / после (календарных дней), изолированная сессия."""
        days = self.e.days
        du = pd.DatetimeIndex(self.e.dates_u)
        rows = []
        for d in du:
            m = (days["known_from"] <= d) & (days["known_to"].isna() | (days["known_to"] >= d))
            vis = np.unique(days.loc[m, "date"].to_numpy("datetime64[ns]"))
            same = vis[(vis > d.to_datetime64()) & (vis <= np.datetime64(f"{d.year}-12-31"))]
            rem = len(same)
            jn = 22 - rem if rem < 22 else 0
            t = self.tcal[self.codes == du.get_loc(d)][0] if (self.codes == du.get_loc(d)).any() else pd.NaT
            gb = ga = np.nan
            if pd.notna(t):
                i = int(np.searchsorted(vis, t.to_datetime64()))
                if i > 0:
                    gb = (t - pd.Timestamp(vis[i - 1])).days
                if i + 1 < len(vis):
                    ga = (pd.Timestamp(vis[i + 1]) - t).days
            rows.append({"date": d, "rem": rem, "jn": jn, "gap_before": gb, "gap_after": ga})
        C = pd.DataFrame(rows).set_index("date")
        self.Ccal = C
        idx = self.codes
        self.jn = C["jn"].to_numpy()[idx]
        self.gap_b = C["gap_before"].to_numpy()[idx]
        self.gap_a = C["gap_after"].to_numpy()[idx]
        dow = np.where(self.tcal.isna(), -1, self.tcal.dayofweek)
        self.t_sat = dow >= 5
        self.t_known = ~self.tcal.isna()

    # ---------- признаки панели (на d — для слоёв; на t⁺ — только описательно)
    def _panel_feats(self) -> None:
        P = self.P.sort_values(["ticker", "date"]).copy()
        P["lrv"] = np.log(P["rv"].where(P["rv"] > 0))
        g = P.groupby("ticker")
        P["med_nb252"] = g["n_bars"].transform(lambda s: s.rolling(252, min_periods=60).median())
        P["q01_rv"] = g["rv"].transform(lambda s: s.where(s > 0).rolling(504, min_periods=126).quantile(0.01))
        P["min_rv252"] = g["rv"].transform(lambda s: s.where(s > 0).rolling(252, min_periods=60).min())
        P["rv5"] = g["rv"].transform(lambda s: s.rolling(5).mean())
        P["rv22"] = g["rv"].transform(lambda s: s.rolling(22).mean())
        P["g504"] = g["lrv"].transform(lambda s: s.rolling(504, min_periods=126).mean())
        P["mx22"] = g["rv"].transform(lambda s: s.rolling(22).max())
        key = pd.MultiIndex.from_frame(P[["date", "ticker"]])
        at_d = pd.MultiIndex.from_frame(self.D[["date", "ticker"]])
        at_t = pd.MultiIndex.from_arrays([self.D["tp"], self.D["ticker"]])
        Pi = P.set_index(key)
        self.pd_ = Pi.reindex(at_d)  # на d
        self.pt_ = Pi.reindex(at_t)  # на t⁺ (только описание)
        # рынок на t⁺: x(t⁺) − среднее x за 22 даты до t⁺ (описательно)
        X = self.e.X
        self.mkt_dev_t = X["dev"].reindex(self.tp).to_numpy()
        self.mkt_x_t = X["x"].reindex(self.tp).to_numpy()

    # ---------- метрики
    def m17(self, f, mask=None) -> float:
        q = pd.Series(ql(self.rv, f))
        t = pd.Series(self.tk)
        if mask is not None:
            q, t = q[np.asarray(mask)], t[np.asarray(mask)]
        return float(q.groupby(t.to_numpy()).mean().mean())

    def eff(self, f, b=None, mask=None) -> float:
        b = self.ens if b is None else b
        return 100 * (1 - self.m17(f, mask) / self.m17(b, mask))

    def p_dm(self, f, b=None, mask=None) -> float:
        b = self.ens if b is None else b
        if np.array_equal(np.asarray(f, float), np.asarray(b, float)):
            return float("nan")
        L = pd.DataFrame({"date": self.D["date"], "b": ql(self.rv, b), "c": ql(self.rv, f)})
        if mask is not None:
            L = L[np.asarray(mask)]
        return float(stats.t_nw(stats.daily_diff(L, "b", "c").to_numpy(), stats.lag_for(22))["p1"])

    def contrib(self, f) -> np.ndarray:
        """Вклад строки в М17: q_i / (17 · n_бумаги); сумма по строкам = М17."""
        n = pd.Series(self.tk).map(pd.Series(self.tk).value_counts()).to_numpy(float)
        return ql(self.rv, f) / (len(TICKERS) * n)

    def row(self, tab: str, name: str, f: np.ndarray, kind: str, seeds: dict | None = None, ctrl: np.ndarray | None = None, note: str = "") -> dict:
        qb, qc = ql(self.rv, self.ens), ql(self.rv, f)
        L = pd.DataFrame({"t": self.tk, "y": self.yr, "b": qb, "c": qc})
        mb, mc = L.groupby("t")["b"].mean(), L.groupby("t")["c"].mean()
        by = (1 - L.groupby("y")["c"].mean() / L.groupby("y")["b"].mean()) * 100
        chg = int((np.asarray(f, float) != self.ens).sum())
        out = {"табл": tab, "ряд": name, "вид": kind, "строк_изменено": chg, "M17_dev": float(mc.mean()), "к_ENSK_%": 100 * (1 - mc.mean() / mb.mean())}
        out.update({f"{y}_%": float(by[y]) for y in YEARS})
        out.update({"лет_лучше": int((by > 1e-9).sum()), "худший_год_%": float(by.min()), "бумаг_лучше": int((mc < mb - 1e-15).sum()), "p_DM": self.p_dm(f),
                    "без_t+_2020-02…04_%": self.eff(f, mask=self.mask_spike), "без_2020_%": self.eff(f, mask=self.mask_2020),
                    "p_DM_без_2020": self.p_dm(f, mask=self.mask_2020)})
        se = {s: self.eff(seeds[s], self.ens_s[s]) for s in SEEDS} if seeds is not None else None
        out["зёрна_%"] = "" if se is None else " / ".join(f"{se[s]:+.2f}" for s in SEEDS)
        out["контроль_%"] = float("nan") if ctrl is None else self.eff(ctrl)
        ok = (out["к_ENSK_%"] >= 1.0 and out["лет_лучше"] >= 3 and out["худший_год_%"] >= -5 and out["бумаг_лучше"] >= 10 and out["p_DM"] < 0.10
              and se is not None and all(v > 0 for v in se.values()))
        out["R2_а_д"] = "да" if ok else "нет"
        cok = ctrl is not None and out["контроль_%"] < 0.5 * out["к_ENSK_%"]
        out["контроль_чист"] = "да" if cok else ("—" if ctrl is None else "нет")
        out["критерий"] = "да" if (ok and cok and out["без_2020_%"] > 0) else "нет"
        out["примечание"] = note
        return out


def compare(out: dict, here: Path, write: bool) -> list:
    bad = []
    for name, df in out.items():
        p = here / name
        if write:
            df.to_csv(p, index=False, float_format="%.6f")
            continue
        if not p.exists():
            bad.append(f"{name}: нет файла")
            continue
        old = pd.read_csv(p)
        new = pd.read_csv(pd.io.common.StringIO(df.to_csv(index=False, float_format="%.6f")))
        if list(old.columns) != list(new.columns) or len(old) != len(new):
            bad.append(f"{name}: форма")
            continue
        for c in old.columns:
            if pd.api.types.is_numeric_dtype(new[c]) and pd.api.types.is_numeric_dtype(old[c]):
                if not np.allclose(old[c].to_numpy(float), new[c].to_numpy(float), rtol=0, atol=2e-6, equal_nan=True):
                    bad.append(f"{name}:{c}")
            elif not (old[c].fillna("").astype(str) == new[c].fillna("").astype(str)).all():
                bad.append(f"{name}:{c}")
    return bad
