"""Общая часть диагностики листа В9-H22R4 (LightGBM h22, четвёртый набор гипотез над ENS). Только dev: t⁺ ≤ 31.12.2021. Обучений бустинга нет.

Слои ENS — импорт `models_v2.gl3v.lgbm_h22c.env.Env` и `lgbm_h22a.layers` без правки; data-root — `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v` (только чтение).
База сравнения — ENS (`H22-11.ENS`): ½ ln F3 + ½ ln MON → срез → пол → потолок → календарь, М17 dev 0,434459 (`data/regen/gl3v_lgbm/h22c/MON_ALL.h22.dev.parquet`).
Отказ (SystemExit): путь с full / fwd / OTL / PROTOKOL_OTLOZH или запрещённым каталогом листа; строка кадра с t⁺ > 31.12.2021; ряд с датой позже 30.11.2021.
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
from models_v2.gl3v.lgbm_h22c.env import Env, gmix  # noqa: E402

CUT = pd.Timestamp("2021-12-31")
LAST_D = pd.Timestamp("2021-11-30")  # последняя дата прогноза h22 на dev (t⁺ ≤ 30.12.2021)
SEEDS = load.SEEDS
TICKERS = load.TICKERS
BAN = ("full", "fwd", "OTL", "PROTOKOL_OTLOZH", "plany/lgbm/vorota", "plany/lgbm/itog", "ZHURNAL", "H22KF", "H1F", "plany/lgbm/t19", "plany/lgbm/srav",
       "gl3v_lgbm/h22f", "gl3v_lgbm/h22g", "gl3v_lgbm/h22k", "gl3v_lgbm/h1f", "div_", "T4K1", "t4k1")
ENS_FILE = "data/regen/gl3v_lgbm/h22c/MON_ALL.h22.dev.parquet"
M17_ENS = 0.434459  # OTCHET_V5_H22C.md, VERIFY_H22C.md
MINP = Ly.MINP
SPIKE = (pd.Timestamp("2020-02-01"), pd.Timestamp("2020-04-30"))
YEARS = range(2017, 2022)
READ: list = []


def guard_path(rel: str) -> None:
    if any(b in rel for b in BAN):
        raise SystemExit(f"отказ: запрещённый вход {rel}")


def read_f(rel: str, D: pd.DataFrame, root: Path = EXT) -> np.ndarray:
    """Прогноз f сохранённого ряда на ключах кадра. Читаются только столбцы date, ticker, f и только строки с датой ≤ 30.11.2021 (фильтр при чтении);
    столбец факта не читается. Ключи кадра обязаны покрываться полностью."""
    guard_path(rel)
    p = root / rel
    if not p.exists():
        raise SystemExit(f"нет входа {rel}")
    t = ds.dataset(p).to_table(columns=["date", "ticker", "f"], filter=ds.field("date") <= LAST_D.to_pydatetime()).to_pandas()
    t["date"] = pd.to_datetime(t["date"])
    if t["date"].max() > LAST_D:
        raise SystemExit(f"отказ: {rel} — дата позже {LAST_D.date()}")
    READ.append({"file": rel, "root": str(root)})
    v = t.set_index(["date", "ticker"])["f"].reindex(pd.MultiIndex.from_frame(D[["date", "ticker"]])).to_numpy(float)
    if not (np.isfinite(v).all() and (v > 0).all()):
        raise SystemExit(f"отказ: {rel} — ключи не совпали с кадром")
    return v


def ql(y, f) -> np.ndarray:
    r = np.asarray(y, float) / np.asarray(f, float)
    return r - np.log(r) - 1.0


class K:
    """Кадр dev, среда слоёв ENS, ENS и ENS по зёрнам, счётчики закрытых пар по бумагам."""

    def __init__(self):
        log: list = []
        self.e = e = Env(str(EXT), log)
        READ.extend({"file": r["file"], "root": str(EXT)} for r in log)
        self.D = D = e.D
        if D["tp"].max() > CUT or D["date"].max() > LAST_D or D["tp"].isna().any():
            raise SystemExit("отказ: строка с t⁺ > 31.12.2021")
        self.rv = D["rv"].to_numpy(float)
        self.pre = gmix(D["f3"].to_numpy(), D["mon"].to_numpy(), 0.5)
        self.ens = self.pipe(self.pre)
        self.ens_s = {s: self.pipe(gmix(D[f"n{s}"].to_numpy(), D[f"m{s}"].to_numpy(), 0.5)) for s in SEEDS}
        self.ens_file = read_f(ENS_FILE, D, ROOT)
        self.tk = D["ticker"].to_numpy()
        self.yr = D["yr"].to_numpy()
        self.mask_spike = ~((D["tp"] >= SPIKE[0]) & (D["tp"] <= SPIKE[1])).to_numpy()
        self.mask_2020 = self.yr != 2020
        self._grp()

    def pipe(self, pre: np.ndarray, s3=None) -> np.ndarray:
        """Все слои ENS над рядом pre: срез → пол (или s3(pre)) → потолок → календарь; параметры PIT на самом ряде."""
        x = self.e.s3(pre) if s3 is None else s3(pre)
        return self.e.layers4(x, True)

    # закрытые пары своей бумаги
    def _grp(self) -> None:
        D = self.D
        d, tp = D["date"].to_numpy("datetime64[ns]"), D["tp"].to_numpy("datetime64[ns]")
        self.g = []
        for t in TICKERS:
            sel = np.flatnonzero(self.tk == t)
            o = np.argsort(tp[sel], kind="stable")
            self.g.append((sel, o, np.searchsorted(tp[sel][o], d[sel], side="right")))
        self.n_t = self.gsum(np.ones(len(D)))

    def gsum(self, x: np.ndarray, last: int | None = None) -> np.ndarray:
        """Сумма x по закрытым парам (t⁺ ≤ d) своей бумаги; last — только последние last закрытых пар."""
        out = np.zeros(len(self.D))
        x = np.asarray(x, float)
        for sel, o, n in self.g:
            cs = np.concatenate([[0.0], np.cumsum(x[sel][o])])
            out[sel] = cs[n] - (cs[np.maximum(n - last, 0)] if last else 0.0)
        return out

    def psum(self, x: np.ndarray) -> np.ndarray:
        return self.e.pr.csum(x)

    @property
    def n_p(self) -> np.ndarray:
        return self.e.pr.n

    def pit_t(self, make, grid, n0: float, default: float = 0.0) -> np.ndarray:
        """Параметр по бумаге: argmin по сетке оценки (S_i + n0 · S_пул / N_пул) / (n_i + n0); n0 = inf — общий; меньше 60 пар пула — default;
        n0 = 0 и меньше 60 пар бумаги — default. Ничья — меньший номер сетки."""
        Np, Ni = self.n_p.astype(float), self.n_t
        sc = []
        for v in grid:
            q = ql(self.rv, make(v))
            Sp, Si = self.psum(q), self.gsum(q)
            mp = Sp / np.maximum(Np, 1)
            sc.append(mp if np.isinf(n0) else (Si + n0 * mp) / np.maximum(Ni + n0, 1e-12))
        i = np.argmin(np.column_stack(sc), axis=1)
        ok = (Np >= MINP) & ((Ni >= MINP) if n0 == 0 else True)
        return np.where(ok, np.array(grid, float)[i], default)

    def pit_pick(self, cols: list) -> tuple:
        """Номер ряда с минимальным средним QLIKE закрытых пар пула; меньше 60 пар — ряд 0 (ENS). Ничья — меньший номер."""
        S = np.column_stack([self.psum(ql(self.rv, f)) for f in cols])
        i = np.where(self.n_p >= MINP, np.argmin(S, axis=1), 0)
        return np.column_stack(cols)[np.arange(len(i)), i], i

    def neighbor(self, v: np.ndarray) -> np.ndarray:
        """Значение соседней бумаги (циклический сдвиг списка бумаг на 1) на ту же дату; нет — NaN."""
        W = pd.DataFrame({"d": self.D["date"], "t": self.tk, "v": v}).pivot(index="d", columns="t", values="v").reindex(columns=list(TICKERS))
        j = (np.array([TICKERS.index(t) for t in self.tk]) + 1) % len(TICKERS)
        return W.to_numpy()[W.index.get_indexer(self.D["date"]), j]

    def roll_t(self, v: np.ndarray, k: int = 252) -> np.ndarray:
        """Контроль: ряд v, циклически сдвинутый на k строк внутри своей бумаги (распределение и автокорреляция сохраняются, привязка ко времени — нет)."""
        out = np.array(v, float)
        for sel, _, _ in self.g:
            out[sel] = np.roll(np.asarray(v, float)[sel], k)
        return out

    # строка таблицы
    def m17(self, f, mask=None) -> float:
        q = pd.Series(ql(self.rv, f))
        t = pd.Series(self.tk)
        if mask is not None:
            q, t = q[mask], t[mask]
        return float(q.groupby(t.to_numpy()).mean().mean())

    def eff(self, f, b=None, mask=None) -> float:
        b = self.ens if b is None else b
        return 100 * (1 - self.m17(f, mask) / self.m17(b, mask))

    def p_dm(self, f, b=None, mask=None) -> float:
        b = self.ens if b is None else b
        if np.allclose(f, b, rtol=0, atol=0):
            return float("nan")
        L = pd.DataFrame({"date": self.D["date"], "b": ql(self.rv, b), "c": ql(self.rv, f)})
        if mask is not None:
            L = L[mask]
        return float(stats.t_nw(stats.daily_diff(L, "b", "c").to_numpy(), stats.lag_for(22))["p1"])

    def share2020(self, f, b=None) -> float:
        """Доля выигрыша М17 к базе, приходящаяся на строки 2020 года (по дате прогноза), %."""
        b = self.ens if b is None else b
        d = pd.Series(ql(self.rv, b) - ql(self.rv, f))
        n = pd.Series(self.tk).map(pd.Series(self.tk).value_counts())
        tot = float((d / n).sum())
        return float("nan") if abs(tot) < 1e-15 else 100 * float((d[~self.mask_2020] / n[~self.mask_2020]).sum()) / tot

    def row(self, tab: str, name: str, f: np.ndarray, kind: str, seeds: dict | None = None, ctrl: np.ndarray | None = None, note: str = "") -> dict:
        qb, qc = ql(self.rv, self.ens), ql(self.rv, f)
        L = pd.DataFrame({"t": self.tk, "y": self.yr, "b": qb, "c": qc})
        mb, mc = L.groupby("t")["b"].mean(), L.groupby("t")["c"].mean()
        by = (1 - L.groupby("y")["c"].mean() / L.groupby("y")["b"].mean()) * 100
        out = {"табл": tab, "ряд": name, "вид": kind, "M17_dev": float(mc.mean()), "к_ENS_%": 100 * (1 - mc.mean() / mb.mean())}
        out.update({f"{y}_%": float(by[y]) for y in YEARS})
        out.update({"лет_лучше": int((by > 1e-9).sum()), "худший_год_%": float(by.min()), "бумаг_лучше": int((mc < mb - 1e-15).sum()), "p_DM": self.p_dm(f),
                    "без_t+_2020-02…04_%": self.eff(f, mask=self.mask_spike), "без_2020_%": self.eff(f, mask=self.mask_2020),
                    "p_DM_без_2020": self.p_dm(f, mask=self.mask_2020), "доля_выигрыша_2020_%": self.share2020(f)})
        out["зёрна_%"] = "" if seeds is None else " / ".join(f"{self.eff(seeds[s], self.ens_s[s]):+.2f}" for s in SEEDS)
        out["контроль_%"] = float("nan") if ctrl is None else self.eff(ctrl)
        ok = (out["к_ENS_%"] >= 1.0 and out["лет_лучше"] >= 3 and out["худший_год_%"] >= -5 and out["бумаг_лучше"] >= 10 and out["p_DM"] < 0.10
              and seeds is not None and all(self.eff(seeds[s], self.ens_s[s]) > 0 for s in SEEDS)
              and (ctrl is None or out["контроль_%"] < 0.5 * out["к_ENS_%"]) and out["без_t+_2020-02…04_%"] > 0)
        out["R2_к_ENS"] = "да" if ok else "нет"
        out["вне_2020_плюс"] = "да" if out["без_2020_%"] > 0 else "нет"
        out["bias_ln(RV/F)"] = float(np.log(self.rv / f).mean())
        out["примечание"] = note
        return out


def by_year(v, yr) -> str:
    return " ".join(f"{y}:{x:.3g}" for y, x in pd.Series(np.asarray(v, float)).groupby(yr).mean().items())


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
