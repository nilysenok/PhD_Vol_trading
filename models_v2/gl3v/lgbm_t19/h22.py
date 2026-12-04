"""h22 (H22-11.ENS, H22-18.ENSK1): F3 (NOES) и MON (M22) шага 2019 обучаются заново (обучение t⁺ ≤ 2017-12-31, n_json деревьев, остановки нет), история 2017–2018 для слоёв — сохранённые dev-ряды (строки date < 2019-01-01).

Слои — функции `lgbm_h22c.env.Env` / `lgbm_h22g.run.series_of` без правки; параметры w, κ, β, γ и 8 коэффициентов календаря заморожены на 2018-12-31 (`calib.frozen_pairs`, `calib.freeze_matrix`).
`freeze=False` — размороженный общий конвейер (известный ответ). K1: свод и реестр < 2019-12-31, бары `begin` < 2019-12-31; единицы VTBR (цены баров скорректированы провайдером ×5000) — константа, строка 2024 года не читается.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from models_v2 import daily as DL
from models_v2.gl3v.lgbm_h22a import anchors, load
from models_v2.gl3v.lgbm_h22c import cal
from models_v2.gl3v.lgbm_h22g import frame as Fr, run as Rg, window as WG
from models_v2.gl3v.lgbm_h22k import events as EVT, layer
from models_v2.gl3v.lgbm_h22k import window as WK
from models_v2.gl3v.lgbm_t19 import calib, cut
from models_v2.gl3v.t3 import c2core, c2final
from models_v2.gl3v.t3c3 import fit as c3
from models_v2.gl3v.t3c11 import fit as c11
from models_v2.gl3v.t3c11 import spec as S11
from models_v2.gl3v.t4k1 import events as K

OUT = Path(__file__).resolve().parents[3] / "data/regen/gl3v_lgbm/t19"
FIT_END = pd.Timestamp("2017-12-31")
SAVED_F3 = "data/regen/gl3v/T3/T3c3.F3.h22.s0.parquet"
FUTURE = pd.Timestamp("2099-01-01")
UNITS_CONST = {"VTBR": 5000.0}  # консолидация 5000:1, цены баров скорректированы; дата консолидации не читается (> 2019-12-30): все события окна — «до»


def spec_nj() -> dict:
    sp = c3.noes_spec()
    return {**sp, "hp": {**sp["hp"], "n_jobs": cut.THREADS}}


def prepare_models(ext: Path = cut.EXT, log: list | None = None) -> tuple:
    """(pr, X, y, off, valid, cols) h22 (mix_med) с предикатом даты."""
    with cut.source(ext) as sh:
        inp = c2core.matrix2(22, spec_nj()["feat"], "ln", "dev")
    if log is not None:
        log.extend(sh.calls)
    cut.check_max(inp[0], ("date", "tp"), "пары h22")
    return inp


def fit_problems(pr: pd.DataFrame, Y: int = cut.Y_TEST) -> list:
    """Обучение шага 2019: пары с t⁺ ≤ 2017-12-31; блок 2018 в обучении не участвует."""
    from models_v2.gl3v.t3 import eng
    fit, es, test, _ = eng.make_split(pr, Y, spec_nj())
    bad = []
    if len(fit) and pr.loc[fit, "tp"].max() > FIT_END:
        bad.append("обучение: пара с t⁺ после 2017-12-31")
    if set(fit) & set(es):
        bad.append("блок 2018 в обучении")
    return bad


def train_seed(seed: int, ext: Path = cut.EXT, out: Path = OUT, prep: tuple | None = None, log: list | None = None) -> str:
    """F3 (NOES) и MON (M22) шага 2019, зерно seed → parquet (date, ticker, rv, f, part)."""
    pq = out / f"h22.t19.s{seed}.parquet"
    if pq.exists():
        return "cached"
    pr, X, y, _, _, cols = prep or prepare_models(ext, log)
    bad = fit_problems(pr)
    if bad:
        raise RuntimeError(f"протокол T19: {bad}")
    sp = spec_nj()
    a = c3.fit_noes(pr, X, y, cut.Y_TEST, sp, seed)
    b = c11.fit_step(pr, X, y, cut.Y_TEST, sp, seed, S11.cfg_of("M22"), cols)
    df = pd.concat([a["test"].assign(part="f3"), b["test"].assign(part="mon")], ignore_index=True)
    cut.check_max(df, ("date",), "ряды h22")
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(pq.with_suffix(".tmp"))
    pq.with_suffix(".tmp").replace(pq)
    pq.with_suffix(".json").write_text(json.dumps({"seed": seed, "limit": str(cut.LIMIT.date()), "meta": {"f3": a["meta"], "mon": b["meta"]}}, indent=1, default=float))
    return "done"


def read_panel(ext: Path, log: list | None = None) -> pd.DataFrame:
    """RV 17 бумаг, `date < 2019-12-31` (предикат при чтении)."""
    P = cut.read_dated(Path(ext) / load.PANEL, ["date", "ticker", "rv"], log=log)
    P = P[P["ticker"].isin(load.TICKERS)]
    if set(P["ticker"]) != set(load.TICKERS):
        raise SystemExit("отказ: в панели не все 17 бумаг")
    return P


def history(ext: Path, rel: str, until: pd.Timestamp, log: list | None = None) -> pd.DataFrame:
    return cut.read_dated(Path(ext) / rel, ["date", "ticker", "rv", "f"], until=until, log=log)


def fresh(out: Path = OUT) -> dict:
    """{зерно: {f3 | mon: кадр 2019}} из обученных рядов."""
    res = {}
    for s in cut.SEEDS:
        df = pd.read_parquet(out / f"h22.t19.s{s}.parquet")
        res[s] = {p: df[df["part"] == p][["date", "ticker", "rv", "f"]].reset_index(drop=True) for p in ("f3", "mon")}
    return res


def build_frame(ext: Path, P: pd.DataFrame, fr: dict | None, log: list | None = None) -> pd.DataFrame:
    """Кадр: F3 и MON (геометрическое среднее зёрен) — 2017–2018 из сохранённых dev-рядов, 2019 — из `fr` (None — из сохранённых, размороженный известный ответ)."""
    until = cut.LIMIT if fr is None else pd.Timestamp("2019-01-01")
    f3 = history(ext, SAVED_F3, until, log)
    if fr is not None:
        f3 = pd.concat([f3, c2final.geo([fr[s]["f3"] for s in cut.SEEDS])], ignore_index=True)
    A = anchors.pairs_of(anchors.roll_anchors(P))
    D = f3.rename(columns={"f": "f3"}).merge(A.drop(columns="rv"), on=["date", "ticker"], how="left", validate="one_to_one")
    D = D[D["tp"].notna()]  # последние 22 сессии года: цель за границей чтения — строки вне оценки
    if D["tp"].max() > cut.LAST or not np.allclose(D["rv"], D["y"], rtol=1e-12):
        raise SystemExit("отказ: кадр h22: t⁺ позже 2019-12-30 или факт ≠ RV панели")
    D = D[D["rv"] > 0].sort_values(["date", "ticker"]).reset_index(drop=True)
    idx = pd.MultiIndex.from_frame(D[["date", "ticker"]])
    for s in cut.SEEDS:
        h = history(ext, WG.MON_DEV.format(s), until, log)
        if fr is not None:
            h = pd.concat([h, fr[s]["mon"]], ignore_index=True)
        v = h.set_index(["date", "ticker"])["f"].reindex(idx).to_numpy()
        if not np.isfinite(v).all():
            raise SystemExit("отказ: ключи ряда MON не совпали с рядом F3")
        D[f"m{s}"] = np.exp(np.mean([np.log(v)], axis=0))
    D["mon"] = np.exp(np.mean([np.log(D[f"m{s}"]) for s in cut.SEEDS], axis=0))
    D["yr"] = D["date"].dt.year
    cut.check_max(D, ("date", "tp"), "кадр h22")
    return D


def calendar(ext: Path, log: list | None = None) -> tuple:
    """(дни торгов, экспирации) с датой < 2019-12-31 (построчный предикат при чтении, как `lgbm_h22g.frame.read_calendar`)."""
    paths = [Path(ext) / WG.CAL_DAYS, Path(ext) / WG.CAL_EXPS]
    d = Fr._read_csv_until(paths[0], cut.LIMIT, True, parse_dates=["date"])
    d["known_from"] = pd.to_datetime(d["date"].dt.year.astype(str) + "-01-01")
    e = Fr._read_csv_until(paths[1], cut.LIMIT, True, parse_dates=["date", "known_from", "known_to"])
    e[["known_from", "known_to"]] = e[["known_from", "known_to"]].apply(pd.to_datetime)
    if log is not None:
        log += [{"file": str(p), "until": str(cut.LIMIT.date())} for p in paths]
    return d.reset_index(drop=True), e.reset_index(drop=True)


class Env(Fr.FullEnv):
    """Среда слоёв на кадре ≤ 2019-12-30; freeze=True: пары слоёв и коэффициенты календаря заморожены на 2018-12-31."""

    def __init__(self, D, P, days, exp, freeze: bool = True):
        super().__init__(D, P, days, exp)
        if freeze:
            fp = calib.frozen_pairs(D["date"].to_numpy("datetime64[ns]"), D["tp"].to_numpy("datetime64[ns]"), D["rv"].to_numpy())
            self.C.pr, self.pr = fp, fp
            M = calib.freeze_matrix(cal.coef_matrix(self.X, exp, self.dates_u), self.dates_u)
            self.coef = cal.coef_by_date(M, self.tcat)[self.codes]


def ens(D: pd.DataFrame, P: pd.DataFrame, days, exp, freeze: bool = True) -> tuple:
    """(среда, ряд ENS по строкам кадра): ½ ln F3 + ½ ln MON → срез → пол → потолок → календарь."""
    e = Env(D, P, days, exp, freeze)
    return e, Rg.series_of(WG.CANDS["H22-11.ENS"], e)["ENS"]


def load_events(ext: Path, log: list | None = None) -> pd.DataFrame:
    """Свод Д8 (строгий набор): реестр < 2019-12-31; единицы — `t4k1.events.fix_units`, дата консолидации VTBR задана константой."""
    ev, _ = EVT.stream_svod(ext, cut.LIMIT)
    src = EVT.stream_sverka(ext, cut.LIMIT)
    ev = K.strict_set(ev, K.aggregator_only(K.source_rows(chitat=lambda: src, read_end=cut.LIMIT)))
    fac = [(t, FUTURE, k) for t, k in UNITS_CONST.items()]
    if len(ev) and pd.to_datetime(ev["record_date"]).max() > cut.LAST:
        raise cut.CutError("свод: реестр позже 2019-12-30")
    return K.fix_units(ev.assign(dps_raw=ev["dps"]), fac)


def closes(ext: Path, log: list | None = None) -> pd.DataFrame:
    """Закрытие основной сессии (ticker, date, close): бары `begin < 2019-12-31` (предикат pyarrow)."""
    out = []
    for t in load.TICKERS:
        p = Path(ext) / WK.BARS_REL.format(t)
        b = ds.dataset(p).to_table(columns=["begin", "close"], filter=ds.field("begin") < cut.LIMIT.to_pydatetime()).to_pandas()
        if len(b) and b["begin"].max() >= cut.LIMIT:
            raise cut.CutError(f"{t}: бар за границей чтения")
        m = DL.main_session(b.sort_values("begin"))
        c = m.groupby(m["begin"].dt.normalize())["close"].last()
        out.append(pd.DataFrame({"ticker": t, "date": c.index, "close": c.to_numpy(float)}))
        if log is not None:
            log.append({"file": WK.BARS_REL.format(t), "max_begin": str(b["begin"].max())})
    return pd.concat(out, ignore_index=True)


def g2(ext: Path, e: Env, P: pd.DataFrame, log: list | None = None) -> np.ndarray:
    """g² слоя K1 по строкам кадра (события с объявлением ≤ d, цена P_d, дата цели по календарю на d)."""
    evg = EVT.with_gap(load_events(ext, log), np.unique(P["date"].to_numpy("datetime64[ns]")))
    tp = layer.target_rows(e.days, e.dates_u, e.codes)
    D = e.D
    return layer.g2_rows(D["date"].to_numpy("datetime64[ns]"), D["ticker"].to_numpy(), tp, evg, closes(ext, log))
