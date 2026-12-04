"""h22 (H22-11.ENS, H22-18.ENSK1): F3 (NOES) и MON (M22) шага 2019 обучаются заново (обучение t⁺ ≤ 2017-12-31, n_json деревьев, остановки нет), история 2017–2018 для слоёв — сохранённые dev-ряды (строки date < 2019-01-01).

Слои — функции `lgbm_h22c.env.Env` / `lgbm_h22g.run.series_of` без правки; параметры w, κ, β, γ и 8 коэффициентов календаря заморожены на 2018-12-31 (`calib.frozen_pairs`, `calib.freeze_matrix`).
`freeze=False` — размороженный общий конвейер (известный ответ). K1 — `k1.py`.
В10-T19b: кадр — все строки 2019 года (4 284); якоря и рыночные ряды — по панели ≤ 2019-12-30, t⁺ и факт строк — по панели с целью (RV ≤ 2020-02-10, только `anchors_with_targets`).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22a import anchors, load
from models_v2.gl3v.lgbm_h22c import cal
from models_v2.gl3v.lgbm_h22g import frame as Fr, run as Rg, window as WG
from models_v2.gl3v.lgbm_t19 import calib, cut
from models_v2.gl3v.t3 import c2core, c2final
from models_v2.gl3v.t3c3 import fit as c3
from models_v2.gl3v.t3c11 import fit as c11
from models_v2.gl3v.t3c11 import spec as S11

OUT = Path(__file__).resolve().parents[3] / "data/regen/gl3v_lgbm/t19"
FIT_END = pd.Timestamp("2017-12-31")
SAVED_F3 = "data/regen/gl3v/T3/T3c3.F3.h22.s0.parquet"


def spec_nj() -> dict:
    sp = c3.noes_spec()
    return {**sp, "hp": {**sp["hp"], "n_jobs": cut.THREADS}}


def prepare_models(ext: Path = cut.EXT, log: list | None = None) -> tuple:
    """(pr, X, y, off, valid, cols) h22 (mix_med) с предикатом даты."""
    with cut.source(ext) as sh:
        inp = c2core.matrix2(22, spec_nj()["feat"], "ln", "dev")
    if log is not None:
        log.extend(sh.calls)
    cut.check_pairs(inp[0], "пары h22")
    cut.check_n_test(inp[0], "пары h22")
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


def read_targets(ext: Path, log: list | None = None) -> pd.DataFrame:
    """RV панели в (2019-12-30; 2020-02-10] — ТОЛЬКО цель строк 2019 года (`anchors.pairs_of`); в якоря, рыночные ряды и признаки не идёт."""
    return cut.read_target_ext(Path(ext) / load.PANEL, log)


def history(ext: Path, rel: str, until: pd.Timestamp, log: list | None = None) -> pd.DataFrame:
    return cut.read_dated(Path(ext) / rel, ["date", "ticker", "rv", "f"], until=until, log=log)


def fresh(out: Path = OUT) -> dict:
    """{зерно: {f3 | mon: кадр 2019}} из обученных рядов."""
    res = {}
    for s in cut.SEEDS:
        df = pd.read_parquet(out / f"h22.t19.s{s}.parquet")
        res[s] = {p: df[df["part"] == p][["date", "ticker", "rv", "f"]].reset_index(drop=True) for p in ("f3", "mon")}
    return res


def anchors_with_targets(P: pd.DataFrame, ext_rows: pd.DataFrame) -> pd.DataFrame:
    """Якоря am, ag — по панели P (date ≤ 2019-12-30, строго по день d); t⁺ и факт y — по панели с целью (P + `ext_rows`, `anchors.pairs_of`). RV после 2019-12-30 входит только в tp и y."""
    cut.check_panel(P)
    cut.check_target(ext_rows, ("date",), "строки цели")
    A = anchors.roll_anchors(P).drop(columns="rv")
    Pt = pd.concat([P[cut.TARGET_COLS], ext_rows[cut.TARGET_COLS]], ignore_index=True).sort_values(["ticker", "date"]).reset_index(drop=True)
    T = anchors.pairs_of(Pt)[["date", "ticker", "tp", "y"]]
    return A.merge(T, on=["date", "ticker"], how="left", validate="one_to_one")


def build_frame(ext: Path, P: pd.DataFrame, fr: dict | None, log: list | None = None, ext_rows: pd.DataFrame | None = None) -> pd.DataFrame:
    """Кадр: F3 и MON (геометрическое среднее зёрен) — 2017–2018 из сохранённых dev-рядов, 2019 — из `fr` (None — из сохранённых, размороженный известный ответ).

    Строки — все пары с датой d ≤ 2019-12-30 (4 284 в 2019 году); `ext_rows` — цель последних 22 сессий (RV ≤ 2020-02-10). Строка без t⁺ в пределах цели — отказ.
    """
    until = cut.LIMIT if fr is None else pd.Timestamp("2019-01-01")
    f3 = history(ext, SAVED_F3, until, log)
    if fr is not None:
        f3 = pd.concat([f3, c2final.geo([fr[s]["f3"] for s in cut.SEEDS])], ignore_index=True)
    A = anchors_with_targets(P, read_targets(ext, log) if ext_rows is None else ext_rows)
    D = f3.rename(columns={"f": "f3"}).merge(A, on=["date", "ticker"], how="left", validate="one_to_one")
    if D["tp"].isna().any():
        raise SystemExit(f"отказ: кадр h22: {int(D['tp'].isna().sum())} строк без t⁺ в пределах {cut.TARGET_LAST.date()}")
    cut.check_pairs(D, "кадр h22")
    if not np.allclose(D["rv"], D["y"], rtol=1e-12):
        raise SystemExit("отказ: кадр h22: факт ≠ RV панели дня t⁺")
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
    cut.check_pairs(D, "кадр h22")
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
