"""Лист В15-S0: обучение S0 (dart, печатные настройки `params_h{h}.json`, перебора нет) на наборах признаков; только dev (t⁺ ≤ 31.12.2021).

Варианты (карточки S0-*): S0-0 — 234 признака матрицы диссертации как есть («с утечкой, не кандидат»); S0-1 — 23 собственных + внешние, чистые по AUDIT_S0.csv; S0-2 — только 23 собственных;
S0-3 — 23 + все 211 внешних по матрице `features_pit_v3` (дата доступности части признаков не доказана данными). Шаги и зёрна — как у действующих версий:
h22 — модель года Y на парах t⁺ ≤ 31.12.(Y−2) (`eng.make_split`, P, esy 1), n = n_json, без остановки, зёрна 42–44; h5 — модели якорей 2017, 2019, 2021 (каждая прогнозирует год якоря и следующий), зёрна 42–44.
Схема `D` (только известный ответ): fit — годы < Y−1, как `t3.core.fit_step` (воспроизводит `T3.S0.h22.s42`). Шаг — файл с ключом (Д5); готовый шаг не перезаписывается; потоков 1 на процесс.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import hashlib
import json
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from models_v2.gl3v.common import data, wf
from models_v2.gl3v.lgbm_h22n import panel as H22P
from models_v2.gl3v.lgbm_s0 import pravila as PV
from models_v2.gl3v.t3 import core, eng
from models_v2.gl3v.t3c3 import fit as f3

warnings.filterwarnings("ignore")
REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "data/regen/gl3v_lgbm/s0"
AUDIT = REPO / "docs/plany/lgbm/s0/AUDIT_S0.csv"
SEEDS, YEARS, ANCHORS = (42, 43, 44), (2017, 2018, 2019, 2020, 2021), (2017, 2019, 2021)
VARIANTS = {"S0-0": ("diss", "all"), "S0-1": ("mix", "clean"), "S0-2": ("diss", "own"), "S0-3": ("mix", "all")}
THREADS = int(os.environ.get("S0_THREADS", "1"))


def audit_clean(path: Path = AUDIT) -> list:
    """Имена внешних признаков с вердиктом pit_v3 «чист» (порядок config.json)."""
    a = pd.read_csv(path)
    return a.loc[a["в_чистом_S0"] == "да", "признак"].tolist()


def columns(root, variant: str, audit: Path = AUDIT) -> tuple:
    """(источник панели diss|mix, имена признаков в порядке config.json)."""
    src, kind = VARIANTS[variant]
    own, ext = PV.split_cols(PV.feature_cols(root))
    keep = {"all": own + ext, "own": own, "clean": own + [c for c in ext if c in set(audit_clean(audit))]}[kind]
    return src, keep


def build_panel(root, src: str, names: list, log: list | None = None) -> pd.DataFrame:
    """Панель шкалы О, date ≤ 31.12.2021 (фильтр при чтении): собственные и внешние признаки из `features_all` (diss) или внешние из `features_pit_v3` (mix); цели; медиана ≤ 2017-12-31."""
    own, ext = PV.split_cols(PV.feature_cols(root))
    base = ["rv", "close"] + [c for c in names if c not in ("rv", "close") and (src == "diss" or c in own)]
    df = H22P.read_filtered(root, H22P.DISS_REL, ["date", "ticker"] + base, log)
    if src == "mix":
        pit = H22P.read_filtered(root, H22P.PIT_REL, ["date", "ticker"] + [c for c in names if c in ext], log)
        n = len(df)
        df = df.merge(pit, on=["date", "ticker"], how="inner", validate="one_to_one")
        if len(df) != n:
            raise SystemExit("отказ: features_pit_v3 и features_all не совпадают по ключам")
    df = df[(df["date"] <= H22P.CUT) & df["ticker"].isin(data.TICKERS)].sort_values(["ticker", "date"]).reset_index(drop=True)
    df = data._add_targets(df)
    data.assert_scope(df, "dev")
    df["close_raw"] = df["close"]  # закрытие до заполнения медианой — для правила дефекта
    data._median_fill(df, [c for c in names if c != "rv"])
    return df


def defect_flag(panel: pd.DataFrame, h: int, window: int = 22, ratio: float = 5.0) -> pd.Series:
    """Пара (бумага, день t) задета дефектом (правило IRAO, `harj/DEFEKT/PRAVILO.md`, своя реализация): |ln(close_t/close_(t−1))| > ln 5 между соседними строками бумаги;
    задета, если дефектна строка цели t+h или любая из `window` строк, оканчивающихся днём t. Индекс — как у panel."""
    g = panel.groupby("ticker", sort=False)["close"]
    bad = (np.log(panel["close"] / g.shift(1)).abs() > np.log(ratio)).astype(float)
    win = bad.groupby(panel["ticker"], sort=False).transform(lambda s: s.rolling(window, min_periods=1).max())
    tgt = bad.groupby(panel["ticker"], sort=False).shift(-h).fillna(0.0)
    return (win > 0) | (tgt > 0)


def build_matrix(root, variant: str, h: int, log: list | None = None, audit: Path = AUDIT) -> tuple:
    """(pr, X, y, names): пары горизонта h шкалы О (столбец `defekt` — пара задета дефектом IRAO, исключается только из обучения); NaN и inf → 0 после медианы; цель ln(RV + 1e-10)."""
    src, names = columns(root, variant, audit)
    panel = build_panel(root, src, names, log)
    panel["defekt"] = defect_flag(panel.assign(close=panel["close_raw"]), h)
    pr = data.pairs(panel, h, "O").reset_index(drop=True)
    core.assert_no_harj(names)
    if pr["date"].max() > H22P.CUT or pr["tp"].isna().any() or pr["tp"].max() > H22P.CUT:
        raise SystemExit("отказ: в парах дата или t⁺ позже 31.12.2021 либо цель без даты")
    X = np.nan_to_num(pr[names].to_numpy(float), nan=0.0, posinf=0.0, neginf=0.0)
    return pr, X, np.log(pr["y"].to_numpy(float) + core.EPS), names


def spec_for(h: int) -> dict:
    """Спецификация шага: P-деление, esy 1, dart, n = n_json (h22: F3 — `t3c3.fit.noes_spec`; h5 и h1 — та же схема, json своего горизонта)."""
    base = f3.base_spec()
    return {**base, "boost": "dart", "ntrees": [int(core.load_params(h)["n_estimators"])]}


def params(h: int, seed: int, Y: int, threads: int = THREADS) -> dict:
    p = eng._params(spec_for(h), h, seed, Y, spec_for(h)["ntrees"][0])
    p["n_jobs"] = threads
    return p


def split_of(pr, Y: int, h: int, scheme: str) -> tuple:
    """(fit, test): P — пары t⁺ ≤ 31.12.(Y−2), тест — год Y (h22 и шаги h5 по якорям: тест — годы якоря); D — годы < Y−1."""
    if scheme == "D":
        st = wf.split(pr, Y, mode="diss")
        return st.train, st.test
    fit, _, test, _ = eng.make_split(pr, Y, spec_for(h))
    return fit, test


def test_years(Y: int, h: int, scheme: str) -> tuple:
    """Годы теста шага: h22 и схема D — Y; h5/h1 по якорю — Y и Y+1 (но не позже 2021)."""
    return (Y,) if (h == 22 or scheme == "D") else tuple(y for y in (Y, Y + 1) if y <= 2021)


def check_window(pr: pd.DataFrame, fit: np.ndarray, test: np.ndarray, Y: int, scheme: str) -> None:
    """PIT-границы шага: P — в обучении только пары с t⁺ ≤ 31.12.(Y−2); D — только даты до 1 января Y−1; тест не пересекается с обучением и не позже 2021."""
    bad = (pr.loc[fit, "date"].max() >= pd.Timestamp(Y - 1, 1, 1)) if scheme == "D" else (pr.loc[fit, "tp"].max() > pd.Timestamp(Y - 2, 12, 31))
    if bad or np.intersect1d(fit, test).size or pr.loc[test, "tp"].max() > H22P.CUT:
        raise ValueError(f"шаг {Y}: обучение выходит за границу окна или пересекается с тестом")


def fit_step(variant: str, h: int, mat: tuple, Y: int, seed: int, scheme: str = "P") -> dict:
    """Один шаг: прогноз теста (date, ticker, rv, f) и метаданные; PIT-проверка границ окна; пары дефекта IRAO — из обучения (не из оценки) при схеме P; схема D — известный ответ, без исключения."""
    pr, X, y, names = mat
    excl = scheme == "P"
    fit, _ = split_of(pr, Y, h, scheme)
    n_defect = int(pr.loc[fit, "defekt"].sum()) if excl else 0
    if excl:
        fit = fit[~pr.loc[fit, "defekt"].to_numpy()]
    yrs = test_years(Y, h, scheme)
    test = pr.index[pr["date"].dt.year.isin(yrs)].to_numpy()
    check_window(pr, fit, test, Y, scheme)
    p, t0 = params(h, seed, Y), time.time()
    m = lgb.LGBMRegressor(**p).fit(X[fit], y[fit])
    f = np.clip(np.exp(m.predict(X[test])), core.EPS, None)
    te = pr.loc[test, ["date", "ticker"]].assign(rv=pr.loc[test, "y"].to_numpy(), f=f)
    meta = {"variant": variant, "h": h, "seed": seed, "year": Y, "scheme": scheme, "n_fit": len(fit), "n_defect_removed": n_defect, "n_test": len(test), "n_inputs": len(names), "n_trees": int(m.booster_.num_trees()),
            "max_tp_fit": str(pr.loc[fit, "tp"].max().date()), "wall_s": round(time.time() - t0, 2), "lightgbm": lgb.__version__, "n_jobs": int(p["n_jobs"]), "n_nonfinite": int((~np.isfinite(f)).sum())}
    return {"test": te, "meta": meta}


def code_sha() -> str:
    h = hashlib.sha256()
    for q in (Path(__file__), Path(eng.__file__), Path(core.__file__), Path(f3.__file__), Path(data.__file__), Path(H22P.__file__)):
        h.update(hashlib.sha256(q.read_bytes()).hexdigest().encode())
    return h.hexdigest()


def data_sha(root, audit: Path = AUDIT) -> str:
    h = hashlib.sha256()
    for q in (Path(root) / H22P.DISS_REL, Path(root) / H22P.PIT_REL, data.CONFIG, audit):
        h.update(hashlib.sha256(q.read_bytes()).hexdigest().encode())
    return h.hexdigest()


def key_of(variant: str, h: int, seed: int, Y: int, scheme: str, names: list, dsha: str, code: str) -> str:
    cfg = json.dumps({"v": variant, "h": h, "seed": seed, "Y": Y, "scheme": scheme, "excl": scheme == "P", "names": names, "params": params(h, seed, Y, 1)}, sort_keys=True, default=str)
    return hashlib.sha256(f"{cfg}|{code}|{dsha}".encode()).hexdigest()


def path_of(variant: str, h: int, seed: int, Y: int, scheme: str, key: str, ext: str = "parquet", out: Path = OUT) -> Path:
    return Path(out) / f"{variant}.h{h}.{scheme}.s{seed}.y{Y}.{key[:12]}.{ext}"


def run(root, variant: str, h: int, seeds=SEEDS, budget_s: float = 540.0, scheme: str = "P", out: Path = OUT, mat=None, audit: Path = AUDIT, years=None) -> tuple:
    """Обучает недостающие шаги в пределах бюджета (возобновляемо): (готово, всего, секунд)."""
    t0, mat = time.time(), mat or build_matrix(root, variant, h, None, audit)
    names, dsha, code = mat[3], data_sha(root, audit), code_sha()
    steps = [(s, Y) for s in seeds for Y in (years or (ANCHORS if (h != 22 and scheme == "P") else YEARS))]
    done, last = 0, 0.0
    for s, Y in steps:
        key = key_of(variant, h, s, Y, scheme, names, dsha, code)
        if path_of(variant, h, s, Y, scheme, key, "parquet", out).exists():
            done += 1
            continue
        if time.time() - t0 + last > budget_s:
            continue
        t1, r = time.time(), fit_step(variant, h, mat, Y, s, scheme)
        pq, js = path_of(variant, h, s, Y, scheme, key, "parquet", out), path_of(variant, h, s, Y, scheme, key, "json", out)
        Path(out).mkdir(parents=True, exist_ok=True)
        r["test"].to_parquet(pq.with_suffix(".tmp"))
        os.replace(pq.with_suffix(".tmp"), pq)
        js.write_text(json.dumps({**r["meta"], "key": key, "code_sha": code, "data_sha": dsha}, indent=1, ensure_ascii=False))
        last, done = time.time() - t1, done + 1
        print(f"{variant} h{h} {scheme} seed={s} Y={Y} готов за {last:.0f} с", flush=True)
    return done, len(steps), time.time() - t0


def load(root, variant: str, h: int, scheme: str = "P", out: Path = OUT, audit: Path = AUDIT, seeds=SEEDS, years=None) -> tuple:
    """({зерно: кадр date, ticker, rv, f}, мета шагов); нет шага с текущим ключом — отказ."""
    src, names = columns(root, variant, audit)
    dsha, code, frames, metas = data_sha(root, audit), code_sha(), {}, []
    for s in seeds:
        parts = []
        for Y in (years or (ANCHORS if (h != 22 and scheme == "P") else YEARS)):
            key = key_of(variant, h, s, Y, scheme, names, dsha, code)
            pq = path_of(variant, h, s, Y, scheme, key, "parquet", out)
            if not pq.exists():
                raise SystemExit(f"отказ: нет шага {variant} h{h} seed={s} Y={Y} с текущим ключом — обучить командой --fit")
            parts.append(pd.read_parquet(pq))
            metas.append(json.loads(path_of(variant, h, s, Y, scheme, key, "json", out).read_text()))
        frames[s] = pd.concat(parts, ignore_index=True).sort_values(["date", "ticker"]).reset_index(drop=True)
        if frames[s]["date"].max() > H22P.CUT:
            raise SystemExit(f"отказ: ряд {variant} seed={s} содержит дату позже {H22P.CUT.date()}")
    return frames, metas
