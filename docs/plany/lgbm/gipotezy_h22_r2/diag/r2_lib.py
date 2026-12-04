"""Общая часть диагностики листа В4-H22R2 (LightGBM h22, второй набор гипотез). Только dev: t⁺ ≤ 31.12.2021. Обучений бустинга нет.

Кадр, защита окна, счётчик закрытых пар и строка таблицы — из диагностики первого набора (`gipotezy_h22/diag/diag_h22.py`, только импорт).
Добавлено: принятый ряд «срез → пол» (S3), рыночные ряды по дате, PIT-выбор по нескольким вариантам, строка «к F3 и к S3».
Все числа — «потолок / диагностика»: варианты просмотрены на том же dev.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path.insert(0, str(HERE.parents[1] / "gipotezy_h22" / "diag"))
import diag_h22 as M  # noqa: E402
import diag_ryady as MR  # noqa: E402

CUT = M.CUT
S3_REL = "data/regen/gl3v_lgbm/h22a/F3_S3.h22.dev.parquet"
M17_S3_DEV = 0.500606  # docs/plany/lgbm/rezultat/H22A/H22A_DEV.csv, proverka/H22A/VERIFY_H22A.md
UPR = "data/regen/gl3v/UPR10/"
T3 = MR.T3
YEARS = range(2017, 2022)
GW9 = (0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0)  # сетка w среза по карточке H22-5 (девять точек, как у листа H22A)


def read_series(rel: str, D: pd.DataFrame) -> np.ndarray:
    """Ряд f по ключам кадра; отказ, если в файле дата позже 30.11.2021 (не dev-ряд h22)."""
    d = pd.read_parquet(M.src(rel))
    if pd.to_datetime(d["date"]).max() > pd.Timestamp("2021-11-30"):
        raise SystemExit(f"отказ: {rel} — дата позже 30.11.2021")
    v = d.set_index(["date", "ticker"])["f"].reindex(pd.MultiIndex.from_frame(D[["date", "ticker"]])).to_numpy()
    if not np.isfinite(v).all():
        raise SystemExit(f"отказ: {rel} — ключи не совпали с кадром")
    return v


def layers(C, D: pd.DataFrame, v: np.ndarray) -> np.ndarray:
    """Слои карточки H22-2 на произвольном ряду: срез к m252 (w PIT, сетка GW9), затем пол κ·g504 (κ PIT). Параметры под ряд не подбираются."""
    g5, a2 = np.nan_to_num(D["g504"].to_numpy(), nan=0.0), D["m252"].to_numpy()
    Dv = D.assign(_v=v)
    w = C.pit(lambda ww: M.xs(Dv, a2, ww, "_v"), GW9)
    x = M.xs(Dv, a2, w, "_v")
    k = C.pit(lambda kk: np.maximum(x, kk * g5), M.GK)
    return np.maximum(x, k * g5)


def frame():
    """Кадр dev первого набора + S3 (проверенный ряд листа H22A) + S3 по зёрнам (тем же правилом слоёв) + рыночные ряды."""
    D = M.frame()
    if D["tp"].max() > CUT or D["date"].max() > CUT:
        raise SystemExit("отказ: строка с t⁺ > 31.12.2021")
    C = M.Ctx(D)
    D["s3"] = read_series(S3_REL, D)
    if np.abs(np.log(layers(C, D, D["f"].to_numpy()) / D["s3"])).max() > 1e-9:
        raise SystemExit("S3 из файла ≠ S3 правилом карточки H22-2")
    for s in M.SEEDS:
        D[f"s3_{s}"] = layers(C, D, D[f"s{s}"].to_numpy())
    P = M.panel()
    M.READ.pop()
    X = market(P)
    for c in X.columns:
        D["mk_" + c] = D["date"].map(X[c]).to_numpy()
    return D, C, P, X


def market(P: pd.DataFrame) -> pd.DataFrame:
    """Рыночные ряды по дате d (все — только по RV дней ≤ d): x — среднее ln RV по бумагам; s5, s22, s66 — средние x за 5, 22, 66 дат;
    L252, L504, L1008 — долгий рыночный уровень (среднее x, то есть ln геометрического среднего рыночной RV); mxW — максимум s5 за W дат;
    dev — отклонение x от среднего x за 22 предыдущие даты (для календарных коэффициентов)."""
    q = P[P["rv"] > 0].assign(lr=lambda t: np.log(t["rv"]))
    g = q.groupby("date")["lr"]
    X = pd.DataFrame({"x": g.mean(), "n": g.size()}).sort_index()
    X["s5"], X["s22"], X["s66"] = X["x"].rolling(5).mean(), X["x"].rolling(22).mean(), X["x"].rolling(66).mean()
    for W, mp in ((252, 126), (504, 126), (1008, 504)):
        X[f"L{W}"] = X["x"].rolling(W, min_periods=mp).mean()
    for W in (22, 66, 126):
        X[f"mx{W}"] = X["s5"].rolling(W).max()
    X["dev"] = X["x"] - X["x"].shift(1).rolling(22).mean()
    return X


def mk_part(D: pd.DataFrame, col) -> np.ndarray:
    """Рыночная часть ряда: среднее ln F по бумагам даты."""
    v = np.log(D[col]) if isinstance(col, str) else pd.Series(np.log(col), index=D.index)
    return v.groupby(D["date"]).transform("mean").to_numpy()


def pit_idx(C, cols: list) -> np.ndarray:
    """Номер варианта с минимальным средним QLIKE закрытых пар (t⁺ ≤ d); меньше MINP пар — вариант 0 (обязан быть «без изменения»). Ничья — меньший номер."""
    S = np.column_stack([C.csum(M.ql(C.D["rv"], f)) for f in cols])
    return np.where(C.n >= M.MINP, np.argmin(S, axis=1), 0)


def pit_pick(C, cols: list) -> tuple:
    i = pit_idx(C, cols)
    return np.column_stack(cols)[np.arange(len(i)), i], i


def by_year(v, D) -> str:
    return " ".join(f"{y}:{x:.2f}" for y, x in pd.Series(np.asarray(v, float)).groupby(D["yr"].to_numpy()).mean().items())


def row2(C, name: str, f: np.ndarray, kind: str, note: str = "", bases=("f", "s3")) -> dict:
    """Строка: эффект кандидата к F3 и к S3 (М17, годы, бумаги, p DM NW лаг 21 односторонний) — тем же кодом, что первый набор."""
    out = {"ряд": name, "вид": kind}
    for b, tag in zip(bases, ("F3", "S3")):
        r = C.row(name, f, kind, base=b)
        out["M17_dev"] = r["M17_dev"]
        out[f"к_{tag}_%"] = r["эффект_%"]
        for y in YEARS:
            out[f"к_{tag}_{y}_%"] = r[f"эфф_{y}_%"]
        out[f"к_{tag}_лет"], out[f"к_{tag}_худший_%"], out[f"к_{tag}_бумаг"], out[f"к_{tag}_p"] = r["лет_лучше"], r["худший_год_%"], r["бумаг_лучше"], r["DM_NW_p1"]
    out["R2_к_S3_(а)-(г)"] = "да" if (out["к_S3_%"] >= 1.0 and out["к_S3_лет"] >= 3 and out["к_S3_худший_%"] >= -5 and out["к_S3_бумаг"] >= 10 and out["к_S3_p"] < 0.10) else "нет"
    out["bias_ln(RV/F)"] = float(np.log(C.D["rv"] / f).mean())
    out["примечание"] = note
    return out


def seeds_vs(C, make, base_fmt: str = "s3_{}") -> str:
    """Условие (д): кандидат, построенный на зерне, против базы того же зерна; строка эффектов по трём зёрнам."""
    out = []
    for s in M.SEEDS:
        b = base_fmt.format(s)
        out.append(C.row("", make(b), "", base=b)["эффект_%"])
    return " / ".join(f"{x:+.2f}" for x in out)


def shift_mk(D: pd.DataFrame, base: str, new_mk: np.ndarray) -> np.ndarray:
    """Заменить рыночную часть ряда base на new_mk (на дату), относительная часть сохраняется; где new_mk не определена — ряд не меняется."""
    mk = mk_part(D, base)
    return np.exp(np.log(D[base].to_numpy()) + (np.where(np.isfinite(new_mk), new_mk, mk) - mk))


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
