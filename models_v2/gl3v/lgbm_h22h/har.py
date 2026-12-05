"""HAR-опора (карточка H22-45): линейная HAR своей бумаги, МНК по закрытым парам шага, PIT; исключение задетых пар IRAO; «чужая бумага» (контроль).

Чистые функции над таблицей пар `pr` (панель с `rv_d0`, `rv_w0`, `rv_m0`, `ticker`, `date`) и вектором цели `y = ln(RV_{t+22} + 1e-10)`.
Коэффициенты бумаги — только по строкам обучения шага `use` (t⁺ ≤ 31.12.(Y−2), без исключённых пар); пригодна строка, где три регрессора конечны и > 0.
Меньше `MIN_ROWS` пригодных строк у бумаги или строка непригодна — запасное значение: среднее y строк `use` этой бумаги (нет строк — среднее по всем `use`).
После регистрации карточек файл не правится (ключ рядов включает его sha).
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

MIN_ROWS = 10  # как у XGBoost (`xgbtik/st7_har.py`): меньше пригодных строк — регрессии нет
REGS = ("rv_d0", "rv_w0", "rv_m0")
PARY_PATH = Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_harj/docs/plany/harj/DEFEKT/PARY.csv")
PARY_SHA = "e8336ce71a63ca6b4d9afa254e90d628eb0030cf5c8edeb2b145bf7f43f95784"
H = 22
RATIO = float(np.log(5.0))  # PRAVILO.md: |ln(close_t / close_(t−1))| > ln 5


def usable(pr: pd.DataFrame) -> np.ndarray:
    """Строки, где все три регрессора конечны и > 0."""
    x = pr[list(REGS)].to_numpy(float)
    return np.isfinite(x).all(axis=1) & (x > 0).all(axis=1)


def design(pr: pd.DataFrame) -> np.ndarray:
    """[1, ln d0, ln w0, ln m0]; на непригодных строках — заглушка (они не используются)."""
    ok = usable(pr)
    x = np.where(ok[:, None], pr[list(REGS)].to_numpy(float), 1.0)
    return np.column_stack([np.ones(len(pr)), np.log(x)])


def read_pary(path: Path = PARY_PATH) -> set:
    """Множество задетых пар {(бумага, дата t)} горизонта 22; sha256 файла обязан совпасть с записанным в карточке."""
    raw = Path(path).read_bytes()
    if path == PARY_PATH and hashlib.sha256(raw).hexdigest() != PARY_SHA:
        raise SystemExit("отказ: sha256 PARY.csv не совпал с записанным в карточке")
    t = pd.read_csv(pd.io.common.BytesIO(raw))
    t = t[t["горизонт"] == H]
    return set(zip(t["бумага"], pd.to_datetime(t["дата_t"])))


def excluded(pr: pd.DataFrame, pary: set) -> np.ndarray:
    """Булев вектор по строкам `pr`: пара (бумага, дата) задета. Все пары списка обязаны найтись в `pr` (иначе отказ)."""
    keys = list(zip(pr["ticker"], pr["date"]))
    m = np.fromiter((k in pary for k in keys), bool, len(keys))
    if int(m.sum()) != len(pary):
        raise SystemExit(f"отказ: в панели {int(m.sum())} из {len(pary)} задетых пар")
    return m


def rule_pairs(panel: pd.DataFrame) -> set:
    """Независимый пересчёт задетых пар h22 по правилу PRAVILO.md из панели (date, ticker, close): день дефектен, если |ln(close_t/close_(t−1))| > ln 5 между соседними
    строками бумаги; пара (бумага, t) задета, если цель (строка t+22) — дефектный день или он в окне 22 строк, оканчивающихся днём t. Пара требует строки цели."""
    out = set()
    for tk, g in panel.sort_values(["ticker", "date"]).groupby("ticker", sort=False):
        c, d = g["close"].to_numpy(float), g["date"].to_numpy()
        bad = np.flatnonzero(np.abs(np.diff(np.log(c))) > RATIO) + 1
        for p in bad:
            for q in {p - H, *range(p, p + 22)}:
                if 0 <= q and q + H < len(g):
                    out.add((tk, pd.Timestamp(d[q])))
    return out


def neighbor(tk: str, tickers) -> str:
    """Следующая по алфавиту бумага (по кругу) — «чужая бумага» контроля."""
    s = sorted(tickers)
    return s[(s.index(tk) + 1) % len(s)]


def fit_coefs(pr: pd.DataFrame, y: np.ndarray, use: np.ndarray) -> dict:
    """{бумага: (β или None, запасное значение)} по строкам `use`; β — МНК по пригодным строкам бумаги, None при их числе < MIN_ROWS."""
    sub, ys, A, ok = pr.iloc[use], y[use], design(pr.iloc[use]), usable(pr.iloc[use])
    glob = float(ys.mean())
    out = {}
    for tk, ix in sub.groupby("ticker").indices.items():
        sel = ix[ok[ix]]
        beta = np.linalg.lstsq(A[sel], ys[sel], rcond=None)[0] if len(sel) >= MIN_ROWS else None
        out[tk] = (beta, float(ys[ix].mean()))
    return {"coef": out, "glob": glob}


def own_pred(pr: pd.DataFrame, fc: dict) -> np.ndarray:
    """Опора каждой строки `pr` (обучение, тест — любые): β своей бумаги · регрессоры; непригодная строка или нет β — запасное значение бумаги (нет бумаги — среднее)."""
    A, ok, out = design(pr), usable(pr), np.empty(len(pr))
    for tk, ix in pr.groupby("ticker").indices.items():
        beta, fb = fc["coef"].get(tk, (None, fc["glob"]))
        out[ix] = fb
        if beta is not None:
            o = ix[ok[ix]]
            out[o] = (A[o] * beta).sum(axis=1)  # без BLAS-matmul (на macOS Accelerate он даёт ложные предупреждения)
    return out


def foreign_pred(pr: pd.DataFrame, own: np.ndarray, fb: np.ndarray) -> tuple:
    """Опора чужой бумаги (следующей по алфавиту) на ту же дату; нет строки чужой бумаги на дату — запасное значение `fb` своей. (вектор, число замен)."""
    tickers = pr["ticker"].unique()
    nb = pr["ticker"].map({t: neighbor(t, tickers) for t in tickers})
    s = pd.Series(own, index=pd.MultiIndex.from_frame(pr[["date", "ticker"]]))
    got = s.reindex(pd.MultiIndex.from_arrays([pr["date"].to_numpy(), nb.to_numpy()])).to_numpy()
    miss = np.isnan(got)
    return np.where(miss, fb, got), int(miss.sum())


def fallback_vec(pr: pd.DataFrame, fc: dict) -> np.ndarray:
    """Запасное значение для каждой строки (по бумаге)."""
    return pr["ticker"].map({t: v[1] for t, v in fc["coef"].items()}).fillna(fc["glob"]).to_numpy(float)


def support(pr: pd.DataFrame, y: np.ndarray, use: np.ndarray, mode: str) -> tuple:
    """(опора по всем строкам `pr`, мета). mode: own — своя бумага; foreign — чужая бумага; const — среднее y строк `use` (одна константа)."""
    fc = fit_coefs(pr, y, use)
    own = own_pred(pr, fc)
    fb = fallback_vec(pr, fc)
    meta = {"n_beta": sum(b is not None for b, _ in fc["coef"].values()), "n_unusable_rows": int((~usable(pr)).sum())}
    if mode == "own":
        return own, meta
    if mode == "foreign":
        v, miss = foreign_pred(pr, own, fb)
        return v, meta | {"n_foreign_missing": miss}
    if mode == "const":
        return np.full(len(pr), fc["glob"]), meta
    raise ValueError(f"режим опоры {mode!r}")
