"""Слой В2 (Z07, лист круга 4, карточка К07): множители сессий выходного дня по бумагам.

Ячейка (vyh_d, vyh_tp) и общий множитель ячейки — как в слое В (`pravila_v.mnozhiteli`: среднее rv/f известных строк, вес строки 1/(P·n бумаги), стягивание к единице n/(n + 30)).
Множитель бумаги: m_бумаги = m_общ + n_б/(n_б + 30)·(m_своё − m_общ), где m_своё — среднее rv/f известных строк бумаги в ячейке, n_б — их число;
нет известных строк бумаги в ячейке — m_общ. Строка известна на дату d, если её `tp` ≤ d (`smes.chislo_izvestnyh`). Ячейка (0,0) не меняется.
"""
from __future__ import annotations

import numpy as np

from . import pravila_v as V, smes as S

K_STYAG_B = 30


def styanut(m_obshch, m_svoj, n_b, k: float = K_STYAG_B) -> np.ndarray:
    """m_общ + n_б/(n_б + k)·(m_своё − m_общ); при n_б = 0 — m_общ (m_своё не определён)."""
    m_obshch, m_svoj, n_b = (np.asarray(x, float) for x in (m_obshch, m_svoj, n_b))
    lam = n_b / (n_b + k)
    return m_obshch + lam * (np.where(n_b > 0, m_svoj, m_obshch) - m_obshch)


def mnozhiteli_bumag(ti, date, tp, rv, f, yach, k: float = V.K_STYAG, kb: float = K_STYAG_B):
    """Слой В2: (m_бумаги, n_б, m_общ) на строку — число известных строк бумаги в ячейке на дату строки; вне ячеек 1 и 0."""
    m_ob, _ = V.mnozhiteli(ti, date, tp, rv, f, yach, k)
    ti, rv, f, yach = (np.asarray(x) for x in (ti, rv, f, yach))
    date, tp = np.asarray(date, "datetime64[ns]"), np.asarray(tp, "datetime64[ns]")
    nt = int(ti.max()) + 1 if len(ti) else 0
    m, nb = m_ob.copy(), np.zeros(len(rv), int)
    r = rv / f
    for c in (1, 2, 3):
        idx = np.flatnonzero(yach == c)
        if not len(idx):
            continue
        o = idx[np.argsort(tp[idx], kind="stable")]
        one = np.zeros((len(o) + 1, nt))
        one[np.arange(1, len(o) + 1), ti[o]] = 1.0
        N, Sr = np.cumsum(one, axis=0), np.cumsum(one * np.r_[0.0, r[o]][:, None], axis=0)
        cnt = S.chislo_izvestnyh(tp[o], date[idx])
        row = np.arange(len(idx))
        n_i, s_i = N[cnt][row, ti[idx]], Sr[cnt][row, ti[idx]]
        with np.errstate(invalid="ignore", divide="ignore"):
            svoj = np.where(n_i > 0, s_i / np.maximum(n_i, 1.0), 1.0)
        m[idx] = styanut(m_ob[idx], svoj, n_i, kb)
        nb[idx] = n_i.astype(int)
    return m, nb, m_ob
