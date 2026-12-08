"""Варианты Лп, Лб, Л+ (Z13, карточка К12): поправка на разброс ошибок по ошибкам ИТОГОВОЙ цепочки Г7п; множитель умножает готовый прогноз последним.

Лп — слой Л круга 8 (`pravila_l.mnozhiteli_l`), но f = Г7п (после слоёв выходных сессий, ДК и В4): множитель exp(0,5·(σ²_d − σ̄²_d)), только известные строки (`tp` ≤ d), центр — расширяющееся среднее, полураспад 22 даты, до 126 известных дат — 1.
Лб — по бумагам: σ²_i = 0,5·σ²_i(своё) + 0,5·σ²(общее), σ̄²_i — так же с равными весами; «своё» — на известных строках одной бумаги с центром — средним ошибок бумаги; бумага без известных строк — множитель Лп.
Л+ — множитель Лп, заменённый на max(1, множитель): поправка только вверх. Контроль (к2): множитель по датам циклически сдвинут на 250 дат (для Лб — все бумаги сразу).
"""
from __future__ import annotations

import numpy as np

from . import pravila_l as PL

DOLYA_OBSHCHEJ = 0.5  # доля общей оценки в σ² бумаги (мутация «без общей половины» — 0)
NIZ = 1.0  # Л+: множитель не ниже единицы


def ogranichit_snizu(m):
    """Л+: max(1, m) (мутация «без ограничения снизу» — подмена на тождественную)."""
    return np.maximum(NIZ, m)


def mnozhiteli_lp(date, tp, rv, f, sdvig: int = 0) -> dict:
    """Лп: `pravila_l.mnozhiteli_l` на ошибках ln(rv/f) итоговой цепочки (f — прогноз Г7п)."""
    return PL.mnozhiteli_l(date, tp, rv, f, sdvig)


def mnozhiteli_lplus(date, tp, rv, f, sdvig: int = 0) -> dict:
    """Л+: множитель Лп (по тем же ошибкам) не ниже единицы; ключи как у Лп. Сдвиг контроля и max перестановочны."""
    r = mnozhiteli_lp(date, tp, rv, f, sdvig)
    md = ogranichit_snizu(r["m_date"])
    return r | dict(m_date=md, m=md[r["dj"]])


def _svoi(tk, w, ek, nt) -> np.ndarray:
    """σ² по бумагам: Σ w·(e − ē_i)² / Σ w по известным строкам бумаги (tk — номер бумаги), ē_i — среднее ошибок бумаги; NaN — известных строк у бумаги нет."""
    cn = np.bincount(tk, minlength=nt).astype(float)
    ebi = PL.centr(np.bincount(tk, ek, nt), np.maximum(cn, 1.0))
    sw, swe, swe2 = (np.bincount(tk, x, nt) for x in (w, w * ek, w * ek * ek))
    return np.where(cn > 0, (swe2 - 2.0 * ebi * swe + ebi * ebi * sw) / np.where(cn > 0, sw, 1.0), np.nan)


def _smes(svoe, obshchee):
    """0,5·своё + 0,5·общее; бумага без своих строк — общее."""
    d = DOLYA_OBSHCHEJ
    return np.where(np.isfinite(svoe), (1.0 - d) * np.nan_to_num(svoe) + d * obshchee, obshchee)


def mnozhiteli_lb(date, tp, rv, f, tid, sdvig: int = 0) -> dict:
    """Лб: множитель на строку m (n,) и по (дата, бумага) M (T, nt); σ² (s2) и σ̄² (sb2) — (T, nt); `tid` — номер бумаги строки. `sdvig` > 0 — контроль: M циклически сдвинут по датам."""
    D, dj, nk, o, cnt, e, n, c1 = PL._izvestnye(date, tp, rv, f)
    tid = np.asarray(tid, int)
    nt, T, djo, to = int(tid.max()) + 1, len(D), dj[o], tid[o]
    s2, sb2, M = np.full((T, nt), np.nan), np.full((T, nt), np.nan), np.ones((T, nt))
    for j in range(T):
        k = int(cnt[j])
        if k == 0 or nk[j] < PL.MIN_DAT:
            continue
        ek, tk, eb = e[:k], to[:k], float(PL.centr(c1[j], n[j]))
        w = 0.5 ** (np.asarray(PL.vozrast(j, djo[:k], k), float) / PL.POLURASPAD)
        s2[j] = _smes(_svoi(tk, w, ek, nt), PL._kvadraty(w, ek, eb))
        sb2[j] = _smes(_svoi(tk, np.ones(k), ek, nt), PL._kvadraty(np.ones(k), ek, eb))
        M[j] = PL.mnozhitel(s2[j], sb2[j])
    if sdvig:
        M = np.roll(M, sdvig, axis=0)
    return dict(m=M[dj, tid], M=M, s2=s2, sb2=sb2, nk=nk, D=D, dj=dj)
