"""Слой Уст (Z23, карточка К16): устойчивые веса ансамбля — из выборки оценки весов и отбора рядов всех правил ансамбля исключаются прошлые строки со скачком.

Строка отмечена, если rv > 4·P1 этой строки (строгое «больше»; P1 — равные веса в логарифмах по пулу строки после слоя Д; rv известен, когда tp ≤ d, а в оценку на дату d входят только такие строки).
Исключение — в оценке весов P2 ×4 (общие), P3, P2с (общие и свои), в отборе P4 ×2 (средняя потеря по сохранённым известным строкам бумаги); A2 и P1 весов не имеют; P-мета в ансамбль не входит.
Окно P2 (504 последних известных строк бумаги) берётся до исключения. Итог оценивается обычным QLIKE по всем строкам: `maska_itoga` не отбрасывает ничего. Э⁰ (ряды без g²) применяет те же веса.
Реализация — подкласс `pravila_p.Pul`, подставляемый на время вызова `pravila_ea.pravila` (контекст `ust`); общий код не правится. Режимы: `net` (ничего не исключается — обязан совпадать с `pravila_ea.pravila`; веса записываются),
`skachki` (Уст), `sluchaj` (контроль: то же число случайных строк, зерно 20261209). Мутации — функции-крючки: `maska_skachkov`, `maska_itoga`.
"""
from __future__ import annotations

from contextlib import contextmanager

import numpy as np

from . import metr, pravila_p as PP, pravila_p3 as P3
from .smes import po_bumagam

POROG, SEED = 4.0, 20261209
_PUL, _VESA_P3, _VESA_P2S = PP.Pul, P3.vesa_p3, P3.vesa_p2s


def maska_skachkov(rv, p1) -> np.ndarray:
    """Строки со скачком: rv > 4·P1 (мутация (в) — другой ряд или будущая строка вместо P1 и rv строки)."""
    return np.asarray(rv, float) > POROG * np.asarray(p1, float)


def maska_itoga(n: int, otmecheno) -> np.ndarray:
    """Строки, входящие в итоговую оценку (М17): все (мутация (г) — исключённые строки выпадают и из итога)."""
    return np.ones(n, bool)


def maska_sluchaj(n: int, k: int, seed: int = SEED) -> np.ndarray:
    """Контроль: k случайных строк из n (без повторов), `numpy.random.default_rng(seed)`."""
    m = np.zeros(n, bool)
    m[np.random.default_rng(seed).choice(n, k, replace=False)] = True
    return m


class PulUst(_PUL):
    """Пул, у которого оценка весов и отбор рядов идут по сохранённым строкам (`keep`)."""

    def __init__(self, df, cols, rezhim: str = "skachki", seed: int = SEED):
        super().__init__(df, cols)
        self.p1 = np.exp(self.LX.mean(axis=1))
        self.skachok = maska_skachkov(self.rv, self.p1)
        otm = {"net": np.zeros(len(self.rv), bool), "skachki": self.skachok, "sluchaj": None}[rezhim]
        self.otmecheno = maska_sluchaj(len(self.rv), int(self.skachok.sum()), seed) if otm is None else otm
        self.keep = ~self.otmecheno
        self.vesa_zapis, self.v3, self.v2s = {}, None, None
        if not self.keep.all():
            L = metr.qlike(self.X, self.rv[:, None]) * self.keep[:, None]
            self.cs_k, self.n_k = self.R.kumsumma(L), self.R.kumsumma(self.keep.astype(float))

    def stroki(self, j: int, W):
        idx, om = super().stroki(j, W)
        if self.keep.all() or not len(idx):
            return idx, om
        idx = idx[self.keep[idx]]
        if not len(idx):
            return idx, np.zeros(0)
        ti = self.R.ti[idx]
        n = np.bincount(ti, minlength=self.R.nt)
        return idx, 1.0 / (n[ti] * int((n > 0).sum()))

    def ves_p4(self, j0: int, k: int) -> np.ndarray:
        if self.keep.all():
            return super().ves_p4(j0, k)
        R = self.R
        sredn, chislo = R.okno_srednie(self.cs_k, [j0], None)  # суммы сохранённых потерь / число известных строк
        nk = np.array([self.n_k[i][int(R.k[j0, i]), 0] for i in range(R.nt)])
        sredn = sredn * (chislo / np.where(nk > 0, nk, 1.0)[None, :])[..., None]  # → среднее по сохранённым строкам
        m = po_bumagam(sredn, (nk > 0).astype(int)[None, :])[0]
        w = np.zeros(len(self.cols))
        w[np.argsort(m, kind="stable")[:k]] = 1.0 / k
        return w

    def vesa_pravila(self, imya: str) -> dict:
        self.vesa_zapis[imya] = super().vesa_pravila(imya)
        return self.vesa_zapis[imya]


def vesa_p3(pul) -> dict:
    out = _VESA_P3(pul)
    if isinstance(pul, PulUst):
        pul.v3 = out
    return out


def vesa_p2s(pul, dolya: float = P3.DOLYA_P2S) -> dict:
    """P2с: свои веса бумаги по сохранённым известным строкам (`pravila_p3.vesa_p2s` для пула без исключений; общие веса — `ves_p2` с исключением)."""
    if not isinstance(pul, PulUst) or pul.keep.all():
        return _VESA_P2S(pul, dolya)
    R, out = pul.R, {}
    for j0 in (int(x) for x in pul.nach):
        wc = pul.ravnye() if R.nk[j0] < P3.MIN_ISTORIYA else pul.ves_p2(j0, None, False)
        ws = np.tile(wc, (R.nt, 1))
        if R.nk[j0] >= P3.MIN_ISTORIYA:
            for i, (a, _) in enumerate(R.sl):
                p = np.arange(a, a + int(R.k[j0, i]))
                p = p[pul.keep[p]]
                if len(p):
                    ws[i] = dolya * PP.minimum_simpleksa_k(pul.X[p], pul.rv[p], np.full(len(p), 1.0 / len(p)), False) + (1.0 - dolya) * wc
        out[j0] = ws
    pul.v2s = out
    return out


@contextmanager
def ust(rezhim: str = "skachki", seed: int = SEED, kapt: list | None = None):
    """На время блока `pravila_ea.pravila` строит пулы `PulUst` (создаваемые пулы дописываются в `kapt`: первый — пул рядов после слоя Д) и считает P3, P2с с исключением."""
    def sozdat(df, cols):
        p = PulUst(df, cols, rezhim, seed)
        if kapt is not None:
            kapt.append(p)
        return p
    PP.Pul, P3.vesa_p3, P3.vesa_p2s = sozdat, vesa_p3, vesa_p2s
    try:
        yield
    finally:
        PP.Pul, P3.vesa_p3, P3.vesa_p2s = _PUL, _VESA_P3, _VESA_P2S
