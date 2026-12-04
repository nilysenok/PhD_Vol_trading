"""K6: интерфейс чтения куба (его читает следующий лист).

    from moex_volatility.kontr.chestnyj.kub_chtenie import Kub
    k = Kub("moex_volatility/kontr/out/kub/<метка>")
    k.poz("S1", "SBER")              # memmap int8 (K, n) — позиции комбинаций на всём ряду
    k.yach("S1", "SBER")             # memmap float64 (K, G, 3, 2, 9): [комб, год, исполнение, комиссия, поле]
    k.ceny("SBER")                   # dict: dates (DatetimeIndex), open, close, lr, lo, lc
    k.sharpe_goda("S1", "SBER", 2023, e=0, ic=1)               # (K,) Шарп комбинаций в году 2023
    k.sharpe_okna("S1", "SBER", 2023, "chest", e=0, ic=0)     # (K,) Шарп на окне отбора года 2023
    k.okno_strok("SBER", 2023, "chest")                        # (a, b): строки окна [a, b) в ряду бумаги
Оси: e — 0 «закрытие d», 1 «открытие d+1», 2 «закрытие d+1»; ic — 0 комиссия 0,40 %, 1 комиссия 0,05 %.
Окна отбора: 'pech' — строки [WARMUP, начало года Y+1) (как напечатано: включает год Y), 'chest' — [WARMUP, начало года Y − 1)
(как «до года Y» после K5: последняя сессия года Y−1 исключена, её доходность берёт цену первой сессии года Y).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .. import pozicii_a
from . import dvizhok, tri_ispolneniya as isp

ISP = isp.ISPOLNENIYA


class Kub:
    def __init__(self, papka):
        self.papka = Path(papka)
        self.m = json.loads((self.papka / "MANIFEST.json").read_text())
        self.goda = list(self.m["goda"])
        self.warmup = int(self.m["warmup"])
        self._ceny = {}

    def bumagi(self):
        return sorted(self.m["bumagi_n_strok"])

    def poz(self, sid, t):
        return np.load(self.papka / f"poz_{sid}_{t}.npy", mmap_mode="r")

    def yach(self, sid, t):
        return np.load(self.papka / f"yach_{sid}_{t}.npy", mmap_mode="r")

    def ceny(self, t):
        if t not in self._ceny:
            z = np.load(self.papka / f"ceny_{t}.npz")
            d = {k: z[k] for k in ("open", "close", "lr", "lo", "lc")}
            d["dates"] = pd.DatetimeIndex(z["dates"].astype("datetime64[ns]"))
            self._ceny[t] = d
        return self._ceny[t]

    def granicy_goda(self, t, god):
        """(a, b): строки года god (для первого года a = WARMUP)."""
        return dvizhok.granicy_godov(self.ceny(t)["dates"], [god])[0]

    def okno_strok(self, t, god, variant):
        """Строки окна отбора года god: [WARMUP, E)."""
        d = self.ceny(t)["dates"]
        swf, _ = pozicii_a.zagruzit_kod()
        s_y = swf._year_bounds(d, god)[0]
        s_y1 = swf._year_bounds(d, god + 1)[0]
        return self.warmup, (s_y1 if variant == "pech" else s_y - 1)

    def sharpe_goda(self, sid, t, god, e, ic):
        y = self.yach(sid, t)[:, self.goda.index(god), e, ic, :]
        return isp.sharpe_iz_summ(y[:, 0], y[:, 1], y[:, 2])

    def sums_okna(self, sid, t, god, variant, e, ic):
        """(n, S, S2) по комбинациям на окне отбора: сумма ячеек лет < god (+ год god для 'pech'); для 'chest' — без последней строки года god−1."""
        yc = self.yach(sid, t)
        last = god if variant == "pech" else god - 1
        gi = [self.goda.index(g) for g in self.goda if g <= last]
        y = np.asarray(yc[:, gi, e, ic, :]).sum(axis=1)
        n, s, s2 = y[:, 0], y[:, 1], y[:, 2]
        if variant == "chest":
            nl = np.asarray(yc[:, self.goda.index(last), e, ic, 8])
            n, s, s2 = n - 1, s - nl, s2 - nl * nl
        return n, s, s2

    def sharpe_okna(self, sid, t, god, variant, e, ic):
        return isp.sharpe_iz_summ(*self.sums_okna(sid, t, god, variant, e, ic))
