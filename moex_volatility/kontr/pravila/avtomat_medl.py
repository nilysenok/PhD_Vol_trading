"""K13: медленная прозрачная реализация автомата (чистый Python, без numba) — эталон для сверки быстрого `avtomat.prognat`.

Те же правила, что в `avtomat.py` (читай его докстринг), записаны иначе: состояние — объект, шаги бара — отдельные методы.
Не используется в расчётах, только в тестах (сверка на случайных данных, мутанты, известные ответы).
"""
import math

import numpy as np


class _Pozicija:
    def __init__(self, par):
        (self.e, self.comm, self.sl, self.tp, self.maxh, self.pauza, self.dolya, self.q, self.lvl, zakr, yakor) = par[:11]
        self.e, self.maxh, self.pauza = int(self.e), int(self.maxh), int(self.pauza)
        self.lx, self.ln = (float(par[11]), int(par[12])) if len(par) > 12 else (0.0, 0)      # K37: лимитный вход — x и число баров заявки
        self.zayavka = None    # K37: стоящая заявка [направление, цена, осталось баров, ATR, z] либо None
        self.zakr, self.yakor = zakr > 0.5, yakor > 0.5
        self.p = 0.0           # размер со знаком на конец прошлого бара
        self.napr = 0.0
        self.held = 0
        self.cool = 0
        self.half = False
        self.zhdet_vyhod = False
        self.zhdet_vhod = 0
        self.zhdet_atr = 0.0
        self.zhdet_z = 0.0
        self.sdelki = []
        self.sd = None         # [бар, направление, gross, комиссия] открытой сделки
        self.g = self.k = 0.0
        self.ref = 0.0

    # --- учёт ---
    def dvizhenie(self, cena):
        """Доход позиции от опорной цены до cena."""
        if self.p != 0.0:
            x = self.p * math.log(cena / self.ref)
            self.g += x
            self.sd[2] += x
        self.ref = cena

    def dividend(self, dv):
        """K16: поправка дохода бара отсечки — позиции, удерживавшейся с конца прошлого бара (знак — у позиции: короткая платит)."""
        x = self.p * dv
        self.g += x
        self.sd[2] += x

    def komissiya(self, razmer):
        x = abs(razmer) * self.comm
        self.k += x
        self.sd[3] += x

    def zakryt(self):
        self.komissiya(self.p)
        self.sdelki.append(tuple(self.sd))
        self.sd = None
        self.p = 0.0

    def otkryt(self, napr, cena, atr, z, bar):
        self.p = self.napr = float(napr)
        self.sd = [bar, self.p, 0.0, 0.0]
        self.komissiya(self.p)
        self.ep, self.ae, self.z0 = cena, atr, z
        self.held, self.half = 0, False
        self.uroven_sl = cena - self.napr * self.sl * atr
        self.uroven_tp = cena + self.napr * self.tp * atr
        self.uroven_1 = cena + self.napr * self.lvl * atr

    # --- шаги бара ---
    def ispolnit_ozhidayushchee(self, o):
        if not (self.zhdet_vyhod or self.zhdet_vhod != 0):
            return
        self.dvizhenie(o)
        if self.zhdet_vyhod and self.p != 0.0:
            self.zakryt()
        if self.zhdet_vhod != 0 and self.p == 0.0:
            self.otkryt(self.zhdet_vhod, o, self.zhdet_atr, self.zhdet_z, self.bar)
        self.zhdet_vyhod, self.zhdet_vhod = False, 0

    def postavit(self, napr, c, atr, z):
        """K37: заявка по цене C_t − напр·x·ATR_t на ln следующих баров."""
        self.zayavka = [int(napr), c - int(napr) * self.lx * atr, self.ln, atr, z]

    def ispolnit_zayavku(self, o, h, l, c):
        """K37: заявка, стоявшая на баре: исполнена (L ≤ Z; короткая — H ≥ Z) по min(Z, O) (короткая — max) — позиция открыта, доход до закрытия бара; выход на этом баре не проверяется.
        Не исполнена — бар списан, на последнем баре заявка снимается. Возвращает True, если исполнена."""
        napr, z, ostalos, atr, zz = self.zayavka
        if (l <= z) if napr > 0 else (h >= z):
            tsena = min(z, o) if napr > 0 else max(z, o)
            self.zayavka = None
            self.ref = tsena
            self.otkryt(napr, tsena, atr, zz, self.bar)
            self.dvizhenie(c)
            return True
        self.zayavka[2] = ostalos - 1
        if self.zayavka[2] == 0:
            self.zayavka = None
        return False

    def vnutribar(self, o, h, l, c):
        self.held += 1
        long_ = self.napr > 0
        sl_ = self.sl > 0 and ((l <= self.uroven_sl) if long_ else (h >= self.uroven_sl))
        tp_ = self.tp > 0 and ((h >= self.uroven_tp) if long_ else (l <= self.uroven_tp))
        if sl_ or tp_:
            uroven = self.uroven_sl if sl_ else self.uroven_tp
            if self.yakor:
                tsena = c
            elif sl_ == long_:       # стоп длинной или цель короткой: уровень ниже, разрыв вниз — по открытию
                tsena = min(uroven, o)
            else:
                tsena = max(uroven, o)
            self.dvizhenie(tsena)
            self.zakryt()
            if sl_:
                self.cool = self.pauza
            return
        if self.q > 0 and not self.half:
            kosn = (h >= self.uroven_1) if long_ else (l <= self.uroven_1)
            if kosn:
                tsena = max(self.uroven_1, o) if long_ else min(self.uroven_1, o)
                self.dvizhenie(tsena)
                chast = self.napr * self.q
                self.komissiya(chast)
                self.p -= chast
                self.half = True
        self.dvizhenie(c)

    def hochet_vyjti(self, vyh, zz):
        if self.p == 0.0:
            return False
        if vyh:
            return True
        if self.maxh > 0 and self.held >= self.maxh:
            return True
        if self.dolya > 0 and not math.isnan(zz):
            porog = (1.0 - self.dolya) * self.z0
            return zz >= porog if self.napr > 0 else zz <= porog
        return False


def prognat_medlenno(O, H, L, C, A, sig, vyh, zz, dop, a, b, par, dv=None):
    """Те же аргументы, что у `avtomat.prognat`, без выходных массивов; возвращает (pos, gross, kom, сделки (k, 4))."""
    n = len(C)
    pos, gross, kom = np.zeros(n), np.zeros(n), np.zeros(n)
    s = _Pozicija(par)
    ispolzuet_atr = s.sl > 0 or s.tp > 0 or s.lvl > 0 or s.lx > 0
    for t in range(a, b):
        s.bar = t
        s.ref = float(C[t - 1]) if t > 0 else float(O[t])
        pst = s.p
        s.g = s.k = 0.0
        if s.cool > 0:
            s.cool -= 1
        if dv is not None and dv[t] != 0.0 and s.p != 0.0:
            s.dividend(float(dv[t]))
        if s.e == 1:
            s.ispolnit_ozhidayushchee(float(O[t]))
        stoyala = s.zayavka is not None
        ispolnena = s.ispolnit_zayavku(float(O[t]), float(H[t]), float(L[t]), float(C[t])) if stoyala else False
        if s.p != 0.0 and not ispolnena:
            s.vnutribar(float(O[t]), float(H[t]), float(L[t]), float(C[t]))
        hochet = False if ispolnena else s.hochet_vyjti(bool(vyh[t]), float(zz[t]))
        atr_ok = (not ispolzuet_atr) or (A[t] == A[t] and A[t] > 0)
        atr = float(A[t]) if A[t] == A[t] else 0.0
        mozhno_vojti = s.cool == 0 and bool(dop[t]) and sig[t] != 0 and atr_ok
        if s.zakr and t == b - 1:
            if s.p != 0.0:
                s.zakryt()
        elif s.e == 0:
            if hochet and s.p != 0.0:
                s.zakryt()
            if s.p == 0.0 and mozhno_vojti:
                if s.lx > 0:
                    if not stoyala:
                        s.postavit(int(sig[t]), float(C[t]), atr, float(zz[t]))
                else:
                    s.otkryt(int(sig[t]), float(C[t]), atr, float(zz[t]), t)
        else:
            s.zhdet_vyhod = bool(hochet)
            if (s.p == 0.0 or hochet) and mozhno_vojti:
                if s.lx > 0:
                    if not stoyala:
                        s.postavit(int(sig[t]), float(C[t]), atr, float(zz[t]))
                else:
                    s.zhdet_vhod, s.zhdet_atr, s.zhdet_z = int(sig[t]), atr, float(zz[t])
        pos[t] = s.p
        gross[t] = s.g
        kom[t] = abs(s.p - pst) * s.comm if s.yakor else s.k
    if s.sd is not None:
        s.sdelki.append(tuple(s.sd))
    return pos, gross, kom, np.array(s.sdelki).reshape(-1, 4)
