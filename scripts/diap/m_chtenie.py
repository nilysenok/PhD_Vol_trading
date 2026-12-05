"""M1: чтение кэша позиций (m_kesh.py) и синтетический кэш для тестов. Только чтение; даты после 03.02.2026 — отказ."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

GRANITSA = np.datetime64("2026-02-03")
WARMUP = 200  # strategies_walkforward.py:48


class OtkazDat(Exception):
    """В кэше или в ценах есть дата после 03.02.2026."""


class Kesh:
    """Кэш позиций. Папка (manifest.json, pos_*/idx_*/ryad_*.npy) или массивы из памяти (тесты).

    poz[(стратегия, бумага)] = (pos int8 (рядов, баров), index int32 (конфигураций,)); ryady[бумага] = (3, n):
    дата в днях от 1970, close, lr; razmery[стратегия] = (n_sig, n_rm, n_ex) — номер конфигурации (i_sig·n_rm + i_rm)·n_ex + i_ex.
    """

    def __init__(self, papka=None, poz=None, ryady=None, razmery=None, warmup=WARMUP, opisanie=None, konec=None):
        self.papka = Path(papka) if papka else None
        self._poz = dict(poz or {})
        self._ryady = dict(ryady or {})
        self._obr = {}
        # konec — режим «годы до теста»: ряды и позиции обрезаются по этой дате (включительно) при первом же обращении,
        # до любых расчётов; доходность последнего бара (ей нужна цена следующего дня) обнуляется, как у конца ряда в m_kesh.py
        self.konec = konec
        self.warmup = warmup
        self._opis = opisanie  # f(стратегия) -> (sig, rm, ex) списки словарей; None — m_kesh.setki
        if self.papka:
            m = json.loads((self.papka / "manifest.json").read_text())
            if np.datetime64(m["max_data"]) > GRANITSA:
                raise OtkazDat(f"кэш содержит даты после 03.02.2026: {m['max_data']}")
            self.razmery = {s: None for s in m["konfiguracij_na_bumagu"]}
            self.tikery = sorted({r["ticker"] for r in m["ryady"]})
            self.strategii = sorted(m["konfiguracij_na_bumagu"])
        else:
            self.razmery = dict(razmery or {})
            self.tikery = sorted(self._ryady)
            self.strategii = sorted(self.razmery)
        for t in self.tikery:
            d = self.ryad(t)[0]
            if len(d) and np.datetime64(int(d.max()), "D") > GRANITSA:
                raise OtkazDat(f"{t}: цены после 03.02.2026")

    @property
    def konec(self):
        return self._konec

    @konec.setter
    def konec(self, data):
        """Дата обрезки (включительно) в днях; смена даты сбрасывает уже обрезанные ряды."""
        self._konec = None if data is None else np.datetime64(data, "D")
        self._obr = {}

    def ryad(self, t):
        if t not in self._ryady:
            self._ryady[t] = np.load(self.papka / f"ryad_{t}.npy")
        r = self._ryady[t]
        if self.konec is not None:
            if t not in self._obr:
                n = int(np.searchsorted(r[0].astype(np.int64), int(self.konec.astype(np.int64)), side="right"))
                c = np.array(r[:, :n])
                if n:
                    c[2, -1] = 0.0
                self._obr[t] = c
            r = self._obr[t]
        return r[0].astype(np.int64), r[1], r[2]

    def daty(self, t):
        return self.ryad(t)[0].astype("datetime64[D]")

    def lr(self, t):
        return self.ryad(t)[2]

    def god_id(self, t):
        return (self.daty(t).astype("datetime64[Y]").astype(np.int64) + 1970 - 2000).astype(np.int64)

    def poz(self, s, t):
        if (s, t) not in self._poz:
            self._poz[(s, t)] = (np.load(self.papka / f"pos_{s}_{t}.npy", mmap_mode="r"),
                                 np.load(self.papka / f"idx_{s}_{t}.npy"))
        pos, index = self._poz[(s, t)]
        if self.konec is not None:
            pos = pos[:, :len(self.ryad(t)[0])]
        return pos, index

    def opisanie(self, s):
        if self._opis is not None:
            return self._opis(s)
        import m_kesh
        return m_kesh.setki(s)

    def razmer(self, s):
        if self.razmery.get(s) is None:
            self.razmery[s] = tuple(len(x) for x in self.opisanie(s))
        return self.razmery[s]

    def chislo_konfig(self, s):
        n1, n2, n3 = self.razmer(s)
        return n1 * n2 * n3

    def maska_setki(self, s, uslovie):
        """bool по конфигурациям: uslovie = {"sig.filter_set": [2, 3], "rm.max_hold": [5], "ex.min_strength": [0.0]}.
        Пусто/None — вся сетка. Поля — со ссылкой на ступень (sig / rm / ex): `cooldown_bars` есть и у rm, и у ex."""
        n1, n2, n3 = self.razmer(s)
        if not uslovie:
            return np.ones(n1 * n2 * n3, dtype=bool)
        grids = dict(zip(("sig", "rm", "ex"), self.opisanie(s)))
        m = {k: np.ones(len(g), dtype=bool) for k, g in grids.items()}
        for kl, znach in uslovie.items():
            st, pole = kl.split(".", 1)
            if st not in grids:
                raise ValueError(f"ступень {st!r} неизвестна (sig, rm, ex)")
            if not any(pole in g for g in grids[st]):
                raise ValueError(f"поле {kl!r} не встречается в сетке {s}: условие узкой сетки названо с ошибкой")
            m[st] &= np.array([g.get(pole) in znach for g in grids[st]])
        itog = (m["sig"][:, None, None] & m["rm"][None, :, None] & m["ex"][None, None, :]).reshape(-1)
        if not itog.any():
            raise ValueError(f"условие {uslovie} даёт 0 конфигураций в сетке {s}")
        return itog

    def opisat_konfig(self, s, cfg):
        sig, rm, ex = self.opisanie(s)
        _, n2, n3 = self.razmer(s)
        return {"sig": sig[cfg // (n2 * n3)], "rm": rm[(cfg // n3) % n2], "ex": ex[cfg % n3]}

    def nomer_konfiga(self, s, sp, rm, ep):
        """Номер конфигурации по (sig, rm, ex) словарям (как в parametry_A_varianty.csv); не найден — KeyError."""
        sig, rms, exs = self.opisanie(s)
        _, n2, n3 = self.razmer(s)
        return (sig.index(sp) * n2 + rms.index(rm)) * n3 + exs.index(ep)


def data_v_indeks(daty, d):
    """Номер первого бара с датой >= d."""
    return int(np.searchsorted(daty, np.datetime64(pd.Timestamp(d).date(), "D"), side="left"))
