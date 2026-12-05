"""M7: какие варианты считаются и откуда берутся их позиции. Только чтение таблиц кругов и частей прогона (vyhod/m/krug<N>/chast).
Варианты: лучшая пара за все круги (tables/m_pary.csv, строка «все» по правилу Д-010) и пара, выбранная по 2018–2021
(tables/m_vybor_po_validacii.csv). Ничего не пересчитывается: позиции и карта выбора — из частей, записанных m_krug.py.
Вид кэша (Vid) обрезает ряды по дате: таблицы 3–7 не видят баров после 30.12.2025."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import l7_ocenka as O  # noqa: E402
import m_otbor as M  # noqa: E402

TABL = M.ROOT / "docs/plany/diap/tables"
ROLI = ("luchshij_po_mere", "vybran_po_2018_2021")
PRAVILO = "Д-010"
STROKA_VYBORA = "выбран по 2018–2021"
STRAT_IMYA = dict(M.STRAT)


class OtkazVarianta(Exception):
    """Вариант нельзя определить по таблицам или нет его частей."""


def _krug_stroki(pary, s, nomer, mera):
    """Круг, в котором вариант nomer стратегии s был лучшим (строка круга той же меры, правило Д-010)."""
    k = pary[(pary["krug"] != "все") & (pary["pravilo"] == PRAVILO) & (pary[f"nomer_{s}"] == nomer)
             & np.isclose(pary[f"mera_{s}"], mera, atol=1e-9)]
    if not len(k):
        raise OtkazVarianta(f"{s} №{nomer}: нет строки круга с этим номером и мерой в m_pary.csv")
    return int(k["krug"].astype(int).min())


def _hash(tabl, krug, s, nomer):
    f = Path(tabl) / f"m_krug{krug}_varianty.csv"
    if not f.exists():
        raise OtkazVarianta(f"нет {f.name}")
    d = pd.read_csv(f)
    r = d[(d["strategiya"] == s) & (d["nomer"] == nomer)]
    if not len(r):
        raise OtkazVarianta(f"{f.name}: нет варианта {s} №{nomer}")
    return str(r["hash"].iloc[0])


def varianty_luchshej_pary(tabl=TABL):
    """[{rol, strategiya, krug, nomer, hash}] для S5 и S6 из строки «все» по правилу Д-010 (последняя такая строка)."""
    pary = pd.read_csv(Path(tabl) / "m_pary.csv", dtype={"krug": str})
    vse = pary[(pary["krug"] == "все") & (pary["pravilo"] == PRAVILO)]
    if not len(vse):
        raise OtkazVarianta("в m_pary.csv нет строки «все» по правилу Д-010")
    r = vse.iloc[-1]
    rows = []
    for s in ("S5", "S6"):
        n = int(r[f"nomer_{s}"])
        k = _krug_stroki(pary, s, n, float(r[f"mera_{s}"]))
        rows.append({"rol": ROLI[0], "strategiya": s, "krug": k, "nomer": n, "hash": _hash(tabl, k, s, n)})
    return rows


def varianty_po_validacii(tabl=TABL):
    """[{rol, strategiya, krug, nomer, hash}] из строк «выбран по 2018–2021» (m_vybor_po_validacii.csv)."""
    d = pd.read_csv(Path(tabl) / "m_vybor_po_validacii.csv")
    d = d[d["stroka"] == STROKA_VYBORA]
    if sorted(d["strategiya"]) != ["S5", "S6"]:
        raise OtkazVarianta("в m_vybor_po_validacii.csv нет выбранных вариантов обеих стратегий")
    return [{"rol": ROLI[1], "strategiya": r.strategiya, "krug": int(r.krug), "nomer": int(r.nomer), "hash": str(r.hash)}
            for r in d.sort_values("strategiya").itertuples()]


def vse_varianty(tabl=TABL):
    return varianty_luchshej_pary(tabl) + varianty_po_validacii(tabl)


def prochitat_chasti(papka, v, tikery):
    """(итог {бумага: (номер первого бара, позиции int8)}, карта {бумага: [(дата переотбора, [конфигурации])]}) варианта из
    частей vyhod/m/krug<N>/chast/<хэш>_<бумага>.npz (формат m_krug.zapisat_chast)."""
    import m_krug as K  # формат файла части читает одна функция (K.chitat_chast)
    pk = Path(papka) / f"krug{v['krug']}"
    itog, karta = {}, {}
    for t in tikery:
        try:
            c = K.chitat_chast(pk, v["hash"], t)
        except FileNotFoundError:
            raise OtkazVarianta(f"нет части {K._put_chasti(pk, v['hash'], t)}") from None
        itog[t] = (c["i0"], c["pos"])
        karta[t] = [(d, list(cf)) for _, _, d, cf in c["karta"]]
    return itog, karta


class Vid:
    """Вид кэша до даты `konec` включительно: daty / lr / длина рядов — только до этой даты (tablica_pozicij берёт отсюда).
    lr последнего бара — готовое значение кэша (бар 30.12.2025 зарабатывает по цене 05.01.2026: определение печати, Д-011)."""

    def __init__(self, kesh, konec):
        self.kesh, self.konec = kesh, np.datetime64(pd.Timestamp(konec).date(), "D")
        self.tikery = kesh.tikery
        self._n = {t: int(np.searchsorted(kesh.daty(t), self.konec, side="right")) for t in kesh.tikery}

    def dlina(self, t):
        return self._n[t]

    def daty(self, t):
        return self.kesh.daty(t)[:self._n[t]]

    def lr(self, t):
        return self.kesh.lr(t)[:self._n[t]]


def obrezat(vid, itog):
    """Позиции итога, обрезанные по виду; бумага без баров до даты обрезки — пустой ряд."""
    return {t: (i0, np.asarray(p[:max(vid.dlina(t) - i0, 0)])) for t, (i0, p) in itog.items()}


def tablica(vid, itog, s):
    """Таблица позиций формата l7 (M.tablica_pozicij) по виду."""
    return M.tablica_pozicij(vid, obrezat(vid, itog), STRAT_IMYA[s], "variant")


def sverit_dlinu(kesh, itog):
    """Позиции части доходят до конца ряда бумаги (части пишет движок на весь кэш до 03.02.2026)."""
    for t, (i0, p) in itog.items():
        if i0 + len(p) != len(kesh.daty(t)):
            raise OtkazVarianta(f"{t}: часть содержит {len(p)} баров с {i0}, в ряду {len(kesh.daty(t))}")


def stroka_reestra(s, h, put=M.F_REESTR):
    """Последняя строка реестра попыток (словарь) для хэша описания h и стратегии s."""
    import m_reestr as RE  # одна функция чтения реестра
    r = [x for x in RE.chitat_reestr(put) if x["hash"] == h and x.get("strategiya") == s]
    if not r:
        raise OtkazVarianta(f"хэш {h} ({s}) не найден в реестре попыток")
    return r[-1]


PECHAT_KONEC = O.P1_END
