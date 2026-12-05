"""K11: карта круга 8 (KARTOCHKA_7_8.md, U01–U08; определения — KRUG_8_opredeleniya.md, записаны до счёта). Попытки 235–258.

Свои `Variant` (датакласс `krug_varianty.Variant` не правится): poisk = "krug8", kriterij — имя вида выбора (`u01` … `u08`; `yakor` — якорь Z03, в карту не входит);
окно расширяющееся (у U06 — четыре окна), комиссия отбора 0,40 % (ic = 0), без фильтра, усреднение. Резерв («добор лучшими по Шарпу») есть только у U08.
"""
from .krug_varianty import Variant

N_POPYTOK = 258                  # по карточке: после круга 8 (207 прежних + 27 круга 7 + 24 круга 8)
POPYTOK_PROSHLYH = 234           # U01 — № 235
POPYTOK_PROSHLYH_V_DISPERSII = 207      # попыток в таблицах KRUG_1 … KRUG_6 (54 + 39 + 36 + 30 + 27 + 21)
KONTROL = "U07"                  # контроль произвола ничьих: в «лучшие» не входит
TOP = 50

PRAVILO_Z03_PCT = 86.0           # круг 5, Z03 (карточка; точное значение читается из KRUG_5.csv)
SHARPE_Z03_VYSHE = 0.28          # карточка: мера ниже 86,0 % потребует Шарпа обеих стратегий выше 0,28


class VariantKruga8(Variant):
    """Тот же `Variant`; резерв только у U08."""

    @property
    def imeet_rezerv(self):
        return self.kriterij == "u08"


def _v(nomer, imya, top):
    return VariantKruga8(nomer, imya, poisk="krug8", kriterij=nomer.lower(), filtr=False, sborka="usr", top=top)


KARTA_8 = (
    _v("U01", "объединение: 50 по Шарпу, 50 по t, 50 по Сортино", 0),
    _v("U02", "сумма рангов Шарп + t + Сортино, 50 лучших", TOP),
    _v("U03", "пересечение верхних 5 % по Шарпу и по t", 0),
    _v("U04", "200 по Шарпу, из них 50 по t", TOP),
    _v("U05", "200 по t, из них 50 по Шарпу", TOP),
    _v("U06", "четыре окна (расш., 2, 3, 5 лет): 50 по Шарпу", 0),
    _v("U07", "контроль: Z03 с розыгрышем ничьих (50 повторов)", TOP),
    _v("U08", "50 по Шарпу при ≥ 5 входах в окне", TOP),
)
YAKOR = VariantKruga8("Z03*", "якорь: 50 лучших по t, ничьи по индексу (= Z03)", poisk="krug8", kriterij="yakor", filtr=False, sborka="usr", top=TOP)
POISKI = tuple(v.kriterij for v in KARTA_8)
