"""K7: варианты круга — декларативно (карточка = таблица; следующий круг добавляет строки, не код).

Поля `Variant`:
  okno      ("rash",) расширяющееся · ("n", N) последние N лет · ("fiks", Y) один раз по окну до конца года Y, держится все следующие годы
  poisk     "etap" этапный поиск кода · "polnaya" вся сетка · "signaly" сигналы при нейтральных риске и слое · "tochka" одна точка без отбора ·
            "nichego" все комбинации без отбора · "obshchie" общий набор на все бумаги
  kriterij  "sharpe" · "ustojchivost" (доля прибыльных лет / клеток) · "sr_rang" (средний ранг по бумагам)
  ic        комиссия отбора: 0 = 0,40 %, 1 = 0,05 %
  filtr     фильтр «Шарп > 0, просадка > −30 %, экспозиция > 5 %» с резервом «10 лучших»
  sborka    "golos" · "odin" · "usr" (среднее позиций) ; top — сколько комбинаций (по рангу) идёт в сборку
Выбор считается один раз на ключ `klyuch_vybora` (окно, поиск, критерий, комиссия, фильтр): V08–V10 берут ранги V01.
"""
from dataclasses import dataclass

NEJTRAL_RISK = dict(breakeven_trigger=None, cooldown_bars=0, max_hold=30, partial_exit=False, sl_mult=2.0, tp_mult=5.0)
NEJTRAL_SLOJ = dict(consec_entry=1, min_hold=0, cooldown_bars=0, min_strength=0.0)
LITERATURA = {"S1": dict(ma_window=20, z_entry=2.0, z_exit=0.5), "S2": dict(bb_window=20, bb_std=2.0)}


@dataclass(frozen=True)
class Variant:
    nomer: str
    imya: str
    okno: tuple = ("rash",)
    poisk: str = "etap"
    kriterij: str = "sharpe"
    ic: int = 0
    filtr: bool = True
    sborka: str = "golos"
    top: int = 10

    @property
    def klyuch_vybora(self):
        return (self.okno, self.poisk, self.kriterij, self.ic, self.filtr)

    @property
    def imeet_rezerv(self):
        return self.filtr and self.poisk in ("etap", "polnaya")


KARTA_1 = (
    Variant("V01", "база К-013"),
    Variant("V02", "окно 2 года", okno=("n", 2)),
    Variant("V03", "окно 3 года", okno=("n", 3)),
    Variant("V04", "окно 5 лет", okno=("n", 5)),
    Variant("V05", "один раз по 2015–2021", okno=("fiks", 2021)),
    Variant("V06", "комиссия отбора 0,05 %", ic=1),
    Variant("V07", "без фильтра", filtr=False),
    Variant("V08", "один лучший", sborka="odin", top=1),
    Variant("V09", "усреднение топ-5", sborka="usr", top=5),
    Variant("V10", "усреднение топ-10", sborka="usr", top=10),
    Variant("V11", "полная сетка", poisk="polnaya"),
    Variant("V12", "полная сетка, устойчивость", poisk="polnaya", kriterij="ustojchivost", filtr=False),
    Variant("V13", "общие, средний ранг", poisk="obshchie", kriterij="sr_rang", filtr=False),
    Variant("V14", "общие, устойчивость", poisk="obshchie", kriterij="ustojchivost", filtr=False),
    Variant("V15", "точка из литературы", poisk="tochka", filtr=False, sborka="odin", top=1),
    Variant("V16", "узкая сетка сигналов", poisk="signaly", filtr=False, sborka="odin", top=1),
    Variant("V17", "вся сетка, усреднение", poisk="nichego", filtr=False, sborka="usr"),
    Variant("V18", "вся сетка, голосование", poisk="nichego", filtr=False, sborka="golos"),
)
KARTY = {1: KARTA_1}
