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
    dopusk: bool = False        # K8: позиция года умножается на допуск бумаги по своему честному прошлому (W11, W12)

    @property
    def klyuch_vybora(self):
        return (self.okno, self.poisk, self.kriterij, self.ic, self.filtr)

    @property
    def imeet_rezerv(self):
        return self.filtr and self.poisk in ("etap", "polnaya", "obsh_dop", "szhatie", "kalmar", "minprosadka", "redkie")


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

# K8, круг 2 (KARTOCHKA_2.md; определения — KRUG_2_opredeleniya.md). Новые виды выбора — krug2_vybor; допуск бумаги — krug2_dopusk; W13 — krug2_sluchajnyj.
# poisk: "plato" (W04 kriterij "vse": голосуют все 2592 комбинации сигнала; W05 "top10") · "plato_obsh" (W06) · "obsh_dop" (W07) · "szhatie" (W08) ·
#        "kalmar" (W09) · "minprosadka" (W10) · "sluchajnye" (W13: выбор не читает цен).
KOMB_SIGNALA = 2592
POISKI_OBSHCHIE = ("obshchie", "plato_obsh", "obsh_dop", "szhatie")      # выбор считается на всех 17 бумагах сразу (t не нужен)
POISKI_BEZ_DANNYH = ("tochka", "nichego", "sluchajnye")                   # выбор не читает цен вовсе
KARTA_2 = (
    Variant("W01", "без фильтра, усреднение топ-10", filtr=False, sborka="usr"),
    Variant("W02", "без фильтра, один раз по 2015–2021", okno=("fiks", 2021), filtr=False),
    Variant("W03", "без фильтра, полная сетка", poisk="polnaya", filtr=False),
    Variant("W04", "плато сигнала, все комбинации", poisk="plato", kriterij="vse", filtr=False, top=KOMB_SIGNALA),
    Variant("W05", "плато сигнала, топ-10 внутри", poisk="plato", kriterij="top10", filtr=False),
    Variant("W06", "плато сигнала, общий сигнал", poisk="plato_obsh", kriterij="vse", filtr=False, top=KOMB_SIGNALA),
    Variant("W07", "общие, средний ранг, торгующие", poisk="obsh_dop", kriterij="sr_rang"),
    Variant("W08", "сжатие к общему", poisk="szhatie", kriterij="sr_rang"),
    Variant("W09", "критерий Кальмара", poisk="kalmar", kriterij="kalmar"),
    Variant("W10", "наименьшая просадка", poisk="minprosadka", kriterij="prosadka"),
    Variant("W11", "база + допуск бумаги по своему прошлому", dopusk=True),
    Variant("W12", "без фильтра + допуск бумаги", filtr=False, dopusk=True),
    Variant("W13", "контроль: случайные комбинации", poisk="sluchajnye", kriterij="sluchajnyj", filtr=False),
)

# K9, круг 3 (KARTOCHKA_3.md; определения — KRUG_3_opredeleniya.md). Новые виды выбора — krug3_vybor, сборка больших наборов — krug3_sborka.
# poisk: "signal_zakr" (X01, X02) · "polnaya_top" (X06, X07: топ-50) · "pribyl" (X08–X10: все с Шарпом окна > 0; sborka "ves" — мягкие веса) · "redkie" (X12: допуск + резерв).
KARTA_3 = (
    Variant("X01", "литературный сигнал, риск и слой по прошлому, усреднение", poisk="signal_zakr", filtr=False, sborka="usr"),
    Variant("X02", "литературный сигнал, риск и слой по прошлому, голосование", poisk="signal_zakr", filtr=False),
    Variant("X03", "W01 при окне 5 лет", okno=("n", 5), filtr=False, sborka="usr"),
    Variant("X04", "W01 один раз по 2015–2021", okno=("fiks", 2021), filtr=False, sborka="usr"),
    Variant("X05", "полная сетка без фильтра, усреднение топ-10", poisk="polnaya", filtr=False, sborka="usr"),
    Variant("X06", "полная сетка, топ-50, голосование", poisk="polnaya_top", filtr=False, top=50),
    Variant("X07", "полная сетка, топ-50, усреднение", poisk="polnaya_top", filtr=False, sborka="usr", top=50),
    Variant("X08", "все прибыльные в прошлом, голосование", poisk="pribyl", filtr=False, top=0),
    Variant("X09", "все прибыльные в прошлом, усреднение", poisk="pribyl", filtr=False, sborka="usr", top=0),
    Variant("X10", "мягкие веса", poisk="pribyl", filtr=False, sborka="ves", top=0),
    Variant("X11", "W01 при комиссии отбора 0,05 %", ic=1, filtr=False, sborka="usr"),
    Variant("X12", "редкие сделки", poisk="redkie"),
)
KARTY = {1: KARTA_1, 2: KARTA_2, 3: KARTA_3}
