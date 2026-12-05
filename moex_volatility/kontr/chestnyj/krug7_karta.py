"""K11: карта круга 7 (KARTOCHKA_7_8.md, T01–T09): окрестность критерия t-статистики. Определения — KRUG_7_opredeleniya.md.

Свой `Variant7` (датакласс `krug_varianty.Variant` не правится): поля, которые читают общие таблицы — `nomer`, `imya`, `top`, `imeet_rezerv`; остальное описывает выбор.
Ключ выбора `Klyuch` (окно, комиссия отбора, правило ничьих, общий ли набор) — один на несколько вариантов: T01–T03 и якорь делят ранжирование (префикс), T08 делит набор с якорем.
"""
from collections import namedtuple
from dataclasses import dataclass

POPYTOK_PROSHLYH = 207          # попытки 1–207 до круга 7 (карточка); T01 — № 208
N_POPYTOK = 234                 # по карточке: после круга 7
FIKS = 2021                     # T05: окно «до конца 2021», выбор один раз

Klyuch = namedtuple("Klyuch", "okno ic nichya obshchie")


@dataclass(frozen=True)
class Variant7:
    nomer: str
    imya: str
    n: int = 50
    okno: tuple = ("rash",)
    ic: int = 0
    nichya: str = "indeks"          # "indeks" — меньший индекс; "sharpe" — сначала больший Шарп окна (T09)
    obshchie: bool = False          # T06: один набор на все бумаги, t по массиву «бумага × год»
    sborka: str = "usr"             # "usr" — среднее позиций набора; "golos" — голосование (T08)

    @property
    def top(self):
        return self.n

    @property
    def klyuch(self):
        return Klyuch(self.okno, self.ic, self.nichya, self.obshchie)

    @property
    def imeet_rezerv(self):
        return False

    @property
    def fiks(self):
        return self.okno[0] == "fiks"


KARTA_7 = (
    Variant7("T01", "20 лучших по t", n=20),
    Variant7("T02", "100 лучших по t", n=100),
    Variant7("T03", "200 лучших по t", n=200),
    Variant7("T04", "50 лучших по t, окно 5 лет", okno=("n", 5)),
    Variant7("T05", "50 лучших по t, один раз по окну до конца 2021", okno=("fiks", FIKS)),
    Variant7("T06", "общие: t по ячейкам «бумага × год», 50 лучших", obshchie=True),
    Variant7("T07", "50 лучших по t, комиссия 0,05 %", ic=1),
    Variant7("T08", "50 лучших по t, голосование", sborka="golos"),
    Variant7("T09", "50 лучших по t, ничьи по большему Шарпу окна", nichya="sharpe"),
)
YAKOR = Variant7("ЯКОРЬ", "якорь: 50 лучших по t (Z03)")     # контроль кода: должен дать строки Z03 круга 5; в KARTA_7 и в число попыток не входит


def imya_klyucha(kl):
    """Имя ключа для кэша: окно, комиссия, ничьи, общий/по бумагам."""
    okno = "_".join(str(x) for x in kl.okno)
    return f"{'obsh' if kl.obshchie else 'bum'}_{okno}_ic{kl.ic}_{kl.nichya}"


def klyuchi(varianty):
    """{ключ: наибольший размер набора среди вариантов с этим ключом} — ранжирование считается один раз на ключ."""
    out = {}
    for v in varianty:
        out[v.klyuch] = max(out.get(v.klyuch, 0), v.n)
    return out
