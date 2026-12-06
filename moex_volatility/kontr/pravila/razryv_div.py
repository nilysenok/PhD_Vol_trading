"""K27: блок `razryv_div` набора правил — закрытие дивидендного разрыва (вход после отсечки, выход по возврату к цене до разрыва или по времени).

Контракт — `KARTOCHKA_15.md`, «Определение нового блока»; принятые прочтения — `DVIZHOK.md`, «Дополнение K27».
Здесь: описание блока, допуски, ошибки загрузки. События, позиции и комиссия — `razryv_div_schet.py`.
"""
import math
from dataclasses import dataclass

VYHODY = ("uroven", "srednyaya")


@dataclass(frozen=True)
class Razryv:
    min_dolya: float = 0.02
    sdvig: int = 0
    min_razryv: float = 0.5
    vyhod: str = "uroven"
    cel: float = 1.0
    okno: int = 20


DOPUSTIMO = {
    "razryv_div.min_dolya": "число >= 0 — наименьшая дивидендная доходность выплаты x = D / P0 (P0 — закрытие бара g−1 в неисправленных ценах)",
    "razryv_div.sdvig": "целое 0..10 — на каком дневном баре после дня отсечки g принимается решение (0 — в сам день отсечки)",
    "razryv_div.min_razryv": "число (может быть 0 или отрицательным) — наименьшая незакрытая доля разрыва r = (P0 − C_t) / D на баре решения",
    "razryv_div.vyhod": "uroven (выход при high >= U = P0 − (1 − cel)·D) | srednyaya (закрытие >= SMA закрытий за okno баров) — всё в неисправленных ценах",
    "razryv_div.cel": "число (0, 1] — доля разрыва, при закрытии которой выход (vyhod = uroven); 1 — возврат к цене до разрыва",
    "razryv_div.okno": "целое 2..250 — окно средней (vyhod = srednyaya), баров бумаги",
}


def proverit(p, imya, v):
    """Допуски и ошибки загрузки `razryv_div` (контракт K27). v(условие, сообщение) бросает VariantOshibka. p.razryv_div = null — ничего не проверяется."""
    r = p.razryv_div
    if r is None:
        return
    d = f"{imya}.razryv_div"
    v(p.tf_signala == "1d" and p.tf_vhoda == "1d", f"{d}: tf_signala и tf_vhoda только 1d")
    v(p.napravleniya == "dlinnye", f"{d}: napravleniya только dlinnye")
    v(p.vhod.baza == "cena", f"{d}: vhod.baza только cena")
    v(not p.vhod.razvorot, f"{d}: vhod.razvorot не определён")
    y = p.vyhod
    v(y.srednyaya.tip == "net", f"{d}: vyhod.srednyaya.tip только net (выход — razryv_div.vyhod или max_bar)")
    v(y.max_bar is not None, f"{d}: vyhod.max_bar обязателен")
    v(y.stop_atr is None and y.cel_atr is None and y.chastichnyj is None and y.pauza == 0, f"{d}: stop_atr, cel_atr, chastichnyj, pauza не определены")
    v(p.otbor.n_sil is None and p.otbor.pribylnost is None and p.otbor.sila == "z", f"{d}: otbor.* не определён")
    v(p.ansambl is None, f"{d}: ansambl не определён")
    v(p.parametry.rezhim == "postoyannye", f"{d}: parametry.rezhim только postoyannye")
    v(p.rang is None, f"{d}: rang не определён")
    v(p.dop == type(p.dop)(), f"{d}: dop.* не определён")
    v(p.obem == type(p.obem)(), f"{d}: obem.* не определён")
    v(math.isfinite(r.min_dolya) and r.min_dolya >= 0, f"{d}.min_dolya: {r.min_dolya!r}")
    v(0 <= r.sdvig <= 10, f"{d}.sdvig: {r.sdvig} вне 0..10")
    v(math.isfinite(r.min_razryv), f"{d}.min_razryv: {r.min_razryv!r}")
    v(r.vyhod in VYHODY, f"{d}.vyhod: {r.vyhod!r}")
    v(0 < r.cel <= 1, f"{d}.cel: {r.cel!r} вне (0, 1]")
    v(2 <= r.okno <= 250, f"{d}.okno: {r.okno} вне 2..250")
