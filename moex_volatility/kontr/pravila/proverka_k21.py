"""K21: допуски новых полей (`vhod.beta_okno`, `vhod.gruppy`, `dop.cena_z`, новые значения `vhod.baza`) и их описание для `variant.opisanie_poley`."""
from . import novye_bazy

BETA_OKNO = 250                       # умолчание `vhod.beta_okno` (в хэш варианта не входит)

DOPUSTIMO = {
    "vhod.beta_okno": "целое 60..500 (умолчание 250; только при baza=ostatok_beta) — окно МНК β: бары, оканчивающиеся баром t−1 (K21)",
    "vhod.gruppy": "имя файла pravila/gruppy/<имя>.csv (столбцы ticker,gruppa; только и обязательно при baza=otnositelno_gruppy), напр. otrasli | pary (K21)",
    "dop.cena_z.okno": "целое 2..500 (или весь блок null) — окно SMA и σ цены бумаги (K21)",
    "dop.cena_z.porog": "число > 0, <= 6 — длинная разрешена при z цены < −порог, короткая при z цены > порог (K21)",
}


def proverit(p, imya, v):
    """Проверки K21 для набора правил p; v(условие, сообщение) бросает VariantOshibka."""
    h, b = p.vhod, p.vhod.baza
    v(60 <= h.beta_okno <= 500, f"{imya}.vhod.beta_okno: {h.beta_okno} вне 60..500")
    v(b == "ostatok_beta" or h.beta_okno == BETA_OKNO, f"{imya}.vhod.beta_okno задан при baza={b!r} (действует только при ostatok_beta)")
    v((b == "otnositelno_gruppy") == bool(h.gruppy), f"{imya}.vhod.gruppy: нужно имя группировки при otnositelno_gruppy и только при ней")
    if b == "otnositelno_gruppy":
        try:
            novye_bazy.gruppirovka(h.gruppy)
        except ValueError as e:
            v(False, f"{imya}.{e}")
    v(b not in novye_bazy.BEZ_SREDNEJ or p.vyhod.srednyaya.tip == "net",
      f"{imya}.vyhod.srednyaya.tip = {p.vyhod.srednyaya.tip!r}: выход «к средней» при baza={b!r} не определён (нужно net, выход по времени)")
    c = p.dop.cena_z
    if c is not None:
        v(2 <= c.okno <= 500, f"{imya}.dop.cena_z.okno: {c.okno} вне 2..500")
        v(0 < c.porog <= 6, f"{imya}.dop.cena_z.porog: {c.porog}")
