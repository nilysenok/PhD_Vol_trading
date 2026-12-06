"""K21: допуски новых полей (`vhod.beta_okno`, `vhod.gruppy`, `dop.cena_z`, новые значения `vhod.baza`) и их описание для `variant.opisanie_poley`."""
from . import novye_bazy

BETA_OKNO = 250                       # умолчание `vhod.beta_okno` (в хэш варианта не входит)

DOPUSTIMO = {
    "vhod.beta_okno": "целое 60..500 (умолчание 250; только при baza=ostatok_beta | ostatok_beta_gruppy | ostatok_dva) — окно МНК β: бары, оканчивающиеся баром t−1 (K21)",
    "vhod.gruppy": "имя файла pravila/gruppy/<имя>.csv (столбцы ticker,gruppa; только и обязательно при baza=otnositelno_gruppy | ostatok_beta_gruppy | ostatok_dva), напр. otrasli | pary | vse (K21, K23; при ostatok_* — не pary)",
    "vhod.baza": "cena | otnositelno_indeksa — z/полоса по цене бумаги либо по x = ln C бумаги − ln C индекса МосБиржи (K16); K21: ostatok_beta | "
                 "otnositelno_gruppy | dohodnost | dohodnost_otn (поля — `KARTOCHKA_8.md`); K23: ostatok_beta_gruppy | ostatok_dva (`KARTOCHKA_11.md`)",
    "dop.cena_z.okno": "целое 2..500 (или весь блок null) — окно SMA и σ цены бумаги (K21)",
    "dop.cena_z.porog": "число > 0, <= 6 — длинная разрешена при z цены < −порог, короткая при z цены > порог (K21)",
}


def proverit(p, imya, v):
    """Проверки K21 для набора правил p; v(условие, сообщение) бросает VariantOshibka."""
    h, b = p.vhod, p.vhod.baza
    v(60 <= h.beta_okno <= 500, f"{imya}.vhod.beta_okno: {h.beta_okno} вне 60..500")
    v(b in novye_bazy.S_BETA or h.beta_okno == BETA_OKNO, f"{imya}.vhod.beta_okno задан при baza={b!r} (действует только при {novye_bazy.S_BETA})")
    v((b in novye_bazy.S_GRUPPOJ) == bool(h.gruppy), f"{imya}.vhod.gruppy: нужно имя группировки при {novye_bazy.S_GRUPPOJ} и только при них")
    if b in novye_bazy.S_GRUPPOJ:
        try:
            novye_bazy.gruppirovka(h.gruppy)
            v(not (b in novye_bazy.BEZ_PAR and novye_bazy.parnaya(h.gruppy)),
              f"{imya}.vhod.gruppy: {h.gruppy!r} — группировка из пар, при baza={b!r} недопустима (K23)")
        except ValueError as e:
            v(False, f"{imya}.{e}")
    v(b not in novye_bazy.BEZ_SREDNEJ or p.vyhod.srednyaya.tip == "net",
      f"{imya}.vyhod.srednyaya.tip = {p.vyhod.srednyaya.tip!r}: выход «к средней» при baza={b!r} не определён (нужно net, выход по времени)")
    c = p.dop.cena_z
    if c is not None:
        v(2 <= c.okno <= 500, f"{imya}.dop.cena_z.okno: {c.okno} вне 2..500")
        v(0 < c.porog <= 6, f"{imya}.dop.cena_z.porog: {c.porog}")
