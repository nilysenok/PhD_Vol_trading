"""K51: общие ошибки загрузки четырёх полей круга 35 — `ves.storony`, `razryv_otkr.cel_posle`, `razryv_otkr.oborot_rang`, `razryv_otkr.mediana_maks`.

Все четыре: вместе друг с другом — ошибка; при `vtoroj_den`, `uderzhanie_dnej`, `povtor`, `limit`, `podtverzhdenie`, `stop`, `maks_signalov_storony`, `sila = diapazon`, `ves.po_sile` — ошибка (не нужны).
Совместимы с `porog_storon`, `zapret_korotkih`, `ili`, `ves.mnozhitel`, `maks_signalov`.
"""
POLYA = ("cel_posle", "oborot_rang", "mediana_maks")
INCOMPAT = ("vtoroj_den", "uderzhanie_dnej", "povtor", "limit", "podtverzhdenie", "stop", "maks_signalov_storony")


def obshchie(p, d, v, imya):
    """Общие проверки поля `imya` (путь для сообщений d) набора правил p с блоком `razryv_otkr`; v(условие, сообщение) бросает VariantOshibka."""
    r = p.razryv_otkr
    esti = [k for k in POLYA if getattr(r, k) is not None] + (["ves.storony"] if p.ves is not None and p.ves.storony is not None else [])
    v(len(esti) == 1, f"{d}: ves.storony, cel_posle, oborot_rang, mediana_maks вместе не определены ({', '.join(esti)})")
    v(all(getattr(r, k) is None for k in INCOMPAT) and r.sila != "diapazon",
      f"{d}: {imya} при {', '.join(INCOMPAT)}, sila = diapazon не определено")
    v(p.ves is None or p.ves.po_sile is None, f"{d}: {imya} при ves.po_sile не определено")
