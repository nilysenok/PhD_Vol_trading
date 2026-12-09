"""K53: общие ошибки загрузки полей круга 36 — `razryv_otkr.dolya_oborota`, `razryv_otkr.za_diapazon`, `razryv_otkr.sila` = `atr` | `z_mad` | `polosa_mad`.

Совместимы с `porog_storon`, `zapret_korotkih`, `ili`, `ves.mnozhitel`, `maks_signalov`, `cel`, `vyhod_vremya` и между собой; с прочими необязательными полями блока (`CUZHIE`) и с `ves.po_sile`, `ves.storony` — ошибка загрузки.
Модуль без импортов: его константы нужны `storony.py` и `ili.py`, которые подключаются из `vnutridnevnye`.
"""
NOVYE_SILY = ("atr", "z_mad", "polosa_mad")
SILY_DOPUSK = ("z", "polosa_doh", *NOVYE_SILY)      # `sila` блока, при которой допустимы поля круга 36
CUZHIE = ("maks", "stop", "otn_10", "otnositelno_indeksa", "vnutri", "podtverzhdenie", "obem_otkr", "vchera", "vchera_sigma", "limit", "pereryv", "bez_otsechki", "filtr_dlinnyh",
          "uderzhanie_dnej", "vtoroj_den", "maks_signalov_storony", "cel_storon", "povtor", "cel_posle", "oborot_rang", "mediana_maks")

S_STOPOM = ("zapas_do_celi", "ves.posle")      # K63: поля, совместимые с `razryv_otkr.stop` (определение K36)


def obshchie(p, r, d, v, imya):
    """Общие проверки поля `imya` (путь для сообщений d) набора правил p с блоком r; v(условие, сообщение) бросает VariantOshibka."""
    v(r.sila in SILY_DOPUSK, f"{d}: {imya} при sila = {r.sila!r} не определено (допустимы {', '.join(SILY_DOPUSK)})")
    zanyato = [k for k in CUZHIE if getattr(r, k) is not None and not (k == "stop" and imya in S_STOPOM)]      # K63: `stop` допустим у `zapas_do_celi`, `ves.posle`
    v(not zanyato, f"{d}: {imya} при {', '.join(zanyato)} не определено")
    v(p.ves is None or (p.ves.po_sile is None and p.ves.storony is None), f"{d}: {imya} при ves.po_sile, ves.storony не определено")
