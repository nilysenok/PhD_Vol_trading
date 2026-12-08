"""K60: поле `razryv_otkr.bez_bumag` — постоянное исключение бумаг: сигналы названных бумаг не дают сделок.

Контракт — `KARTOCHKA_43.md`, «Определение новых полей»; принятые прочтения — `DVIZHOK.md`, «Дополнение K60».
Сигналы исключённых бумаг входят в счёт `maks_signalov` (одиночность считается по всему составу: `chislo_signalov` поля не знает), сделок по ним нет (допуск баров, `vnutridnevnye.dopusk`).
Список у каждой стратегии свой. Пустой список — ошибка загрузки (поведение «ничего не исключать» — `null`); неизвестный тикер, повтор, не строка — ошибка загрузки.
"""
from . import obshchee_k53 as ob53
from .shirota import BUMAGI

DOPUSTIMO = {
    "razryv_otkr.bez_bumag": "список тикеров из 17 бумаг диссертации (K60; непустой, без повторов; неизвестный тикер, пустой список — ошибка загрузки; при sila = z | polosa_doh | atr | z_mad | polosa_mad; совместимо с porog_storon, "
                             "zapret_korotkih, ili, zapas_do_celi, maks_signalov, ves.mnozhitel, ves.posle, ves.tormoz, otrasl_odin, vchera_obem, sklonnost, filtr_korotkih; прочие необязательные поля блока — ошибка загрузки) — по названным "
                             "бумагам сделок нет; сигналы названных бумаг входят в счёт maks_signalov; список у S1 и S2 свой",
}


def proverit(p, r, d, v):
    """Ошибки загрузки `bez_bumag` блока r набора правил p (d — путь для сообщений); v(условие, сообщение) бросает VariantOshibka. null — ничего не проверяется."""
    b = r.bez_bumag
    if b is None:
        return
    v(len(b) > 0, f"{d}.bez_bumag: пустой список (исключать нечего — null)")
    v(all(isinstance(t, str) and t in BUMAGI for t in b), f"{d}.bez_bumag: {b!r} (тикеры только из {', '.join(BUMAGI)})")
    v(len(set(b)) == len(b), f"{d}.bez_bumag: {b!r} (повтор тикера)")
    ob53.obshchie(p, r, d, v, "bez_bumag")


def isklyucheno(r, tiker):
    """True — бумага `tiker` исключена блоком r."""
    return r.bez_bumag is not None and tiker in r.bez_bumag
