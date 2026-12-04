"""Четвёртая форма прогноза «Т2п» (карточка, Т8): exp(ŷ + s²-обуч/4), s² — дисперсия остатков на обучающей части итоговой модели.

Прежние команды (`ocenka`, `otchet_run`) остаются на трёх формах exp/T2a/T2b — их файлы и тесты не меняются. Единые команды листа 3
(`st3_ocenka`, `st3_otchet`) вызывают `enable()`: в ЭТОМ процессе список форм становится четырёхэлементным во всех модулях, где он
импортирован. Формула Т2п — в `ocenka.form_frames` (одна для dev и для отчёта круга).
"""
from __future__ import annotations

FORMS4 = ("exp", "T2a", "T2b", "T2p")


def enable() -> None:
    from . import ocenka, otchet_metrika, otchet_popytki, otchet_tablicy
    for m in (ocenka, otchet_metrika, otchet_popytki, otchet_tablicy):
        m.FORMS = FORMS4
