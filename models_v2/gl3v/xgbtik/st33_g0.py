"""Форма G0 круга 9 в реестрах форм ТЕКУЩЕГО процесса — устойчиво к повторной регистрации.

`st29_forms.enable()` добавляет G0 в `ocenka.FORMS` один раз за жизнь обёртки `form_frames` (флаг `_st29`), а `st14_forms.enable()` при каждом вызове возвращает список форм к одиннадцати.
Поэтому после второй регистрации в том же процессе (`sravn_data.load_xgb` зовёт её на каждом горизонте) G0 терялась бы из списка, хотя обёртка уже стоит. `enable()` ставит обёртку и
возвращает G0 в списки форм модулей отчёта, если её там нет. Реестры возвращает на место `st22_stages.restored()`.
"""
from __future__ import annotations

from . import st29_forms


def enable() -> None:
    from . import ocenka, otchet_metrika, otchet_popytki, otchet_tablicy
    st29_forms.enable()
    for m in (ocenka, otchet_metrika, otchet_popytki, otchet_tablicy):
        if st29_forms.G0 not in m.FORMS:
            m.FORMS = tuple(m.FORMS) + (st29_forms.G0,)
