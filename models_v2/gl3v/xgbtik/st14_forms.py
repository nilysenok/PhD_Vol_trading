"""Форма Т2с45 (карточка, запись «до счёта круга 6 (Т18)»): exp(ŷ + 0,45·s²-обуч) — к десяти формам (`st11_forms`): одиннадцать.

Формула та же, что у `st9_forms.shifted` (s² — дисперсия остатков на обучающей части итоговой модели якоря, столбец s2_tr; без переобучения); между Т2п (0,25) и Т2а (0,50).
Прежние модули не меняются: `enable()` в ЭТОМ процессе делает список форм одиннадцатиэлементным во всех модулях, где он импортирован, и оборачивает `ocenka.form_frames`.
Включение — только в командах st14_*, ПОСЛЕ любого `register` (он сбрасывает список до пяти). Доля c выбирается по мере близости на числах ворот, а не по dev: подгонка параметра формы.
"""
from __future__ import annotations

from . import st9_forms, st11_forms

C_NEW = {"T2c45": 0.45}
FORMS11 = st11_forms.FORMS10 + tuple(C_NEW)


def enable() -> None:
    from . import ocenka, otchet_metrika, otchet_popytki, otchet_tablicy
    st11_forms.enable()
    for m in (ocenka, otchet_metrika, otchet_popytki, otchet_tablicy):
        m.FORMS = FORMS11
    if getattr(ocenka.form_frames, "_st14", False):
        return
    frames0 = ocenka.form_frames

    def form_frames(rows):
        out = frames0(rows)
        for name, c in C_NEW.items():
            if name in ocenka.FORMS:
                out[name] = st9_forms.shifted(rows, c)
        return {f: out[f] for f in ocenka.FORMS if f in out}  # порядок — как в FORMS

    form_frames._st9 = form_frames._st11 = form_frames._st14 = True
    ocenka.form_frames = form_frames
