"""Формы Т2с15 и Т2с20 (карточка, запись «до счёта круга 4 (Т16, формы Т2с15, Т2с20)»): exp(ŷ + c·s²-обуч), c = 0,15 и 0,20 — к формам Т2с30 / Т2с35 / Т2с40 (`st9_forms`).

Формула та же, что у `st9_forms.shifted` (s² — дисперсия остатков на обучающей части итоговой модели якоря, столбец s2_tr; без переобучения); при c = 0,25 и 0,50
она побитно даёт Т2п и Т2а. Прежние модули не меняются: `enable()` в ЭТОМ процессе делает список форм десятиэлементным (exp, T2a, T2b, T2p, T2v, T2c15, T2c20, T2c30,
T2c35, T2c40) во всех модулях, где он импортирован, и оборачивает `ocenka.form_frames`. Включение — только в командах st11_*; после `st9_forms.enable()` и после
любого `register` (он сбрасывает список до пяти). Доля c выбирается по мере близости на шести числах ворот, а не по dev: подгонка одного параметра формы.
"""
from __future__ import annotations

from . import st6_forms, st9_forms

C_NEW = {"T2c15": 0.15, "T2c20": 0.20}
FORMS10 = st6_forms.FORMS5 + tuple(C_NEW) + tuple(st9_forms.C)


def enable() -> None:
    from . import ocenka, otchet_metrika, otchet_popytki, otchet_tablicy
    st9_forms.enable()
    for m in (ocenka, otchet_metrika, otchet_popytki, otchet_tablicy):
        m.FORMS = FORMS10
    if getattr(ocenka.form_frames, "_st11", False):
        return
    frames0 = ocenka.form_frames

    def form_frames(rows):
        out = frames0(rows)
        for name, c in C_NEW.items():
            if name in ocenka.FORMS:
                out[name] = st9_forms.shifted(rows, c)
        return {f: out[f] for f in ocenka.FORMS if f in out}  # порядок — как в FORMS

    form_frames._st11 = form_frames._st9 = True
    ocenka.form_frames = form_frames
