"""Команда dev-оценки для ступеней сверки IRAO новой версии (X-021 п. 2), одиннадцать форм (обёртка над `st14_ocenka`):

  python3 -m models_v2.gl3v.xgbtik.st21_ocenka [--stupen T12_18gp12_d,T12_18gp12]

Окно dev и формат — как у `st14_ocenka` (даты прогноза 2017–2021, t⁺ ≤ 31.12.2021; якоря ≥ 2022 не открываются; 2019 не выдаётся). Без `--stupen` — T12_18gp12_d и база T12_18gp12 рядом.
Файл пишется в `docs/plany/xgb/tik/krug_7/OCENKA_dev_L7.csv` (`st14_ocenka.out_path` заменена на время вызова; `register` ступеней только добавляет имена, поэтому повторный вызов внутри
`st14_ocenka.main` имена st21 не стирает).
"""
from __future__ import annotations

from . import st14_ocenka, st21_stages
from .consts import DOC

OUT = DOC / "krug_7" / "OCENKA_dev_L7.csv"
DEFAULT = "T12_18gp12_d,T12_18gp12"


def main(argv=None) -> None:
    argv = list(argv) if argv is not None else []
    if "--stupen" not in argv:
        argv += ["--stupen", DEFAULT]
    st21_stages.register()
    prev = st14_ocenka.out_path
    st14_ocenka.out_path = lambda _stupeni: OUT
    try:
        st14_ocenka.main(argv)
    finally:
        st14_ocenka.out_path = prev


if __name__ == "__main__":
    main()
