"""ЕДИНАЯ команда dev-оценки для ВСЕХ ступеней (прежних и Т13), пять форм exp / T2a / T2b / T2p / T2v:

  python3 -m models_v2.gl3v.xgbtik.st7_ocenka [--stupen T13_0,T13_a,T6_13_a,T3a,T6a,...]

Регистрирует имена ступеней листов 2–7 и вызывает `st6_ocenka.main` (окно dev: даты прогноза 2017–2021, t⁺ ≤ 31.12.2021; 2019 не выдаётся).
Без `--stupen` пишет общий `OCENKA_dev_5form.csv`; с `--stupen` — отдельный `OCENKA_dev_5form_<ступени>.csv`, общий не обрезается.
"""
from __future__ import annotations

from . import st6_ocenka, st7_stages


def main(argv=None) -> None:
    st7_stages.register()
    st6_ocenka.main(argv)


if __name__ == "__main__":
    main()
