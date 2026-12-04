"""ЕДИНАЯ команда dev-оценки для ВСЕХ ступеней (st2–st8 и круга 3 — Т15, Т12_15), восемь форм exp / T2a / T2b / T2p / T2v / T2c30 / T2c35 / T2c40:

  python3 -m models_v2.gl3v.xgbtik.st10_ocenka [--stupen T15_0,T15j_0,T13_0,...]

Регистрирует имена ступеней круга 3 и вызывает `st9_ocenka.main` (окно dev: даты прогноза 2017–2021, t⁺ ≤ 31.12.2021; 2019 не выдаётся; файлы якорей ≥ 2022
не открываются). Без `--stupen` пишет общий `OCENKA_dev_8form.csv`; с `--stupen` — отдельный `OCENKA_dev_8form_<ступени>.csv`.
"""
from __future__ import annotations

from . import st9_ocenka, st10_stages


def main(argv=None) -> None:
    st10_stages.register()
    st9_ocenka.main(argv)


if __name__ == "__main__":
    main()
