"""ЕДИНАЯ команда dev-оценки для ВСЕХ ступеней (прежних, Т13 и круга 2 — Т14, Т6_14), пять форм exp / T2a / T2b / T2p / T2v:

  python3 -m models_v2.gl3v.xgbtik.st8_ocenka [--stupen T6_14u75,T6_14u50,T6_13_a,...]

Регистрирует имена ступеней круга 2 и вызывает `st7_ocenka.main` (→ `st6_ocenka.main`; окно dev: даты прогноза 2017–2021, t⁺ ≤ 31.12.2021; 2019 не выдаётся;
файлы якорей ≥ 2022 не открываются). Без `--stupen` пишет общий `OCENKA_dev_5form.csv`; с `--stupen` — отдельный `OCENKA_dev_5form_<ступени>.csv`.
"""
from __future__ import annotations

from . import st7_ocenka, st8_stages


def main(argv=None) -> None:
    st8_stages.register()
    st7_ocenka.main(argv)


if __name__ == "__main__":
    main()
