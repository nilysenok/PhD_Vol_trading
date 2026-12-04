"""ЕДИНАЯ команда dev-оценки (в том числе ступеней Т9), четыре формы exp / T2a / T2b / T2p:

  python3 -m models_v2.gl3v.xgbtik.st4_ocenka [--stupen T9n_a,T9d_a,T6_9n_a,...]

Регистрирует имена ступеней листов 2–4 и вызывает `st3_ocenka.main` (окно dev: даты прогноза 2017–2021, t⁺ ≤ 31.12.2021; пишет
`docs/plany/xgb/tik/OCENKA_dev_4formy.csv`).
"""
from __future__ import annotations

from . import st3_ocenka, st4_stages


def main(argv=None) -> None:
    st4_stages.register()
    st3_ocenka.main(argv)


if __name__ == "__main__":
    main()
