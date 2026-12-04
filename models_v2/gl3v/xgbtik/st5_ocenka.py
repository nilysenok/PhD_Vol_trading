"""ЕДИНАЯ команда dev-оценки для ВСЕХ ступеней (прежних и листов 2–5), четыре формы exp / T2a / T2b / T2p:

  python3 -m models_v2.gl3v.xgbtik.st5_ocenka [--stupen T10_a,T5b,T6_5b,T10_b,...]   (по умолчанию — все известные ступени)

Регистрирует имена ступеней листов 2–5 и вызывает `st3_ocenka.main` (окно dev: даты прогноза 2017–2021, t⁺ ≤ 31.12.2021; пишет
`docs/plany/xgb/tik/OCENKA_dev_4formy.csv`).
"""
from __future__ import annotations

from . import st3_ocenka, st5_stages


def main(argv=None) -> None:
    st5_stages.register()
    st3_ocenka.main(argv)


if __name__ == "__main__":
    main()
