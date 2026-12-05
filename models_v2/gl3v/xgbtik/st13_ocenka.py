"""Команда dev-оценки для ступеней сверки X-017 (обёртка над `st12_ocenka` → `st11_ocenka`), десять форм:

  python3 -m models_v2.gl3v.xgbtik.st13_ocenka --stupen T12_17o_d,T12_17o_d5,T17o_5d,T17o_5d5

Окно dev и формат — как у `st11_ocenka` (даты прогноза 2017–2021, t⁺ ≤ 31.12.2021; якоря ≥ 2022 не открываются). Файл пишется не в `docs/plany/xgb/tik/`, а в
`docs/plany/xgb/tik/sverka_irao/OCENKA_dev_10form_<ступени>.csv` (`st11_ocenka.out_path` заменена в этом процессе).
"""
from __future__ import annotations

from . import st11_ocenka, st12_ocenka, st13_stages
from .consts import DOC

OUT = DOC / "sverka_irao"
_OUT0 = st11_ocenka.out_path


def out_path(stupeni: str | None):
    OUT.mkdir(parents=True, exist_ok=True)
    return OUT / _OUT0(stupeni).name


def main(argv=None) -> None:
    st13_stages.register()
    st11_ocenka.out_path = out_path
    st12_ocenka.main(argv)


if __name__ == "__main__":
    main()
