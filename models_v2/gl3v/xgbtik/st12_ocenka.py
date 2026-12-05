"""ЕДИНАЯ команда dev-оценки для ВСЕХ ступеней (st2–st8, круги 3–5 — Т15, Т16, Т17), десять форм (обёртка над `st11_ocenka`):

  python3 -m models_v2.gl3v.xgbtik.st12_ocenka [--stupen T17l_0,T17p_0,T17o_0,T16s_0,...]

Регистрирует имена ступеней круга 5 (`st12_stages.register`, внутри — прежние), затем `st11_ocenka.main` (она повторно вызывает register прежних кругов — он только
добавляет имена — и включает десять форм); окно dev, файлы и формат — те же: без `--stupen` общий `OCENKA_dev_10form.csv`, с `--stupen` — `OCENKA_dev_10form_<ступени>.csv`.
Якоря ≥ 2022 не открываются; прежние `OCENKA_dev*.csv` не меняются.
"""
from __future__ import annotations

from . import st11_ocenka, st12_stages


def main(argv=None) -> None:
    st12_stages.register()
    st11_ocenka.main(argv)


if __name__ == "__main__":
    main()
