"""M3: режим «годы до теста» (`--period validaciya`, Д-010 уточнение 4): переотбор с 01.01.2018 по правилам варианта, оценка
02.01.2018–30.12.2021. Кэш и цены обрезаются по 31.12.2021 ДО любых расчётов (m_chtenie.Kesh(konec=...)): доходность последнего
бара, которой нужна цена 2022 года, не используется (у конца ряда доходность 0, как в m_kesh.py). «Одни параметры на весь
период» — по данным до 01.01.2018. Обычный режим (`--period test`) не меняется. Запись в реестр попыток в этом режиме
запрещена (m_otbor.zapisat_reestr, rezhim != "test"); результаты — tables/m_validaciya.csv (m_validaciya.py)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402

import l2_yadro as Y  # noqa: E402
import l7_ocenka as O  # noqa: E402
import m_otbor as M  # noqa: E402
from a_obshchee import portfel_ravnye  # noqa: E402
from m_chtenie import Kesh  # noqa: E402

DATA_OTSECHKI = pd.Timestamp("2021-12-31")  # данные, цены и позиции позже — недоступны
NACHALO_OCENKI = pd.Timestamp("2018-01-01")
KONEC_OCENKI = pd.Timestamp("2021-12-30")
GODA = [2018, 2019, 2020, 2021]
REZHIM_VALIDACIYA = dict(nachalo=NACHALO_OCENKI, konec=DATA_OTSECHKI, fiks=NACHALO_OCENKI)
REZHIMY = {"test": None, "validaciya": REZHIM_VALIDACIYA}
SUFFIKS = "_2018_2021"


class OtkazRezhima(Exception):
    """Режим «годы до теста» получил данные или даты, недоступные в нём."""


def kesh_validacii(papka):
    """Кэш из папки, обрезанный по 31.12.2021 при первом обращении к рядам и позициям."""
    return Kesh(papka, konec=DATA_OTSECHKI)


def proverit_kesh(kesh):
    """Отказ, если кэш режима не обрезан по DATA_OTSECHKI (иначе до расчётов доступны данные 2022 года и позже)."""
    if kesh.konec is None or kesh.konec > DATA_OTSECHKI.to_datetime64():
        raise OtkazRezhima(f"режим validaciya: кэш не обрезан по {DATA_OTSECHKI.date()} (konec={kesh.konec})")
    for t in kesh.tikery:
        if pd.Timestamp(kesh.daty(t).max()) > DATA_OTSECHKI:
            raise OtkazRezhima(f"режим validaciya: {t}: есть даты после {DATA_OTSECHKI.date()}")


def pokazateli_perioda(tablica, rf, konec, goda):
    """Шесть показателей и число входов по таблице позиций (формат M.tablica_pozicij) до даты `konec` включительно — по тем же
    формулам, что l7_ocenka.ocenit (равные веса по всем бумагам таблицы, пропуск = 0), но годы и дата конца заданы параметром.
    Возвращает словарь: шесть ключей M.POKAZ, vhodov_vsego, bumag_bez_pozicij."""
    d = tablica[tablica["date"] <= konec].sort_values(["ticker", "date"]).reset_index(drop=True)
    god = [y for y in goda if (d["date"].dt.year == y).any()]
    ew = portfel_ravnye(d, rf, god)
    t = Y.stats_table(d)
    return {"sharpe_ew": Y.metrics(ew)["sharpe"], "dohodnost_pct": t["ann_ret_pct"].mean(),
            "ekspoziciya_pct": t["exposure"].mean(), "sdelok_vhodov_v_god": t["trades_yr"].mean(),
            "prosadka_pct": -t["max_dd_pct"].mean(), "dolya_pribylnyh_dnej_pct": t["win_rate"].mean(),
            "vhodov_vsego": int(t["entries"].sum()), "bumag_bez_pozicij": int((t["exposure"] == 0).sum())}


def pokazateli_validacii(tablica, rf):
    """pokazateli_perioda за 2018–2021; даты не раньше 01.01.2022 в таблице — отказ."""
    if len(tablica) and pd.Timestamp(tablica["date"].max()) > DATA_OTSECHKI:
        raise OtkazRezhima(f"режим validaciya: в таблице позиций есть дата {pd.Timestamp(tablica['date'].max()).date()}")
    return pokazateli_perioda(tablica, rf, KONEC_OCENKI, GODA)


def sverka_s_ocenit(tablica, rf, konec=O.P1_END):
    """Тот же расчёт по таблице, но годы — 2022–2025: используется тестом для сверки pokazateli_perioda с l7_ocenka.ocenit."""
    return pokazateli_perioda(tablica, rf, konec, Y.OOS_YEARS)
