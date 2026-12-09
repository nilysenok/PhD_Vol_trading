"""K67: общее для текста пакета пары — чтение готовых файлов каталога `pravila/` (только они), статус «вып. / нет» от `mera.CELI`, формат таблиц.
Цены и каталог `out/` не читаются; ничего не пересчитывается и не пишется, кроме двух файлов пакета (пишет `para_paket_tekst`)."""
from pathlib import Path

import pandas as pd

from . import paket_tablicy as pt
from .mera import CELI, KLYUCHI_MERY, otstavanie
from .otchet_tablica import chislo as ch

SHIRINA = 60
SREZY = (("razrabotka", "разраб."), ("osnovnoj", "осн."), ("2022_2025", "22-25"))
NAZV = {"sharpe_izbytochnyj": "Шарп", "dohodnost_pct": "Доходность, %", "prosadka_pct": "Просадка, %", "pribylnyh_pct": "Прибыльных дней, %"}
OPREDELENIE = "с дивидендами"
ISPOLNENIE = "по карточкам (внутридневной член BF02 — следующий бар, дневной AY06 — закрытие t)"


class Kat:
    """Готовые файлы одного каталога. Всё чтение — через `csv` и `tekst`; других путей нет."""

    def __init__(self, kat):
        self.kat, self._k = Path(kat), {}

    def put(self, imya):
        return self.kat / imya

    def csv(self, imya):
        if imya not in self._k:
            p = self.put(f"{imya}.csv")
            if not p.exists():
                raise FileNotFoundError(f"нет {p.name} в {self.kat}")
            self._k[imya] = pd.read_csv(p)
        return self._k[imya]

    def tekst(self, imya):
        p = self.put(imya)
        if not p.exists():
            raise FileNotFoundError(f"нет {p.name} в {self.kat}")
        return p.read_text(encoding="utf-8")


def blok(stroki):
    """Строки в блок кода; строка шире 60 знаков — ошибка, не обрезка (готовая `paket_tablicy.v_kod`)."""
    return pt.v_kod(stroki)


def vypolneno(s, k, znachenie):
    """Цель показателя k стратегии s выполнена: отставание от `mera.CELI` равно нулю (для просадки сравниваются модули)."""
    return otstavanie(k, float(znachenie), CELI[s][k]) <= 0.0


def nevypolnennye(stroka):
    """Множество «S1_prosadka_pct», … невыполненных целей строки (по `mera.CELI`, не по текстовому столбцу csv)."""
    return {f"{s}_{k}" for s in ("S1", "S2") for k in KLYUCHI_MERY if not vypolneno(s, k, stroka[f"{s}_{k}"])}


def status(s, stroka):
    """«вып.» — выполнены все четыре цели стратегии s на этой строке; иначе «нет»."""
    return "вып." if all(vypolneno(s, k, stroka[f"{s}_{k}"]) for k in KLYUCHI_MERY) else "нет"


def sverit_s_csv(stroka):
    """Невыполненные цели по `mera.CELI` совпали со столбцом `ne_vypolneny` файла; иначе ошибка (файл и правило разошлись)."""
    v = stroka.get("ne_vypolneny")
    iz_csv = set() if v is None or pd.isna(v) or v == "" else set(str(v).split(";"))
    if iz_csv != nevypolnennye(stroka):
        raise ValueError(f"{stroka.get('imya')} / {stroka.get('srez')}: цели по mera.CELI {sorted(nevypolnennye(stroka))} != ne_vypolneny {sorted(iz_csv)}")


def strochka(df, imya, srez, **kw):
    """Одна и только одна строка (imya, srez [, столбец=значение]) — иначе ошибка."""
    x = df[(df["imya"] == imya) & (df["srez"] == srez)]
    for k, v in kw.items():
        x = x[x[k] == v]
    if len(x) != 1:
        raise ValueError(f"найдено строк {len(x)} для {imya} / {srez} {kw}, нужна одна")
    return x.iloc[0]


def pct(x, znakov=1, shirina=7):
    """Доля 0…1 → проценты, как число с шириной."""
    return ch(None if x is None or pd.isna(x) else float(x) * 100.0, znakov, shirina)


def shapka(period, istochnik, opredelenie=OPREDELENIE, ispolnenie=ISPOLNENIE):
    """Подпись под таблицей: период, определение, исполнение, файл-источник (готовая `paket_tablicy.shapka`)."""
    return pt.shapka(period, opredelenie, ispolnenie, istochnik)
