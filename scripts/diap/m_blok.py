"""M3: новые рычаги круга 2 (карточка K2, «Новые поля движка»).
vybor_ex = "blok" / vybor_sig = "blok": по бумаге на окне отбора средний критерий по всем допустимым конфигурациям каждой
точки слоя исполнения (сигнальной точки); берётся точка с наибольшим средним (при равенстве — меньший номер точки), K лучших
конфигураций — только внутри неё. Заданы оба — сначала точка слоя исполнения, затем сигнальная точка внутри неё.
sostav = "po_srednemu_setki_okna": торгуются бумаги, у которых средний по сетке Шарп на окне отбора (при комиссии отбора
варианта) строго выше медианы по бумагам; у остальных позиция 0, делитель портфеля остаётся 17.
Номер конфигурации: (i_sig·n_rm + i_rm)·n_ex + i_ex (m_chtenie.Kesh)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import m_yadro as YD  # noqa: E402


def _luchshaya_tochka(dopustimo, ocenka, tochka, n):
    """dopustimо & (конфигурация в точке с наибольшим средним критерием); нет допустимых — маска без изменений."""
    chislo = np.bincount(tochka[dopustimo], minlength=n)
    if not chislo.any():
        return dopustimo
    summa = np.bincount(tochka[dopustimo], weights=ocenka[dopustimo], minlength=n)
    srednee = np.where(chislo > 0, summa / np.maximum(chislo, 1), -np.inf)
    return dopustimo & (tochka == int(np.argmax(srednee)))


def suzit_blok(dopustimo, ocenka, razmer, vybor_ex, vybor_sig):
    """Маска допустимых конфигураций, суженная до лучшей точки слоя исполнения и/или сигнальной точки."""
    n_sig, n_rm, n_ex = razmer
    c = np.arange(n_sig * n_rm * n_ex)
    if vybor_ex == "blok":
        dopustimo = _luchshaya_tochka(dopustimo, ocenka, c % n_ex, n_ex)
    if vybor_sig == "blok":
        dopustimo = _luchshaya_tochka(dopustimo, ocenka, c // (n_rm * n_ex), n_sig)
    return dopustimo


def srednij_sharp_setki(st_u, index, n_barov, maska):
    """Средний по конфигурациям сетки (маска) Шарп окна: st_u — статистики уникальных рядов, index — ряд каждой конфигурации."""
    sh = YD.ocenki(st_u, n_barov, "sharp")[0][index]
    return float(sh[maska].mean())


def vyshe_mediany(srednie):
    """Множество бумаг со средним строго выше медианы по бумагам словаря {бумага: среднее} (17 бумаг — 8)."""
    if not srednie:
        return set()
    med = float(np.median(list(srednie.values())))
    return {t for t, x in srednie.items() if x > med}
