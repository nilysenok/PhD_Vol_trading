"""Контрпримеры к BI03_HISTORY.md. Только вымышленные бары и проводки.

Форматы установлены статически по коду С2. В этом файле нет чтения данных.

* attribution.py:16–27,53–80 даёт ATTRIBUTION с числом сделок, активностью,
  суммами каждой части по годам и без трёх лучших дат, средней занятостью.
  Проверяемые по ходу расчёта дневные матрицы частей остаются в памяти.
* common_days.py:9–19,33–64 даёт COMMON с годовыми темпами и пересечениями
  BI03 с 84C, 90A, 97A. control_dev.py:55–99 собирает обе части, в двух
  режимах использует общие исполнения. Новый запуск затрагивает и BF02.
* series02/reference.py:17–37 сохраняет calendar02a/reference.npz с days,
  net в рублях и exp портфеля. Подпись указана в series02/VERIFY98.md:25.

Возможная сверка после отдельного допуска, START и проверки подписей.
Сопоставить 1 709 дат 27.03.2015–30.12.2021. По отдельным разрешённым M10
17 бумаг и индекса и срезу выплат восстановить AY06 с тем же прогревом
и закрытием. Внешний sborka_schet.py:53–73 возвращает ряды до веса сборки.
На общем календаре заполнить нулями пропущенные дни каждой бумаги, усреднить
net по 17 и умножить на 10 млн. Остаток BF02 до веса равен (net−1,4·AY06)/1,23.
Сверить годовые суммы, исключение трёх дат и 2020, вывести интервалы знаков
для остатков в пределах погрешности. Пересчёт AY06 нуждается во второй
независимой проверке. Тождество суммы с остатком выполнено по построению.
Из остатка неизвестны имя, слот и число приказов BF02. Занятость exp
требует поправки на взаимозачёт позиций по sborka_schet.py:35–50.
"""

import unittest
from fractions import Fraction
from math import log, sqrt
from statistics import mean, stdev


BF = Fraction(123, 100)
AY = Fraction(14, 10)


def bars(first, second, start=590, count=10):
    """Метки начала M10 в минутах от полуночи и цены открытия."""
    return tuple((start + 10 * i, first if i == 0 else second) for i in range(count))


def before(panel, minute):
    return tuple(tuple(b for b in row if b[0] <= minute) for row in panel)


def morning(panel, short_allowed=True):
    """Срез условий BF02 при P=100 и общей вчерашней истории всех бумаг."""
    returns = (0.01, -0.01) * 10
    center, sd = mean(returns), stdev(returns)
    signs = {}
    for j, row in enumerate(panel):
        if len(row) < 10:
            continue
        gap = row[0][1] / 100 - 1
        if gap < center - 2.5 * sd:
            signs[j] = 1
        elif gap > center + 2 * sd:
            signs[j] = -1
    # razryv_otkr.py:231–264,279–280,288–306,328–330
    orders = {}
    if len(signs) <= 5:
        for j, side in signs.items():
            if side < 0 and not short_allowed:
                continue
            target = (panel[j][0][1] + 100) / 2
            at, price = panel[j][1]
            if side * (target - price) / price >= 0.003:
                orders[j] = (at, price, target)
    return len(signs), orders


def evening(last_index_bars):
    """Срез AY06. Все предыдущие даты точно совпали, акция закончила день раньше."""
    history = [80] * 110 + [120] * 89
    stock = history + [120]
    index = history + [last_index_bars[-1][1]]
    spread = [log(c) - log(i) for c, i in zip(stock[-50:], index[-50:])]
    width = [0.8] * 50 + [0.2] * 14
    ranges = []
    for i, size in enumerate(width, start=len(stock) - len(width)):
        hi, lo = stock[i] + size / 2, stock[i] - size / 2
        ranges.append(max(hi - lo, abs(hi - stock[i - 1]), abs(lo - stock[i - 1])))
    atr = [mean(ranges[i - 14:i]) for i in range(len(ranges) - 49, len(ranges) + 1)]
    trend = stock[-1] > mean(stock) and index[-1] > mean(index)
    quiet = atr[-1] < mean(atr)
    z = (spread[-1] - mean(spread)) / max(stdev(spread), 1e-12)
    return trend, quiet, z


class ObservationTime(unittest.TestCase):
    def test_sixth_open_after_five_entries(self):
        early = (bars(97, 97.50),) * 5 + (bars(100, 100),) * 11
        neutral = early + (bars(100, 100, 630),)
        late = early + (bars(97, 97.50, 630),)
        short_day = early + (bars(97, 97.50, 630, 9),)
        five = {j: (600, 97.50, 98.50) for j in range(5)}
        self.assertEqual(before(neutral, 600), before(late, 600))
        self.assertEqual(before(late, 710), before(short_day, 710))
        self.assertEqual(morning(neutral), (5, five))
        self.assertEqual(morning(late), (6, {}))
        self.assertEqual(morning(short_day), (5, five))

    def test_tenth_bar_of_own_stock(self):
        peers = (bars(100, 100),) * 16
        nine = peers + (bars(97, 97.50, 600, 9),)
        ten = peers + (bars(97, 97.50, 600),)
        self.assertEqual(before(nine, 610), before(ten, 610))
        self.assertEqual(morning(nine), (0, {}))
        self.assertEqual(morning(ten), (1, {16: (610, 97.50, 98.50)}))

    def test_count_precedes_short_ban_and_price_filter(self):
        early = (bars(97, 97.50),) * 5 + (bars(100, 100),) * 11
        for extra in (bars(103, 103), bars(97, 98.49)):
            self.assertEqual(morning((extra,), short_allowed=False), (1, {}))
            self.assertEqual(morning(early + (extra,), short_allowed=False), (6, {}))

    def test_missing_deadline_selects_an_earlier_close(self):
        # vnutridnevnye.py:93–100, выхода по цели нет.
        until_1350 = tuple(range(590, 840, 10))
        regular = until_1350 + (840, 850)
        missing = until_1350 + (850,)
        self.assertEqual(regular[:len(until_1350)], missing[:len(until_1350)])
        self.assertEqual([max(t for t in case if t <= 840)
                          for case in (regular, missing)], [840, 830])

    def test_index_changes_after_stock_close(self):
        # Последний бар акции начинается в 18:40. Бар индекса 18:50
        # завершится уже после последнего закрытия акции.
        same = ((1120, 120), (1130, 120))
        higher = ((1120, 120), (1130, 121))
        self.assertEqual(same[:-1], higher[:-1])
        self.assertEqual(evening(same), (True, True, 0.0))
        trend, quiet, z = evening(higher)
        self.assertTrue(trend and quiet)
        self.assertAlmostEqual(z, -49 / sqrt(50))
        self.assertLess(z, -2.5)


class Attribution(unittest.TestCase):
    def test_common_path_and_leg_summaries_do_not_identify_joint_losses(self):
        # Одна неделя условного года, две раскладки уже взвешенных денег.
        # Комиссии и занятость частей по дням в этом примере фиксированы.
        first = ((-6, 2, -2, 4, 5, 6), (5, 1, -3, 7, 8, 9))
        second = ((2, -2, -6, 4, 5, 6), (-3, 5, 1, 7, 8, 9))
        for a, b in zip(first, second):
            self.assertCountEqual(a, b)  # Совпадает даже распределение по части.
        joint = []
        for bf, ay in (first, second):
            self.assertEqual([x + y for x, y in zip(bf, ay)], [-1, 3, -5, 11, 13, 15])
            joint.append(sum(x < 0 and y < 0 for x, y in zip(bf, ay)))
        self.assertEqual(joint, [1, 0])

    def test_one_known_leg_identifies_daily_net(self):
        # Общие даты, пропуск в AY06, две части взаимно погасились в день 3.
        bf = (12, -5, 0, 140)
        ay = {0: 6, 2: -4, 3: -123}
        total = [BF * x + AY * ay.get(i, 0) for i, x in enumerate(bf)]
        self.assertEqual(total[-1], 0)
        recovered = [(z - AY * ay.get(i, 0)) / BF for i, z in enumerate(total)]
        self.assertEqual(tuple(recovered), bf)

    def test_nonzero_float_residual_can_mean_zero(self):
        # Два имени. Взвешивание и сложение поменялись местами.
        x, y = 0.1, 0.2
        total = 1.4 * x + 1.4 * y
        residual = (total - 1.4 * (x + y)) / 1.23
        self.assertNotEqual(residual, 0)
        exact = AY * Fraction(x) + AY * Fraction(y) - AY * (Fraction(x) + Fraction(y))
        self.assertEqual(exact, 0)

    def test_exposure_requires_direction_and_ticker(self):
        # Одинаковые отдельные экспозиции, короткая BF02 в том же или другом имени.
        short = BF * Fraction(11, 10) / 55
        same_name, different_names = abs(AY - short), AY + short
        self.assertEqual(different_names - same_name, Fraction(492, 10000))
        self.assertLess((same_name - AY) / BF, 0)


if __name__ == "__main__":
    unittest.main()
