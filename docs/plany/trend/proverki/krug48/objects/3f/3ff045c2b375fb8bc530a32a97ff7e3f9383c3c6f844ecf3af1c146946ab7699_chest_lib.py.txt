"""Л12 (Т-003): варианты честного отбора A (S3, S4, daily) — конфигурации, цели, мера, планки, показатели, реестр.

Сетка круга 1 — `docs/plany/trend/CHEST_KARTOCHKA.md` (не менять). Определения показателей — `a_itog_lib` (те же, что дали
справочные строки б, г A_ITOG.md). Данные позже 2026-02-27 не читаются (обрезка при чтении).
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import a_itog_lib as AI  # noqa: E402
import sharpe_pech_lib as L  # noqa: E402

ROOT = AI.ROOT
OUT = ROOT / "docs" / "plany" / "trend" / "chest"
REESTR = OUT / "reestr.csv"
SPRAV = ROOT / "docs" / "plany" / "trend" / "a_sprav"
YEARS = (2022, 2023, 2024, 2025)
STRATS = ("S3", "S4")
PRINTED = AI.PRINTED
IND = AI.IND                                     # sharpe, ret, expo, tpy, dd, wr
PLANKI = (5, 10, 20)
COMMON_RU = {"rank": "средний ранг", "ust": "доля прибыльных пар", "port": "Шарп портфеля с равными весами по 17 бумагам на обучении",
             "rank_ret": "средний ранг по доходности", "rank_rr": "средний ранг по отношению доходности к просадке",
             "rankx": "средний ранг по избыточному Шарпу (ставка — ряд репозитория, даты до 1 января Y)",
             "cell": "средний ранг по ячейкам (бумага × календарный год обучения), Шарп ячейки",
             "rank_med": "медианный ранг по бумагам", "rank_p80": "80-й процентиль рангов по бумагам",
             "sector": "средний ранг внутри отраслевой группы (пять групп; свои наборы у каждой группы)",
             "rankw": "средний ранг по Шарпу с экспоненциальными весами дней (полураспад 504 сессии)",
             "rank_medx": "медианный ранг по бумагам по избыточному Шарпу (ставка — ряд репозитория, даты до 1 января Y)",
             "rank_mede": "медианный ранг по бумагам по доходности на единицу экспозиции (Σ net после комиссии отбора / Σ |позиции| на обучении)"}
POINT_RU = {"": "канал 20 баров; ATR 10 × 3", "ugol": "«медленный угол» сетки: канал 25 баров; ATR 20 × 3,5"}
GROUPS = {"нефть и газ": ("LKOH", "TATN", "NVTK"), "финансы": ("SBER", "VTBR", "MOEX"), "энергетика": ("HYDR", "IRAO", "OGKB"),
          "сырьё": ("ALRS", "MTLR", "PHOR"), "прочие": ("MGNT", "MTSS", "RTKM", "AFLT", "LSRG")}
HALF_LIFE = 504                                  # полураспад весов дней: 2 года × 252 сессии
KOMB_PARTS = ("OB-040", "OBW-040", "OBM-080")     # круг 7, № 79: среднее позиций трёх готовых вариантов
META_RULES = ("R-040", "O3-040", "OB-040", "UZ-040", "VSE-SR")
META_TEXT = ("правило отбора для года Y выбирается по прошлому: из пяти правил (" + ", ".join(META_RULES) + ") — то, у которого наибольший торговый Шарп "
             "портфеля с равными весами по 17 бумагам после комиссии 0,05 % на честных псевдовневыборочных годах 2019 … Y−1 (отдельно для S3 и S4; параметры "
             "каждого года y — только по данным до 1 января y); в году Y действуют позиции выбранного правила")


def group_of(ticker):
    """Отраслевая группа бумаги (карточка, круг 3, № 46); бумага вне групп — ошибка, не «прочие» по умолчанию."""
    for g, ts in GROUPS.items():
        if ticker in ts:
            return g
    raise KeyError(f"бумага {ticker} не входит ни в одну группу")


@dataclass(frozen=True)
class Cfg:
    """Конфигурация варианта. window: code (как в коде: до конца года Y) | expand (до 1 января Y) | lastK | fixed (до 1 января 2022)."""
    name: str
    num: int = 0
    comm: float = 0.0040                         # комиссия отбора
    window: str = "expand"
    K: int = 0
    bar: str = "excl"                            # excl: бар с доходностью на первом закрытии Y исключён из критерия | zaplata: как в do_goda_Y
    criterion: str = "sharpe"                    # sharpe | ust (доля прибыльных календарных лет, затем Шарп) | excess (избыточный Шарп, круг 3)
    main_filter: bool = True
    ensemble: str = "vote10"                     # vote10 | mean5 | mean10 | vote30 | vote100 (общие) | gridmean | gridvote (без отбора, вся грубая сетка) | g7 | g10 (круг 6: порог голосования)
    sig: str = "full"                            # full | narrow
    common: str = ""                             # "" | rank | ust | port | rank_ret | rank_rr | rankx | cell | rank_med | rank_p80 | sector | rankw (круг 3) | rank_medx (круг 5) | rank_mede (круг 6)
    lit: bool = False
    vse: bool = False                            # круг 2: без отбора, вся грубая сетка (сигнал × каждая 3-я комбинация риска), исполнение как в LIT
    note: str = ""
    pool: str = "top30"                          # круг 4: top30 — пул общих параметров = 30 лучших наборов каждой бумаги; grid — вся грубая сетка (№ 52)
    derived: str = ""                            # круг 4: meta | blend — позиции собираются из готовых выходов (chest_k4), своего отбора нет; круг 7: mean3 (chest_k6)
    years: tuple = ()                            # годы отбора; пусто = 2022–2025 (псевдовневыборочные годы META — chest_k4.PSEUDO)
    point: str = ""                              # круг 7, без отбора (lit): "" — литературная точка (канал 20; ATR 10 × 3) | ugol — «медленный угол» (канал 25; ATR 20 × 3,5)
    trail_off: bool = False                      # круг 7: трейлинг отключён (trail_atr_mult = 99 в сетке кода): у lit — управление риском точки; у общих параметров — пул только из таких наборов
    slow: bool = False                           # круг 7, vse (№ 78): «медленная» половина грубой сетки (S3: канал ≥ 20; S4: множитель ATR ≥ 3)

    def sel_key(self):
        """Всё, что влияет на отбор наборов бумаги (без способа ансамбля и без способа выбора общих): варианты с равным ключом делят отбор."""
        return (self.comm, self.window, self.K, self.bar, self.criterion, self.main_filter, self.sig, bool(self.common), self.lit, self.vse,
                self.pool, self.years, self.point, self.trail_off, self.slow)

    def describe(self):
        if self.derived == "meta":
            return META_TEXT
        if self.derived == "blend":
            return "позиция = ½ позиции OB-040 + ½ позиции VSE-SR (стягивание к среднему по сетке)"
        if self.derived == "mean3":
            return "позиция = среднее позиций трёх вариантов: " + ", ".join(KOMB_PARTS) + " (по трети каждого; дробная)"
        w = {"code": "как в коде (до конца года Y)", "expand": "с начала данных до 1 января Y", "lastK": f"последние {self.K} лет до Y",
             "fixed": "с начала данных до 1 января 2022, одни параметры на 2022–2025"}[self.window]
        parts = [f"окно: {w}", f"комиссия отбора {self.comm * 100:.2f} %", f"бар на стыке: {'исключён' if self.bar == 'excl' else 'как в заплате'}"]
        if self.lit and (self.point or self.trail_off):
            return (f"без отбора: {POINT_RU[self.point]}; управление риском — " + (
                "первый элемент сетки кода с отключённым трейлингом (trail_atr_mult = 99; начальный стоп — как у первого элемента сетки)" if self.trail_off
                else "первый элемент сетки кода") + "; исполнение — первый элемент сетки")
        if self.lit:
            return "; ".join(["без отбора: канал 20 баров; ATR 10 × 3; RM и исполнение — первые значения сеток кода"])
        if self.vse and self.slow:
            return ("без отбора: «медленная» половина грубой сетки (S3: канал ≥ 20; S4: множитель ATR ≥ 3) × каждая 3-я комбинация управления риском, исполнение — первый "
                    "элемент сетки (как в LIT); позиция = среднее позиций (дробная)")
        if self.vse:
            return "без отбора: все комбинации грубой сетки (сигналы × каждая 3-я комбинация управления риском), исполнение — первый элемент сетки (как в LIT); " + (
                "позиция = среднее позиций (дробная)" if self.ensemble == "gridmean" else "голосование большинства")
        parts.append("критерий: " + {"sharpe": "Шарп после комиссии", "ust": "доля прибыльных лет, затем Шарп",
                                     "excess": "избыточный Шарп после комиссии (ставка — ряд репозитория, даты до 1 января Y)"}[self.criterion])
        parts.append("основной фильтр " + ("вкл" if self.main_filter else "выкл"))
        parts.append({"vote10": "ансамбль: голосование 10", "mean5": "ансамбль: среднее 5", "mean10": "ансамбль: среднее 10",
                      "vote30": "ансамбль: голосование 30", "vote100": "ансамбль: голосование 100", "single": "без ансамбля: один набор",
                      "mean30": "ансамбль: среднее 30", "g7": "ансамбль: позиция открыта, только если за неё не менее 7 из 10 наборов",
                      "g10": "ансамбль: позиция открыта, только если за неё все 10 наборов"}[self.ensemble])
        if self.sig == "narrow":
            parts.append("узкая сетка сигнала")
        if self.common:
            parts.append("общие параметры на 17 бумаг: " + COMMON_RU[self.common])
        if self.pool == "grid":
            parts.append("пул кандидатов — вся грубая сетка (сигнал × каждая 3-я комбинация управления риском, исполнение — первый элемент сетки)")
        if self.trail_off:
            parts.append("пул кандидатов — только наборы с отключённым трейлингом (trail_atr_mult = 99)")
        return "; ".join(parts)


def _pair(num, tag, **kw):
    return [Cfg(name=f"{tag}-040", num=num, comm=0.0040, **kw), Cfg(name=f"{tag}-005", num=num + 1, comm=0.0005, **kw)]


def krug1():
    """24 варианта карточки (CHEST_KARTOCHKA.md, круг 1) в порядке номеров; № 1, 2 — в режиме «бар исключён»."""
    v = _pair(1, "R")
    for num, tag, k in ((3, "O2", 2), (5, "O3", 3), (7, "O5", 5)):
        v += _pair(num, tag, window="lastK", K=k)
    v += _pair(9, "F21", window="fixed")
    v += _pair(11, "OB", common="rank")
    v += _pair(13, "U5", ensemble="mean5")
    v += _pair(15, "U10", ensemble="mean10")
    v += [Cfg(name="LIT", num=17, comm=0.0, lit=True)]
    v += _pair(18, "UZ", sig="narrow")
    v += _pair(20, "UST", criterion="ust", main_filter=False)
    v += [Cfg(name="UST-OB-005", num=22, comm=0.0005, criterion="ust", main_filter=False, common="ust")]
    v += _pair(23, "BF", main_filter=False)
    return v


def krug2():
    """12 вариантов карточки (CHEST_KARTOCHKA.md, круг 2, № 25–36) в порядке номеров. Все с баром стыка «исключён»."""
    v = [Cfg(name=f"OB{k}-040", num=n, window="lastK", K=k, common="rank") for n, k in ((25, 2), (26, 3), (27, 5))]
    v += [Cfg(name="OBF21-040", num=28, window="fixed", common="rank"), Cfg(name="OBU10-040", num=29, common="rank", ensemble="mean10"),
          Cfg(name="OB30-040", num=30, common="rank", ensemble="vote30")]
    v += [Cfg(name="OBP-040", num=31, common="port"), Cfg(name="OBP-005", num=32, comm=0.0005, common="port"),
          Cfg(name="OBD-040", num=33, common="rank_ret"), Cfg(name="OBK-040", num=34, common="rank_rr"),
          Cfg(name="VSE-SR", num=35, comm=0.0, vse=True, ensemble="gridmean"), Cfg(name="VSE-GOL", num=36, comm=0.0, vse=True, ensemble="gridvote")]
    return v


def krug3():
    """10 вариантов карточки (CHEST_KARTOCHKA.md, круг 3, № 39–48) в порядке номеров. Все с баром стыка «исключён». Пул кандидатов общих
    параметров — как в кругах 1–2 (отбор по бумагам по Шарпу); критерий круга 3 действует при выборе общих наборов (и у № 39 — при отборе по бумаге)."""
    return [Cfg(name="RX-040", num=39, criterion="excess"), Cfg(name="OBX-040", num=40, common="rankx"),
            Cfg(name="OBX-005", num=41, comm=0.0005, common="rankx"),
            Cfg(name="UST-OB-040", num=42, criterion="ust", main_filter=False, common="ust"), Cfg(name="OBG-040", num=43, common="cell"),
            Cfg(name="OBM-040", num=44, common="rank_med"), Cfg(name="OBH-040", num=45, common="rank_p80"),
            Cfg(name="SEK-040", num=46, common="sector"), Cfg(name="OBE-040", num=47, common="rankw"),
            Cfg(name="OB100-040", num=48, common="rank", ensemble="vote100")]


def krug4():
    """8 вариантов карточки (CHEST_KARTOCHKA.md, круг 4, № 49–56) в порядке номеров. Все с баром стыка «исключён». № 49, 51 собираются из готовых
    выходов (derived), остальные считает движок; пул общих параметров — как раньше, кроме № 52 (вся грубая сетка)."""
    return [Cfg(name="META-040", num=49, derived="meta"), Cfg(name="OB1-040", num=50, common="rank", ensemble="single"),
            Cfg(name="OBSH-040", num=51, derived="blend"), Cfg(name="OBW-040", num=52, common="rank", pool="grid"),
            Cfg(name="OB-020", num=53, comm=0.0020, common="rank"), Cfg(name="OB-080", num=54, comm=0.0080, common="rank"),
            Cfg(name="OBM-080", num=55, comm=0.0080, common="rank_med"), Cfg(name="OBU30-040", num=56, common="rank", ensemble="mean30")]


def krug5():
    """10 вариантов карточки (CHEST_KARTOCHKA.md, круг 5, № 57–66) в порядке номеров. Все с баром стыка «исключён»; все из имеющихся осей движка: комиссия отбора
    0,80 / 1,20 / 1,60 %, медианный и средний ранг, пул — вся грубая сетка, отношение доходности к просадке, среднее позиций 10, по бумаге, одни параметры по
    2014–2021, избыточный критерий (№ 66 — медианный ранг по избыточному Шарпу: способ выбора `rank_medx` = ранг по `rankx` + свёртка `rank_med`)."""
    return [Cfg(name="OBM-120", num=57, comm=0.0120, common="rank_med"), Cfg(name="OBM-160", num=58, comm=0.0160, common="rank_med"),
            Cfg(name="OB-120", num=59, comm=0.0120, common="rank"),
            Cfg(name="OBW-080", num=60, comm=0.0080, common="rank", pool="grid"), Cfg(name="OBWM-080", num=61, comm=0.0080, common="rank_med", pool="grid"),
            Cfg(name="OBK-080", num=62, comm=0.0080, common="rank_rr"), Cfg(name="OBU10-080", num=63, comm=0.0080, common="rank", ensemble="mean10"),
            Cfg(name="R-080", num=64, comm=0.0080), Cfg(name="OBMF21-080", num=65, comm=0.0080, window="fixed", common="rank_med"),
            Cfg(name="OBMX-080", num=66, comm=0.0080, common="rank_medx")]


def krug6():
    """8 вариантов карточки (CHEST_KARTOCHKA.md, круги 6 и 7, № 67–74) в порядке номеров. Общие параметры, окно 2014 … Y−1, медианный ранг, комиссия отбора 0,80 %, если
    не сказано иное; бар на стыке исключён. № 67 — новый способ выбора `rank_mede`; № 68, 69 — порог голосования (ансамбль g7, g10); № 71, 72 — голосование 30, один набор."""
    return [Cfg(name="OBME-080", num=67, comm=0.0080, common="rank_mede"), Cfg(name="OBM-G7-080", num=68, comm=0.0080, common="rank_med", ensemble="g7"),
            Cfg(name="OBM-G10-080", num=69, comm=0.0080, common="rank_med", ensemble="g10"),
            Cfg(name="OBM5-080", num=70, comm=0.0080, window="lastK", K=5, common="rank_med"),
            Cfg(name="OBM30-080", num=71, comm=0.0080, common="rank_med", ensemble="vote30"),
            Cfg(name="OBM1-080", num=72, comm=0.0080, common="rank_med", ensemble="single"),
            Cfg(name="OBM-060", num=73, comm=0.0060, common="rank_med"), Cfg(name="OBM-100", num=74, comm=0.0100, common="rank_med")]


def krug7():
    """6 вариантов карточки (круг 7, № 75–80) в порядке номеров. № 75–77 — фиксированные точки без отбора (lit + point / trail_off); № 78 — среднее по «медленной»
    половине грубой сетки; № 79 — среднее позиций трёх готовых вариантов (derived mean3, chest_k6); № 80 — как OBM-080, пул только из наборов без трейлинга."""
    return [Cfg(name="UGOL", num=75, comm=0.0, lit=True, point="ugol"), Cfg(name="UGOL-BT", num=76, comm=0.0, lit=True, point="ugol", trail_off=True),
            Cfg(name="LIT-BT", num=77, comm=0.0, lit=True, trail_off=True), Cfg(name="VSE-MED", num=78, comm=0.0, vse=True, slow=True, ensemble="gridmean"),
            Cfg(name="KOMB-3", num=79, derived="mean3"), Cfg(name="OBM-BT-080", num=80, comm=0.0080, common="rank_med", trail_off=True)]


def circles():
    """Круги карточки {номер: функция сетки}. Новый круг N — функция `krugN` выше и одна строка здесь; всё остальное (запуск, сводка, итог, проверка) — по этому списку."""
    return {1: krug1, 2: krug2, 3: krug3, 4: krug4, 5: krug5, 6: krug6, 7: krug7}


def circle_nums(n):
    """(наименьший, наибольший) номер варианта круга n."""
    nums = [c.num for c in circles()[n]()]
    return min(nums), max(nums)


def circle_of(num):
    """Номер круга по номеру варианта (номера 37, 38 — «-zap», в реестре они под номерами 1, 2, то есть в круге 1)."""
    return next(n for n in circles() if circle_nums(n)[0] <= num <= circle_nums(n)[1])


def n_expected(names):
    """Сколько попыток должно быть в реестре, когда посчитаны все круги до последнего начатого: варианты кругов 1…k и строки «-zap» (попытки 37, 38)."""
    have = set(names)
    last = max((n for n, f in circles().items() if any(c.name in have for c in f())), default=0)
    return sum(len(f()) for n, f in circles().items() if n <= last) + (len(zaplata()) if last else 0)


def zaplata():
    """Режим «как в заплате» для № 1, 2 (бар не исключён) — сверка с do_goda_Y, do_goda_Y_kom_005 и строками б, г A_ITOG.md."""
    return [replace(c, name=c.name + "-zap", bar="zaplata", note="как в заплате (сверка)") for c in krug1()[:2]]


def baza_code():
    return Cfg(name="baza", num=0, comm=0.0040, window="code", bar="zaplata", note="как в коде (сверка с a_sprav/baza)")


def all_cfgs():
    return {c.name: c for c in [c for f in circles().values() for c in f()] + zaplata()}


# ---------------------------------------------------------------- цели, мера, планки
def targets():
    return {(s, k): PRINTED[s][k] for s in STRATS for k in IND}


def deviations(vals):
    """vals: {(s, k): значение} → {(s, k): (значение − цель) / |цель| · 100}. Делится на ЦЕЛЬ, не на значение."""
    t = targets()
    return {k: (vals[k] - t[k]) / abs(t[k]) * 100.0 for k in t}


def mera(dev):
    """Мера = max |отклонение| по ВСЕМ 12 числам, %."""
    if len(dev) != 12:
        raise ValueError(f"в мере должно быть 12 чисел, получено {len(dev)}")
    return max(abs(x) for x in dev.values())


def planka(m):
    """Достигнутая планка: 5 | 10 | 20 (≤ порога, %) или 0 — ни одной."""
    for p in PLANKI:
        if m <= p:
            return p
    return 0


# ---------------------------------------------------------------- показатели варианта (функции a_itog_lib)
_KR = {}


def kr_diss():
    if "d" not in _KR:
        imp, _, _ = AI.implied_rate()
        _KR["d"] = AI.rate_series(imp)
    return _KR["d"]


def kr_fact():
    if "f" not in _KR:
        _KR["f"] = L.kr_series("vladelec")
    return _KR["f"]


def read_pos(path):
    """Позиции формата daily_positions, A, S3/S4, 2022–2025 (обрезка по 2025-12-31 и CUTOFF при чтении)."""
    return AI.read_v4_positions(path, AI.END1)


def indicators(pos):
    """12 показателей ({(s, k): x}) и Шарп с фактической ставкой ({s: x}). Шарп — избыточный ALL/EW (stage5c), ставка диссертации;
    остальные пять — compute_per_ticker_stats, среднее по бумагам (a_itog_lib)."""
    agg = AI.agg_indicators(AI.per_ticker_table(pos))
    res, _ = AI.run_cells(pos, kr_diss(), light=True)
    res_f, _ = AI.run_cells(pos, kr_fact(), light=True)
    out, ref = {}, {}
    for s in STRATS:
        out[(s, "sharpe")] = float(AI.pick(res, s, "ALL", "EW")["sharpe_excess"])
        ref[s] = float(AI.pick(res_f, s, "ALL", "EW")["sharpe_excess"])
        for k in IND[1:]:
            out[(s, k)] = float(agg[s][k])
    return out, ref


def reestr_row(cfg, pos, seconds):
    """Строка реестра: №, имя, конфигурация, 12 показателей, 12 отклонений, мера, планка, Шарп с фактической ставкой, время."""
    vals, ref = indicators(pos)
    dev = deviations(vals)
    m = mera(dev)
    row = {"num": cfg.num, "name": cfg.name, "config": cfg.describe(), "note": cfg.note}
    row.update({f"{s}_{k}": vals[(s, k)] for s in STRATS for k in IND})
    row.update({f"dev_{s}_{k}": dev[(s, k)] for s in STRATS for k in IND})
    row.update({"mera_pct": m, "planka": planka(m), "S3_sharpe_fact": ref["S3"], "S4_sharpe_fact": ref["S4"], "seconds": round(seconds, 1)})
    return row


REESTR_COLS = (["num", "name", "config", "note"] + [f"{s}_{k}" for s in STRATS for k in IND] + [f"dev_{s}_{k}" for s in STRATS for k in IND]
               + ["mera_pct", "planka", "S3_sharpe_fact", "S4_sharpe_fact", "seconds"])


def read_reestr(path=REESTR):
    if not Path(path).exists():
        return pd.DataFrame(columns=REESTR_COLS)
    return pd.read_csv(path, float_precision="round_trip")


def append_reestr(row, path=REESTR):
    """Только дописывание: имя, уже записанное в реестр, не перезаписывается."""
    cur = read_reestr(path)
    if row["name"] in set(cur["name"]):
        raise SystemExit(f"реестр: {row['name']} уже записан (реестр только дополняется)")
    pd.DataFrame([row]).reindex(columns=REESTR_COLS).to_csv(path, mode="a" if Path(path).exists() else "w",
                                                          header=not Path(path).exists(), index=False)


def best(reestr):
    """Лучший вариант — наименьшая мера среди нумерованных вариантов (без строк «как в заплате»); при равенстве (до 1e-9) — меньше
    свободных решений: упорядочение сложности — LIT < фиксированные < общие < окно/критерий/ансамбль (по числу номеров осей)."""
    r = reestr[~reestr["name"].str.endswith("-zap")]
    r = r[r["num"] > 0]
    mn = r["mera_pct"].min()
    c = r[r["mera_pct"] <= mn + 1e-9].copy()
    c["free"] = c["name"].map(lambda n: free_decisions(all_cfgs()[n]))
    return c.sort_values(["free", "num"]).iloc[0]


def free_decisions(cfg):
    """Число свободных решений варианта = число независимых выборов наборов параметров по данным: LIT — 0; общие параметры — один выбор
    на год (4); одни параметры на все годы — один выбор на бумагу (17); остальные — на каждую пару (бумага, год) (17 × 4 = 68)."""
    if cfg.lit or cfg.vse:
        return 0
    if cfg.derived == "meta":                    # выбор правила — по году и стратегии (8), поверх свободных решений самого свободного из пяти правил (R-040: 68)
        return len(YEARS) * len(STRATS) + len(L.TICKERS) * len(YEARS)
    if cfg.derived == "blend":                   # половина — OB-040 (общие: 4 выбора), половина — без отбора
        return len(YEARS)
    if cfg.derived == "mean3":                   # три варианта с общими параметрами: по 4 выбора на каждый
        return len(KOMB_PARTS) * len(YEARS)
    if cfg.common == "sector":
        return len(GROUPS) * len(YEARS)
    if cfg.common:
        return 1 if cfg.window == "fixed" else len(YEARS)
    return len(L.TICKERS) if cfg.window == "fixed" else len(L.TICKERS) * len(YEARS)


if __name__ == "__main__":
    cs = krug1()
    assert len(cs) == 24 and sorted({c.num for c in cs}) == list(range(1, 25)) and len({c.name for c in cs}) == 24
    assert [free_decisions(c) for c in (cs[0], cs[8], cs[10], cs[16])] == [68, 17, 4, 0]
    print(len(cs), "вариантов; мера:", mera({k: 1.0 for k in targets()}))
