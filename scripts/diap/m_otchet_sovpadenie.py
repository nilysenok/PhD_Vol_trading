"""M10b: пункт 1.4 блока по значениям параметров — совпадение значений параметров лучшей конфигурации года с лучшей конфигурацией прошлого
окна. Таблицы считает лист M10a: `m_sovpadenie_parametrov_svodka.csv` (по стратегии, комиссии отбора и параметру: доля совпадений, доля при
случайном выборе, медиана расстояния в шагах сетки) и `m_sovpadenie_parametrov.csv` (по бумаге, году и параметру). Столбцы читаются по
заголовку; неизвестное имя столбца показывается как есть, предупреждение — в stderr сборщика. В основном отчёте — сводка не больше 8 строк
(стратегия × комиссия отбора: по параметрам медиана доли совпадений, её размах и доля при случайном выборе), полные таблицы — в приложении.
Нет таблиц — «ещё не посчитано»."""
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m_otchet_format as F  # noqa: E402
import m_otchet_luchshie as L  # noqa: E402
import m_otchet_stolbcy as ST  # noqa: E402
from m_otchet_format import ESHCHE  # noqa: E402

SVODKA = "m_sovpadenie_parametrov_svodka.csv"
POLNAYA = "m_sovpadenie_parametrov.csv"
MAX_STROK = 8
NUZHNY = ("strategiya", "komissiya", "dolya_sovpadenij", "dolya_pri_sluchajnom_vybore", "mediana_rasstoyaniya_shagov")
ZAG = ["стратегия", "комиссия отбора", "параметров", "доля совпадений: медиана по параметрам (наименьшая — наибольшая)",
       "доля при случайном выборе: медиана", "медиана расстояния, шагов сетки: медиана по параметрам"]


def _tablica(rows):
    """Строки Markdown для всех столбцов файла (кроме скрытых); имена — словами, неизвестное имя — как есть и в предупреждения."""
    imena = [k for k in rows[0] if k not in ST.SKRYTYE]
    st = [[_komissiya(r[k]) if k == "komissiya" else L._yacheyka(k, ST.znachenie(k, r[k])) for k in imena] for r in rows]
    return F.tablica([ST.zagolovok(k) for k in imena], st)


def _komissiya(x):
    """Комиссия отбора из таблицы (доля, 0.004) — в процентах (0,40 %)."""
    return F.fmt(float(x) * 100, 2) + " %"


def _chislo(x):
    return float(x) if x not in ("", None) else None


def agregat(rows):
    """Строки сводки (≤ MAX_STROK): стратегия × комиссия; комиссий больше двух на стратегию — исходная (наибольшая) и наименьшая.
    Нет нужных столбцов или нет чисел — None (тогда в основном отчёте показывается начало самой сводки)."""
    if not rows or any(k not in rows[0] for k in NUZHNY):
        return None
    gr = {}
    for r in rows:
        gr.setdefault((r["strategiya"], r["komissiya"]), []).append(r)
    komm = sorted({k for _, k in gr}, key=float)
    if len(komm) > 2:
        komm = [komm[0], komm[-1]]
    st = []
    for s in sorted({s for s, _ in gr}):
        for k in reversed(komm):  # сначала исходная (наибольшая) комиссия отбора
            g = gr.get((s, k), [])
            d = [_chislo(r["dolya_sovpadenij"]) for r in g if _chislo(r["dolya_sovpadenij"]) is not None]
            if not d:
                continue
            sl = [_chislo(r["dolya_pri_sluchajnom_vybore"]) for r in g if _chislo(r["dolya_pri_sluchajnom_vybore"]) is not None]
            md = [_chislo(r["mediana_rasstoyaniya_shagov"]) for r in g if _chislo(r["mediana_rasstoyaniya_shagov"]) is not None]
            st.append([s, _komissiya(k), str(len(d)),
                       f"{F.pct(statistics.median(d))} ({F.pct(min(d))} — {F.pct(max(d))})",
                       F.pct(statistics.median(sl)) if sl else "—", F.fmt(statistics.median(md), 2) if md else "—"])
    return st[:MAX_STROK]


def pometka(rows):
    """Пометка из таблицы (одинаковая у всех строк), если есть: на каких годах считалось."""
    p = {r.get("pometka", "") for r in rows} - {""}
    return next(iter(p)) if len(p) == 1 else ""


def fraza(ctx):
    """Конец «прямого ответа на пункт 1.4»: что с совпадением значений параметров."""
    sv, pol = ctx.csv(SVODKA), ctx.csv(POLNAYA)
    if sv:
        return "по значениям параметров — таблица ниже (по каждому параметру: доля пар «лучшая конфигурация года — лучшая прошлого окна», у которых значение совпало)."
    if pol:
        return f"по значениям параметров — сводной таблицы `tables/{SVODKA}` ещё нет ({ESHCHE}); полная таблица — в приложении, раздел П2."
    return (f"по значениям параметров — {ESHCHE} (таблиц `tables/{POLNAYA}` и `tables/{SVODKA}` пока нет: сколько параметров лучшей "
            "конфигурации года совпало с лучшей конфигурацией прошлого окна, не сводилось).")


def tablica_v_osnovnom(ctx):
    """Сводка (до 8 строк) под прямым ответом; нет сводки — пустой список."""
    sv = ctx.csv(SVODKA)
    if not sv:
        return []
    st = agregat(sv)
    pm = pometka(sv)
    if st is None:  # столбцы незнакомые: начало самой таблицы и предупреждение об именах
        return _tablica(sv[:MAX_STROK]) + [f"Показаны первые {MAX_STROK} строк сводки из {len(sv)}; полная — в приложении, раздел П2.", ""]
    return (F.tablica(ZAG, st) + ([f"Пометка таблицы: {pm}.", ""] if pm else [])
            + ["Доля совпадений — доля пар «год Y — прошлое окно», где значение параметра у лучшей конфигурации года совпало с лучшей прошлого "
               "окна; при случайном выборе совпадение было бы с указанной долей. По каждому параметру — в приложении, раздел П2.", ""])


def tablica_v_prilozhenii(ctx):
    """Приложение: сводка по параметрам и полная таблица (по бумаге и году) без обрезки; нет таблицы — «ещё не посчитано»."""
    t = []
    for imya in (SVODKA, POLNAYA):
        rows = ctx.csv(imya)
        t += [f"`tables/{imya}`:", ""] + (_tablica(rows) if rows else [f"{ESHCHE}: таблицы нет или она пуста.", ""])
    return t
