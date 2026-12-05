"""M5/M6b: параметры конфигурации словами (по легенде OTCHET_A.md) из строк `tables/m_luchshij_parametry.csv` (столбцы
`sig.*`, `rm.*`, `ex.*`, место в ансамбле, дата переотбора). Значение, которого нет в словаре, не прячется: оно выводится как
«параметр = значение»; тип выхода, которого нет в легенде, — отказ."""
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from l9_format import data_slovami  # noqa: E402
from l9_parametry import _BIAS, _PER, _SL, _TP, _TYP  # noqa: E402  (словари легенды OTCHET_A.md)


class NeRazobrano(Exception):
    pass


def _zap(x):
    return str(x).replace(".", ",")


def _slovo(slovar, d, k):
    return slovar.get(d[k], f"{k} = {d[k]}")


def _ostalnoe(d, izv):
    return [f"параметр {k} = {_zap(v)}" for k, v in d.items() if k not in izv]


def _signal(d):
    if "pivot_type" in d:
        izv = {"pivot_type", "pivot_period", "filter_set"}
        s = f"уровни {_slovo(_PER, d, 'pivot_period')} {_slovo(_TYP, d, 'pivot_type')}, фильтры — набор {d.get('filter_set', '—')}"
    elif "vwap_window" in d:
        izv = {"vwap_window", "dev_mult", "dir_bias", "filter_set"}
        s = (f"VWAP за {d['vwap_window']} дн., вход при отклонении {_zap(d.get('dev_mult', '—'))}σ, "
             f"{_slovo(_BIAS, d, 'dir_bias')}, фильтры — набор {d.get('filter_set', '—')}")
    else:
        izv, s = set(), "сигнал: поля не распознаны"
    return "; ".join([s] + _ostalnoe(d, izv))


def _vyhod(d):
    tip = d.get("_rm_type")
    obshchee = [f"не дольше {d['max_hold']} дн.", f"пауза после выхода {d['cooldown_bars']} дн."]
    if tip == "atr":
        izv = {"_rm_type", "tp_mult", "sl_mult", "max_hold", "cooldown_bars", "breakeven_trigger", "time_decay"}
        s = [f"цель {_zap(d['tp_mult'])} ATR, стоп {_zap(d['sl_mult'])} ATR", *obshchee,
             "без перевода стопа в безубыток" if d["breakeven_trigger"] == "None" else f"безубыток при {_zap(d['breakeven_trigger'])}",
             "без сужения цели" if d["time_decay"] == "False" else "сужение цели со временем"]
    elif tip == "pivot":
        izv = {"_rm_type", "tp_target", "sl_target", "buffer", "max_hold", "cooldown_bars", "breakeven"}
        s = [f"{_slovo(_TP, d, 'tp_target')}, {_slovo(_SL, d, 'sl_target')}", f"запас у уровня (buffer) {_zap(d['buffer'])}",
             *obshchee, "безубыток есть" if d["breakeven"] == "True" else "без безубытка"]
    elif tip == "vwap":
        izv = {"_rm_type", "sl_dev", "max_hold", "cooldown_bars", "breakeven"}
        s = [f"цель — VWAP, стоп — {_zap(d['sl_dev'])}σ от VWAP", *obshchee,
             "безубыток есть" if d["breakeven"] == "True" else "без безубытка"]
    else:
        raise NeRazobrano(f"тип выхода «{tip}»")
    return "; ".join(s + _ostalnoe(d, izv))


def _ispolnenie(d):
    izv = {"consec_entry", "cooldown_bars", "min_hold", "min_strength"}
    s = [f"сигнал входа подтверждается {d['consec_entry']} дн. подряд (1 — вход сразу)", f"пауза после выхода {d['cooldown_bars']} дн.",
         f"минимальное удержание {d['min_hold']} дн.", f"минимальная сила сигнала {_zap(d['min_strength'])}"]
    return "; ".join(s + _ostalnoe(d, izv))


def _norma(v):
    """«60.0» → «60», «0.30» → «0.3»; нечисловое — как есть."""
    try:
        d = Decimal(v)
    except InvalidOperation:
        return v
    return format(d.normalize(), "f") if d.is_finite() else v


def konfig_iz_stroki(r):
    """Строка `tables/m_luchshij_parametry.csv` → {'sig', 'rm', 'ex'}: поля ступени без пустых ячеек. Пустое «безубыток по триггеру»
    у выхода по ATR — это «нет триггера» (None)."""
    d = {st: {k[len(st) + 1:]: _norma(v) for k, v in r.items() if k.startswith(st + ".") and v != ""} for st in ("sig", "rm", "ex")}
    if d["rm"].get("_rm_type") == "atr":
        d["rm"].setdefault("breakeven_trigger", "None")
    return d


def tekst_konfiguracii(d):
    """Одна конфигурация словами по легенде OTCHET_A.md: сигнал, выход, слой исполнения."""
    return f"{_signal(d['sig'])}. Выход: {_vyhod(d['rm'])}. Слой исполнения: {_ispolnenie(d['ex'])}."


def parametry_po_datam(stroki):
    """Строки одной бумаги одного варианта (все даты, все места ансамбля) → (текст, сколько ещё конфигураций в ансамбле).
    Берётся конфигурация с места 1 на каждую дату переотбора; одинаковые подряд — «с даты по дату». Дата без конфигурации
    (bez_pozicii = да) — «позиций нет»."""
    po_date = {}
    for r in stroki:
        po_date.setdefault(r["data_pereotbora"], []).append(r)
    gruppy, ostalo = [], set()
    for data in sorted(po_date):
        z = po_date[data]
        pervye = [r for r in z if r["mesto_v_ansamble"] == "1"]
        tekst = tekst_konfiguracii(konfig_iz_stroki(pervye[0])) if pervye else "ансамбль не набран, позиций нет."
        ostalo.add(len([r for r in z if r["mesto_v_ansamble"] != ""]) - 1 if pervye else 0)
        if gruppy and gruppy[-1][2] == tekst:
            gruppy[-1][1] = data
        else:
            gruppy.append([data, data, tekst])
    res = " ".join((f"С {data_slovami(a)}: " if a == b else f"С {data_slovami(a)} по {data_slovami(b)} (на каждом переотборе те же): ")
                   + t for a, b, t in gruppy)
    return res, ostalo
