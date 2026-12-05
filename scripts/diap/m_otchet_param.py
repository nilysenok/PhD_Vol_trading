"""M5: параметры конфигурации словами (по легенде OTCHET_A.md) из строки `tables/m_luchshij_po_tikeram.csv`:
«2022-01-01: sig(...) rm(...) ex(...) (+9 других) | 2023-01-01: ...». Значение, которого нет в словаре, не прячется:
оно выводится как «параметр = значение»."""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from l9_format import data_slovami  # noqa: E402
from l9_parametry import _BIAS, _PER, _SL, _TP, _TYP  # noqa: E402  (словари легенды OTCHET_A.md)

_ZAPIS = re.compile(r"^(\d{4}-\d\d-\d\d): sig\((.*?)\) rm\((.*?)\) ex\((.*?)\)(?: \(\+(\d+) других\))?$")


class NeRazobrano(Exception):
    pass


def _pary(s):
    return dict(kv.split("=", 1) for kv in s.split(",")) if s else {}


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


def slovami(stroka, est_polnyj_sostav):
    """Параметры первой конфигурации ансамбля по годам словами; одинаковые подряд идущие годы слиты. Остаток ансамбля —
    ссылкой на tables/m_luchshij_parametry.csv (если файл есть) или пометкой «не выведен»."""
    gruppy, ostalo = [], None
    for chast in stroka.split(" | "):
        m = _ZAPIS.match(chast)
        if not m:
            raise NeRazobrano(f"строка параметров не разобрана: «{chast[:80]}»")
        god, sig, rm, ex, plus = m.groups()
        tekst = f"{_signal(_pary(sig))}. Выход: {_vyhod(_pary(rm))}. Слой исполнения: {_ispolnenie(_pary(ex))}."
        ostalo = plus if plus is not None else ostalo
        if gruppy and gruppy[-1][2] == tekst:
            gruppy[-1][1] = god
        else:
            gruppy.append([god, god, tekst])
    res = " ".join((f"С {data_slovami(a)}: " if a == b else f"С {data_slovami(a)} по {data_slovami(b)} (на каждом переотборе те же): ")
                   + t for a, b, t in gruppy)
    if ostalo:
        res += (f" Ещё {ostalo} конфигураций ансамбля — в `tables/m_luchshij_parametry.csv`." if est_polnyj_sostav
                else f" Ещё {ostalo} конфигураций ансамбля: полный состав ещё не выведен.")
    return res
