"""L9: причины расхождений под таблицами 1 и 2 — по одному предложению на показатель, человеческим языком.

Числа берутся из полей строки l6_svod и из текста столбца `prichina` (его строит l6_prichiny.py; здесь он разбирается регулярными
выражениями). Не разобрался текст — в отчёте стоит очищенный исходный текст, а не догадка.
"""
import re

from l9_format import ZNAKOV, chisl, fmt, fmt_kak_est, ochistit, sklon, znakov_v_pechati
from l9_razdely_a import NAZV, imya_pokazatelya

_N = r"([-+]?\d+(?:\.\d+)?)"
_SHARPE = re.compile(rf"Шарп схемы печати {_N} → {_N}, прирост {_N}: ставка хвоста {_N} \(.*?— {_N}\), остальное {_N}; "
                     r"в хвосте вес получили (\d+) бумаг\w*, торгуют (\d+)(?:: ([A-Z ]*))?$")
_SUMMA = re.compile(rf"изменение среднего по (\d+) бумагам {_N} п\. п\.; (.*?)(?:; остальные \d+ бумаг \S+)?; "
                    r"бумаг без позиций (\d+) → (\d+)$")
_BUMAGA = re.compile(rf"([A-Z]+): дней в позиции (\d+) → (\d+), значение {_N} → {_N}, вклад {_N}$")
_OKRUGL = re.compile(rf"^{_N} → {_N} при округлении до \d+ зн\.")


def _sharpe(m):
    """Шарп хвоста: два значения, прирост, часть от ставки, сколько бумаг получили вес и торгуют."""
    a, b, d, st, _, ost, ves, torg, imena = m.groups()
    imena = (imena or "").strip()
    return (f"Шарп по схеме печати {fmt(a, 3)} → {fmt(b, 3)} ({fmt(d, 3, sign=True)}); из прироста ставка хвоста даёт "
            f"{fmt(st, 3, sign=True)}, остальное {fmt(ost, 3, sign=True)}; в хвосте вес получили "
            f"{chisl(ves, 'бумага', 'бумаги', 'бумаг')}, из них {sklon(torg, 'торгует', 'торгуют', 'торгуют')} {torg}"
            + (f": {imena}" if imena else ""))


def _vklad(bm, pct, nd):
    t, a, b, v1, v2, w = bm.groups()
    dni = f"в позиции {chisl(b, 'день', 'дня', 'дней')}" + ("" if a == b else f" вместо {a}")
    return f"у {t} {dni}, значение {fmt(v2, nd, pct)} вместо {fmt(v1, nd, pct)}: {fmt(w, 2, sign=True)} п. п. к среднему"


def _summa(m, pct, nd):
    """Среднее по бумагам: сдвиг, две бумаги с наибольшим вкладом, бумаги без позиций."""
    n, d, chasti, b0, b1 = m.groups()
    bm = [x for x in (_BUMAGA.match(c) for c in chasti.split("; ")) if x][:2]
    t = f"среднее по {n} бумагам изменилось на {fmt(d, 2, sign=True)} п. п."
    if bm:
        t += "; " + "; ".join(_vklad(x, pct, nd) for x in bm)
    return t + f"; бумаг без позиций {b1}" + (f" вместо {b0}" if b0 != b1 else " (без изменений)")


def predlozhenie(r):
    """Одно предложение о причине расхождения показателя по строке l6_svod; у Шарпа — плюс значение при ряде ставки диссертации."""
    t = _predlozhenie(r)
    if r["pokazatel"] != "sharpe_skhema_pechati":
        return t
    sovp = "совпадает" if r["sovpadaet_pri_okruglenii_ryad_dissertacii"] == "да" else "не совпадает"
    return t + (f"; при ряде ставки диссертации (как напечатано) расчётное {fmt(r['vosproizvedeno_ryad_dissertacii'], 3)}, при округлении "
                f"до напечатанных знаков {sovp}")


def _predlozhenie(r):
    imya, nd, pct = NAZV[r["pokazatel"]]
    p = r["prichina"]
    if m := _SHARPE.search(p):
        return _sharpe(m)
    if m := _SUMMA.search(p):
        return _summa(m, pct, nd)
    nap = fmt_kak_est(r["napechatano"], pct)
    if _OKRUGL.match(p):
        z = ZNAKOV[znakov_v_pechati(r["napechatano"])]
        if r["sovpadaet_pri_okruglenii"] == "да":
            return f"расчётное {fmt(r['vosproizvedeno'], 3, pct)} при округлении до {z} даёт напечатанное {nap}"
        return f"расчётное {fmt(r['vosproizvedeno'], 3, pct)}, напечатано {nap}; при округлении до {z} не совпадает"
    return ochistit(p) or f"расчётное {fmt(r['vosproizvedeno'], nd, pct)}, напечатано {nap}; причина в таблице не указана"


def punkty(dannye, period):
    """Строки-пункты: по одному на показатель вне допуска или с пометкой в `prichina`."""
    out = []
    for r in (x for x in dannye["l6_svod"] if x["period"] == period):
        vne = r["v_predelah_5pct"] != "да"
        if not vne and not r["prichina"]:
            continue
        sovp = "совпадает" if r["sovpadaet_pri_okruglenii"] == "да" else "не совпадает"
        imya = imya_pokazatelya(r)
        out.append(f"- {imya[0].upper() + imya[1:]} ({'вне допуска ±5 %' if vne else 'в допуске ±5 %'}, при округлении "
                   f"до напечатанных знаков {sovp}): {predlozhenie(r)}.")
    return out
