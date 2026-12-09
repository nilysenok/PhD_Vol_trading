"""K65 (К-071): изменённые описания пары S1 BG11 / S2 BI03 — сдвиги и строки Б — в памяти, по списку `PARA_PAKET_stroki.json`.
Данные не читает. JSON пары и членов не меняется и не копируется: из них строится `Sborka`-пара (S1 — список членов BG11, S2 — список членов BI03; один расчёт даёт S1 первой и S2 второй),
к ней применяются правки списка. Операции: `pole` (поле набора правил члена; null — снять), `ves_x`, `ves_chlena`, `ispolnenie`, `vhod_pozzhe` (исполнение — `para_paket_pozzhe.py`), `bez_dividendov`.
"""
import dataclasses
import json
from pathlib import Path

from . import sborka_zagruzka as sz

STORONY = ("S1", "S2")
TIPY = ("pole", "ves_x", "ves_chlena", "ispolnenie", "vhod_pozzhe", "bez_dividendov")


def zagruzit(path):
    """Список правок: {"para", "sdvigi": [...], "stroki": [...]}; имена не повторяются, операции известны."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    imena = [r["imya"] for r in d["sdvigi"] + d["stroki"]]
    if len(set(imena)) != len(imena):
        raise ValueError(f"{Path(path).name}: имена строк повторяются")
    for r in d["sdvigi"] + d["stroki"]:
        for p in r["pravki"]:
            if p["tip"] not in TIPY:
                raise ValueError(f"{r['imya']}: неизвестная операция {p['tip']!r}")
    return d


def para_sborka(katalog, s1, s2):
    """Сборка-пара: S1 — список членов варианта `s1`, S2 — список членов варианта `s2`; определение с дивидендами. Карточки читаются, данные — нет."""
    a, b = (sz.zagruzit(Path(katalog) / f"{x}.json") for x in (s1, s2))
    for x in (a, b):
        if not isinstance(x, sz.Sborka):
            raise ValueError(f"{x.id}: ожидалась сборка")
    return dataclasses.replace(a, id=f"{s1}+{s2}", S2=b.S2, dividendy=True, den="osnovnaya" if a.den == b.den == "osnovnaya" else "fajl")


def zadat(obj, put, znachenie):
    """Копия набора правил `obj` с полем по пути «a.b.c» = znachenie (без приведения типа); нет поля или блок на пути равен null — ошибка."""
    imya, _, ostatok = put.partition(".")
    if not hasattr(obj, imya):
        raise ValueError(f"нет поля {imya!r} в {type(obj).__name__}")
    if not ostatok:
        return dataclasses.replace(obj, **{imya: znachenie})
    vnutri = getattr(obj, imya)
    if vnutri is None:
        raise ValueError(f"блок {imya!r} равен null: поле {put!r} задать нельзя")
    return dataclasses.replace(obj, **{imya: zadat(vnutri, ostatok, znachenie)})


def _chleny(sb, imya, storona):
    nayd = [i for i, c in enumerate(getattr(sb, storona)) if c.variant.id == imya]
    if len(nayd) != 1:
        raise ValueError(f"{storona}: член {imya} найден {len(nayd)} раз")
    return nayd[0]


def _zamenit(sb, imya, storona, f):
    """Сборка, у которой член `imya` стороны `storona` заменён на f(член)."""
    i = _chleny(sb, imya, storona)
    spisok = list(getattr(sb, storona))
    spisok[i] = f(spisok[i])
    return dataclasses.replace(sb, **{storona: tuple(spisok)})


def _pole(c, put, z):
    p = zadat(getattr(c.variant, c.strategiya), put, z)
    return dataclasses.replace(c, variant=dataclasses.replace(c.variant, **{c.strategiya: p}))


def primenit(sb, pravki):
    """(сборка с правками, число баров «входа позже»). Правки применяются по порядку; ровно названные поля меняются, остальное — как у `sb`."""
    bary = 0
    for p in pravki:
        t = p["tip"]
        if t == "bez_dividendov":
            sb = dataclasses.replace(sb, dividendy=False)
        elif t == "vhod_pozzhe":
            bary = int(p["bary"])
        else:
            for s in (STORONY if p.get("storona", "obe") == "obe" else (p["storona"],)):
                if t == "pole":
                    sb = _zamenit(sb, p["chlen"], s, lambda c: _pole(c, p["put"], p["znachenie"]))
                elif t == "ves_x":
                    sb = _zamenit(sb, p["chlen"], s, lambda c: dataclasses.replace(c, ves=c.ves * p["mnozhitel"]))
                elif t == "ves_chlena":
                    sb = _zamenit(sb, p["chlen"], s, lambda c: dataclasses.replace(c, ves=float(p["znachenie"])))
                else:
                    sb = _zamenit(sb, p["chlen"], s, lambda c: dataclasses.replace(c, ispolnenie=p["znachenie"]))
    return sb, bary


def _plosko(x, put, out):
    if dataclasses.is_dataclass(x):
        for f in dataclasses.fields(x):
            _plosko(getattr(x, f.name), f"{put}.{f.name}", out)
    else:
        out[put] = x


def plosko(sb):
    """{путь: значение} всех полей сборки, участвующих в счёте: веса, исполнения членов, наборы правил членов, определение дивидендов."""
    out = {"dividendy": sb.dividendy}
    for s in STORONY:
        for c in getattr(sb, s):
            m = f"{s}.{c.metka()}"
            out[f"{m}.#ves"], out[f"{m}.#ispolnenie"] = c.ves, c.ispolnenie             # «#»: не совпадает с полями набора правил (у него есть свой блок `ves`)
            _plosko(getattr(c.variant, c.strategiya), m, out)
    return out


def razlichiya(a, b):
    """Множество путей, по которым сборки `a` и `b` различаются."""
    x, y = plosko(a), plosko(b)
    return {k for k in x.keys() | y.keys() if x.get(k) != y.get(k)}
