"""M5: форматирование отчёта по честному варианту: числа (через l9_format.fmt, запятая и «−»), проценты, таблицы Markdown."""
import sys
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m_otchet_chtenie as C  # noqa: E402
from l9_format import NET, fmt, md_table  # noqa: E402,F401

ESHCHE = "ещё не посчитано"


def pct(frac, nd=1):
    """Доля (0,982) → «98,2 %»."""
    return fmt(Decimal(str(frac)) * 100, nd, pct=True)


def pct0(frac):
    return pct(frac, 0)


def pok(p, x):
    """Показатель p (из C.POKAZ) со знаками, принятыми для него."""
    return fmt(x, C.ZNAKOV[p])


def nomer(v):
    return C.nomer_str(v["nomer"])


def metka(v):
    """«круг 1, № 05»."""
    return f"круг {v['krug']}, № {nomer(v)}"


def da(x):
    return "да" if x else "нет"


def tablica(zag, stroki):
    return md_table(zag, stroki) + [""]


def zagolovok_pokazatelej():
    return [C.KRATKO[p] for p in C.POKAZ]


def stroki_pokazatelej(v):
    return [pok(p, v["pokaz"][p]) for p in C.POKAZ]


def stroki_otklonenij(v):
    return [pct(v["otkl"][p]) for p in C.POKAZ]


def opisanie(v):
    """Чем отличается вариант: «группа рычагов: отличие» (у базы — только группа)."""
    if v["otlichie"] in ("", "—"):
        return v["gruppa"] or "—"
    return f"{v['gruppa']}: {v['otlichie']}" if v["gruppa"] else v["otlichie"]


def stroka_varianta(v, est_val):
    """Строка таблицы вариантов круга: номер, отличие, шесть показателей, шесть отклонений, мера, Шарп выше нуля,
    пустой; при наличии проверки — Шарп и число входов 2018–2021."""
    s = [nomer(v), opisanie(v)] + stroki_pokazatelej(v) + stroki_otklonenij(v)
    s += [pct(v["mera"]), da(v["sharpe_vyshe"]), da(v["pustoj"])]
    if est_val:
        s += [fmt(v["val_sharpe"], 3) if v["val_sharpe"] is not None else ESHCHE,
              fmt(v["val_vhodov"], 0) if v["val_vhodov"] is not None else ESHCHE]
    return s


def zagolovok_variantov(est_val):
    z = ["№", "чем отличается"] + zagolovok_pokazatelej() + ["откл. " + C.KRATKO[p] for p in C.POKAZ]
    z += ["мера", "Шарп выше нуля", "пустой"]
    if est_val:
        z += ["Шарп 2018–2021", "входов 2018–2021"]
    return z
