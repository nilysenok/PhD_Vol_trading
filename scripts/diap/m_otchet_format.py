"""M5: форматирование отчёта по честному варианту: числа (через l9_format.fmt, запятая и «−»), проценты, таблицы Markdown."""
import re
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m_otchet_chtenie as C  # noqa: E402
from m_otchet_slova import perevod  # noqa: E402
from l9_format import NET, md_table  # noqa: E402,F401
from l9_format import fmt as _fmt_l9  # noqa: E402

ESHCHE = "ещё не посчитано"
LISHNIH_ZNAKOV = 12  # предел поиска первой значащей цифры у отрицательного числа, округляемого до нуля


def fmt(value, nd, pct=False, sign=False):
    """Число из строки CSV: nd знаков, запятая, «−» (`l9_format.fmt`), но знак не теряется: отрицательное число, которое
    округляется до нуля, показывается с лишними знаками до первой значащей цифры (−0,001175 при двух знаках → «−0,001»;
    −0,0004 при трёх знаках → «−0,0004»), а не «0,00»."""
    s = _fmt_l9(value, nd, pct, sign)
    if value is None or str(value).strip() == "":
        return s
    d = Decimal(str(value).strip())
    if d >= 0 or d.quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP) != 0:
        return s
    for k in range(nd + 1, nd + 1 + LISHNIH_ZNAKOV):
        if d.quantize(Decimal(1).scaleb(-k), rounding=ROUND_HALF_UP) != 0:
            return _fmt_l9(value, k, pct, sign)
    return s


def pct(frac, nd=1):
    """Доля (0,982) → «98,2 %». Одно правило округления на весь отчёт: сначала до шести знаков таблицы (половина вверх),
    затем до nd знаков процента (1,072500 → 107,3 %; 1,0724996 → тоже 107,3 %)."""
    d = Decimal(str(frac)).quantize(Decimal("0.000001"), rounding=ROUND_HALF_UP)
    return fmt(d * 100, nd, pct=True)


def verhnyaya(tekst):
    """Подпись строки таблицы границ: «потолок (а): …» → «верхняя граница (а): …» (слово «потолок» — только про число, полученное подбором
    на тех же годах; верхняя граница задним числом — лучшие параметры по самим годам оценки)."""
    return str(tekst).replace("потолок", "верхняя граница")


def daty(tekst):
    """Даты ГГГГ-ММ-ДД внутри текста таблицы → ДД.ММ.ГГГГ (одна запись дат на весь отчёт)."""
    return re.sub(r"\b(\d{4})-(\d\d)-(\d\d)\b", r"\3.\2.\1", str(tekst))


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
        return perevod(v["gruppa"]) if v["gruppa"] else "—"
    return perevod(f"{v['gruppa']}: {v['otlichie']}" if v["gruppa"] else v["otlichie"]) + povtor(v)


def povtor(v):
    """Пометка «= № 202»: результат (шесть показателей и входы) совпал с более ранним вариантом той же стратегии."""
    return f" (= № {C.nomer_str(v['povtor'])})" if v.get("povtor") else ""


def opisanie_slovami(v):
    """Описание варианта для «Главного»: только отличие от базы, словами (без номеров других вариантов и имён полей)."""
    if v["otlichie"] in ("", "—"):
        return "база: " + (v["gruppa"] or "—")
    return perevod(v["otlichie"])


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
