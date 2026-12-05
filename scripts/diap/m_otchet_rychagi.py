"""M9b: рычаги владельца → варианты. Файл `rychagi_vladelca.csv` — перечень рычагов с правилом отнесения (поле описания варианта и
значения), номеров в нём нет: номера выводит код из полей вариантов (`kartochki/K<N>_varianty.json`, ключ `pole`).

Столбцы файла: `rychag`; `pole` (имя поля описания; «(пусто)» — вариант без полей, то есть база; «(все)» — рычаг действует на все
варианты); `znacheniya` (допустимые значения через пробел; «*» — любое); `krome` (исключения через пробел: «поле» — вариант с этим
полем не относится; «поле=значение» — не относится при этом значении).

Сравнение со своей парой: для варианта A с рычагом пара B — вариант той же стратегии, чьё описание равно описанию A без поля рычага
(то есть та же сборка без рычага). Сравнение — по мере: меньше — лучше."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m_otchet_chtenie as C  # noqa: E402
from l9_format import Otkaz  # noqa: E402

POLE_PUSTO = "(пусто)"
POLE_VSE = "(все)"
STOLBCY = ("rychag", "pole", "znacheniya", "krome")


def pravila(ctx):
    """[{imya, pole, znach (None — любое), krome}] в порядке файла; нет файла — None; нет столбцов правила — отказ."""
    rows = ctx.csv("rychagi_vladelca.csv", v_tablicah=False)
    if rows is None:
        return None
    if rows and not set(STOLBCY) <= set(rows[0]):
        raise Otkaz("rychagi_vladelca.csv: нужны столбцы " + ", ".join(STOLBCY) + " (правило отнесения; номеров в файле нет)")
    res = []
    for r in rows:
        z = r["znacheniya"].split()
        res.append({"imya": r["rychag"], "pole": r["pole"].strip(), "znach": None if z == ["*"] else set(z), "krome": r["krome"].split()})
    return res


def _tekst(x):
    return str(x).lower() if isinstance(x, bool) else str(x)


def otnositsya(pr, pole):
    """Относится ли вариант с описанием `pole` (словарь) к рычагу `pr`."""
    if pr["pole"] == POLE_VSE:
        return True
    if pr["pole"] == POLE_PUSTO:
        return not pole
    if pr["pole"] not in pole or (pr["znach"] is not None and _tekst(pole[pr["pole"]]) not in pr["znach"]):
        return False
    for k in pr["krome"]:
        imya, _, z = k.partition("=")
        if imya in pole and (not z or _tekst(pole[imya]) == z):
            return False
    return True


def opisaniya(ctx):
    """{(круг, номер): поля описания} — по карточкам кругов `K<N>_varianty.json`; круг без карточки в словарь не входит."""
    res = {}
    for k in C.krugi(ctx):
        j = ctx.json_kartochki(k)
        for n, d in ((j or {}).get("varianty") or {}).items():
            res[(k, int(n))] = d.get("pole", {})
    return res


def rychagi(ctx):
    """[{imya, spisok: {круг: [номера]} или {«все»: «все»}, pravilo}] в порядке файла; нет файла — None. Номера — по полям вариантов."""
    pr_list = pravila(ctx)
    if pr_list is None:
        return None
    op = opisaniya(ctx)
    res = []
    for pr in pr_list:
        if pr["pole"] == POLE_VSE:
            res.append({"imya": pr["imya"], "spisok": {"все": "все"}, "pravilo": pr})
            continue
        sp = {}
        for (k, n), pole in sorted(op.items()):
            if otnositsya(pr, pole):
                sp.setdefault(k, []).append(n)
        res.append({"imya": pr["imya"], "spisok": sp, "pravilo": pr})
    return res


def _kluch(pole):
    return json.dumps(pole, sort_keys=True, ensure_ascii=False)


def para_bez_rychaga(pr, v, vs, op):
    """Вариант B — та же сборка, что у `v`, но без поля рычага `pr` (описание совпадает); нет такого или у `v` нет описания — None."""
    if pr["pole"] in (POLE_PUSTO, POLE_VSE) or (v["krug"], v["nomer"]) not in op:
        return None
    bez = {k: x for k, x in op[(v["krug"], v["nomer"])].items() if k != pr["pole"]}
    for b in vs:
        if b["strategiya"] == v["strategiya"] and (b["krug"], b["nomer"]) != (v["krug"], v["nomer"]) \
                and _kluch(op.get((b["krug"], b["nomer"]), None)) == _kluch(bez):
            return b
    return None


def sravnenie(pr, varianty_rychaga, vs, op):
    """(лучше, так же, хуже, пустых) по мере: варианты с рычагом против пары без рычага; пары нет — вариант не считается; пустой
    вариант с рычагом (ни одного входа) лучше не бывает (правило Д-010) — он считается отдельно."""
    luchshe = takzhe = huzhe = pustyh = 0
    for v in varianty_rychaga:
        b = para_bez_rychaga(pr, v, vs, op)
        if b is None:
            continue
        if v["pustoj"]:
            pustyh += 1
            continue
        luchshe += v["mera"] < b["mera"]
        takzhe += v["mera"] == b["mera"]
        huzhe += v["mera"] > b["mera"]
    return luchshe, takzhe, huzhe, pustyh


def tekst_sravneniya(chisla):
    """«лучше 0, так же 2, хуже 2» (и «, пустых 1» — вариант с рычагом без входов); пар нет — «нет пар»."""
    if not sum(chisla):
        return "нет пар"
    return f"лучше {chisla[0]}, так же {chisla[1]}, хуже {chisla[2]}" + (f", пустых {chisla[3]}" if chisla[3] else "")
