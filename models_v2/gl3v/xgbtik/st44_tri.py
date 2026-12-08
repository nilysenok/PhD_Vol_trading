"""Лист ЗК-Л3: таблицы «K14, опора без деревьев, версия» и «три строки сравнения» — из csv листа ЗК-Л1 (`zakrytie/TRI_STROKI.csv`, `STROKI_SRAVNENIYA.csv`). Общие для описания 2.2 (`st40_res`)
и приложения (`st44_part`); моноширинные блоки не шире 60 знаков; названий ступеней пакета нет (они — в `STROKI_SRAVNENIYA.md` и приложении). Опора версии — «логарифмическая HAR по панели 17 бумаг»;
«K14» — только базовая HAR-J."""
from __future__ import annotations

from .consts import HORIZONS
from .st40_src import num
from .st40_tabl import block, pv, ru, sg

OPORA = "логарифмическая HAR по панели 17 бумаг"
WIN = (("full", "full А"), ("fullB", "full Б"), ("bez2022", "без 2022"), ("2019", "2019"), ("dev", "dev"))
STEP = {"опора": "K14>опора", "версия": "опора>версия"}
BLOK_TITLE = ("принятая версия (справка)", "(а) опора только из частей K14 (`l0c62g`)", "(б) опора по каждой бумаге отдельно (`lpc62g`)", "(в) прежняя версия X-025 на честно посчитанной опоре (`st`)")


def _lv(rows: list, h: int) -> dict:
    return {(r["ryad"], r["okno"]): r for r in rows if r["tip"] == "uroven" and int(r["h"]) == h}


def tri_levels(rows: list, h: int) -> str:
    """Два блока: М17 (K14, опора, опора* — только если форма иная, версия) по пяти окнам; разность к K14, %."""
    lv = _lv(rows, h)
    names = [x for x in ("K14", "опора", "опора*", "версия") if (x, "full") in lv]
    m = [[x] + [ru(num(lv[(x, o)]["m17"]), 4) for o, _ in WIN] for x in names]
    d = [[x] + [sg(num(lv[(x, o)]["razn_pct"])) for o, _ in WIN] for x in names if x != "K14"]
    return block(["М17"] + [w for _, w in WIN], m) + "\n\n" + block(["к K14, %"] + [w for _, w in WIN], d)


def tri_steps(rows: list, h: int) -> str:
    """Шаги: опора к K14 и версия к опоре (основная форма версии) на четырёх окнах с p теста разности потерь."""
    out = []
    for r in rows:
        if r["tip"] == "shag" and int(r["h"]) == h and (r["ryad"], r["baza"]) in (("опора", "K14"), ("версия", "опора")) and r["okno"] != "dev":
            lab = dict(WIN)[r["okno"]]
            out.append([STEP[r["ryad"]], lab, sg(num(r["razn_pct"])), pv(num(r["p_nw"])), pv(num(r["p_proekt"]))])
    return block(["шаг", "окно", "разн,%", "p_NW", "p_пр"], out, left=2)


def tri_text(rows: list) -> str:
    parts = []
    for h in HORIZONS:
        star = any(r["ryad"] == "опора*" and int(r["h"]) == h for r in rows)
        note = " «опора*» — опора в лучшей по dev форме прогноза (форма версии иная только на этом горизонте; выбор формы по dev — потолок). Шаги опоры* — в `TRI_STROKI.md`." if star else ""
        parts.append(f"h{h}.{note}\n\n{tri_levels(rows, h)}\n\n{tri_steps(rows, h)}")
    return "\n\n".join(parts)


def groups(rows: list) -> list:
    """[(блок, [(строка, [строки csv по h])])] в порядке файла."""
    out: dict = {}
    for r in rows:
        out.setdefault(r["blok"], {}).setdefault(r["stroka"], []).append(r)
    return [(b, list(g.items())) for b, g in out.items()]


def missed(rs: list) -> str:
    """Не взятые цели строки: «h1 full, h1 2019» из столбца ne_vzyaty по горизонтам."""
    return ", ".join(f"h{int(r['h'])} {x.strip()}" for r in rs for x in r["ne_vzyaty"].split(",") if x.strip())


def taken(rs: list) -> tuple:
    return sum(int(r["celi_vzyato"]) for r in rs), sum(int(r["celi_vsego"]) for r in rs)


def stroka_block(rs: list, pairs: bool = False) -> str:
    rows = [[f"h{int(r['h'])}"] + [ru(num(r[k]), 4) for k in ("full_A", "full_B", "t2019", "dev")] + [f"{r['celi_vzyato']}/{r['celi_vsego']}"] for r in rs]
    out = block(["h", "full А", "full Б", "2019", "dev", "цели"], rows)
    if pairs:
        out += "\n\nПары: " + "; ".join(f"h{int(r['h'])} `{r['stupen']} · {r['forma']}`" for r in rs) + "."
    return out


def stroki_text(rows: list, pairs: bool = False) -> str:
    out = []
    for i, (b, items) in enumerate(groups(rows)):
        out.append(f"**{BLOK_TITLE[i]}**")
        for name, rs in items:
            k, t = taken(rs)
            miss = missed(rs)
            out.append(f"*{name}* — взято {k} из {t}" + (f"; не взяты: {miss}." if miss else ".") + f"\n\n{stroka_block(rs, pairs)}")
    return "\n\n".join(out)
