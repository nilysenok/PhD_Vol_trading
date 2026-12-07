"""Файл кандидатов круга 11 (`krug_11/KANDIDATY.csv`; карточка К11 п. 3–4, лист К11-Л3). Формат — как у прежних кругов (`st30_kandidaty`): h; stupen; rol; gruppa; konstr.

gruppa — ОПОРА (`lpc62k` … `st`); konstr: `v25`…`v100` — `T28ov{u}` (общие деревья, доля u %), `b25`…`b100` — `T28ob{u}` (деревья своей бумаги), `0` — `T28o_0` (опора без деревьев).
Выбор (`vybor`): `T28ov{u}` и `T28ob{u}` шести опор, h 1, 5, 22 (на h5 и h22 правило берёт только общие деревья — `st36_pravilo.pool_h`; пары своей бумаги всё равно попытки);
рядом (`ryadom`): те же на `st`; справка (`spravka`): `T28o_0` восьми опор (в том числе `lpceg` и `st`). Формы ступени — все, определённые пакетом; в файле их нет.
"""
from __future__ import annotations

from . import st30_kandidaty as K
from .st36_pravilo import HS, OPORY_K11, SHARES, SIX


def stage_name(o: str, konstr: str) -> str:
    """`T28o_0` / `T28ov{u}` / `T28ob{u}` (имена листа К11-Л2, раздел «API» `ZHURNAL_L2.md`)."""
    return f"T28{o}_0" if konstr == "0" else f"T28{o}{konstr}"


def candidates_k11() -> list:
    """Кандидаты круга 11: 6 × 8 × 3 = 144 строки выбора, 24 строки `st` (рядом), 24 справки `T28o_0`; всего 192 строки, 64 ступени."""
    out = []
    for h in HS:
        for o in OPORY_K11:
            if o == "lpceg":
                continue  # деревьев на lpceg нет: только справка
            role = "vybor" if o in SIX else "ryadom"
            out += [(h, stage_name(o, f"{fam}{u}"), role, o, f"{fam}{u}") for fam in ("v", "b") for u in SHARES]
        out += [(h, stage_name(o, "0"), "spravka", o, "0") for o in OPORY_K11]
    return [dict(zip(K.HEAD, [str(v) for v in r])) for r in out]


def check_vybor(rows: list) -> None:
    """Круг 11: в роли `vybor` — только пары шести опор (`st`, `lpceg` в выбор не входят) и только `v`/`b`; иначе Refusal до записи."""
    bad = [f"h{r['h']} {r['stupen']}" for r in rows if r["rol"] == "vybor" and (r["gruppa"] not in SIX or r["konstr"][:1] not in ("v", "b"))]
    if bad:
        raise K.Refusal(f"в выборе круга 11 пары не шести опор или без деревьев: {', '.join(bad[:4])}")
