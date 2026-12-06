"""HARJ-CENTR: развёртка сетки круга (`--krug N --kletki`): `docs/plany/harj/CENTR/K<N>/SETKA.json` → `KLETKI.csv` детерминированно, без счёта. Формат: {"krug": N, "ploskosti": [{"imya", "forma": [..], "lagi_iz": [..] + "lagi_max": m
(все подмножества размера 0…m) ИЛИ "lagi": [[..], ..] (явные наборы), "okno_mes": [..], "k_up": [..]}]}; плоскость — декартово произведение (порядок: forma, лаги, окно, k_up); повтор клетки между плоскостями — одна клетка (первая)."""
from __future__ import annotations

import itertools
import json

from . import ct_reestr as RE, ct_spec as S

KEYS = {"imya", "forma", "lagi_iz", "lagi_max", "lagi", "okno_mes", "k_up"}


def subsets(items, kmax: int) -> list:
    items = sorted(set(items))
    return [c for k in range(kmax + 1) for c in itertools.combinations(items, k)]


def lagsets(pl: dict) -> list:
    if ("lagi" in pl) == ("lagi_iz" in pl):
        S.die(f"плоскость {pl.get('imya')}: нужен ровно один из ключей lagi | lagi_iz (+ lagi_max)")
    if "lagi" in pl:
        return [tuple(sorted(set(x))) for x in pl["lagi"]]
    if not isinstance(pl.get("lagi_max"), int) or not 0 <= pl["lagi_max"] <= len(pl["lagi_iz"]):
        S.die(f"плоскость {pl.get('imya')}: lagi_max {pl.get('lagi_max')!r}: целое от 0 до числа лагов")
    return subsets(pl["lagi_iz"], pl["lagi_max"])


def expand(setka: dict) -> list:
    """Клетки круга в порядке плоскостей и произведения; невалидное значение или повтор id между неравными клетками — отказ."""
    n, cells, seen = setka["krug"], [], set()
    for pl in setka["ploskosti"]:
        bad = set(pl) - KEYS
        if bad or any(k not in pl for k in ("forma", "okno_mes", "k_up")):
            S.die(f"плоскость {pl.get('imya')}: лишние ключи {sorted(bad)} или нет forma | okno_mes | k_up")
        for f, ls, w, k in itertools.product(pl["forma"], lagsets(pl), pl["okno_mes"], pl["k_up"]):
            cid = S.make_id(n, float(f), ls, int(w), float(k))
            if cid not in seen:
                seen.add(cid)
                cells.append(S.check_cell(S.Kl(cid, float(f), ls, int(w), float(k))))
    if not cells:
        S.die("сетка пуста")
    return cells


def read_setka(n: int) -> dict:
    f = S.docs(n) / "SETKA.json"
    if not f.exists():
        S.die(f"{f}: файла нет")
    setka = json.loads(f.read_text(encoding="utf-8"))
    if setka.get("krug") != n:
        S.die(f"SETKA.json: krug {setka.get('krug')!r} ≠ {n}")
    return setka


def cmd_kletki(n: int) -> list:
    cells = expand(read_setka(n))
    text, f = S.kletki_text(cells), S.docs(n) / "KLETKI.csv"
    if f.exists() and f.read_text(encoding="utf-8") != text and any(r["krug"] == str(n) for r in RE.read()):
        S.die(f"круг {n} зарегистрирован: KLETKI.csv не переписывается")
    f.write_text(text, encoding="utf-8")
    return [f"круг {n}: клеток {len(cells)} → {f}"]
