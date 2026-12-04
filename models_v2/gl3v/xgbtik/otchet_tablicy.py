"""CSV отчёта круга: STUPENI, VYBOR, TIKERY, PO_GODAM, SPRAVKA. Разделитель «;», числа с запятой, отклонения в процентах.

Все функции чистые: на входе метрики `otchet_metrika.evaluate` и цели, на выходе текст файла. Метка времени в файлы не пишется
(иначе `--check` не сверялся бы с записанным).
"""
from __future__ import annotations

import csv
import io
from math import isnan

from . import otchet_odnost as O
from .consts import STAGES
from .otchet_metrika import FORMS, WINDOWS, in_band, otkl
from .otchet_vybor import HS, Cand, n_inputs, worst


def num(x, nd: int = 4) -> str:
    return "" if x is None or (isinstance(x, float) and isnan(x)) else f"{x:.{nd}f}".replace(".", ",")


def pct(x: float) -> str:
    """Доля -> проценты со знаком, запятая: 0,0336 -> «+3,36»."""
    return f"{x * 100:+.2f}".replace(".", ",")


def yn(b: bool) -> str:
    return "да" if b else "нет"


def to_csv(head: list, rows: list) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, delimiter=";", lineterminator="\n")
    w.writerow(head)
    w.writerows(rows)
    return buf.getvalue()


def order(R: dict) -> list:
    names = list(STAGES)
    return sorted(R, key=lambda k: (names.index(k[0]), FORMS.index(k[1])))


def cands(R: dict) -> list:
    return [Cand(k, n_inputs(k[0]), {h: R[k][h]["dev"] for h in HS},
                 {(w, h): R[k][h]["full" if w == "full" else "t19"] for h in HS for w in WINDOWS}, pooled=STAGES[k[0]][1])
            for k in order(R)]


def n_in(c: Cand, T: dict) -> int:
    return sum(in_band(c.fact[(w, h)], T[(w, h)]) for h in HS for w in WINDOWS)


MARK = "dvustoronnee_pravilo_do_X-012_spravochno_grafy_nizhe"  # пометка шапки: koridor_*, chisl_v_koridore_iz_6 — прежнее правило


def pc(x: float) -> str:
    """Доля -> проценты без знака: 0,0688 -> «6,88»."""
    return f"{x * 100:.2f}".replace(".", ",")


def huzhe_txt(v: dict, hs=HS) -> str:
    """Числа хуже цели больше чем на 5 %: «h1 2019 +6,88 %, h22 full +5,10 %»; таких нет — «нет»."""
    return ", ".join(f"h{h} {'2019' if w == 'test2019' else w} +{pc(x)} %" for h, w, x in O.huzhe(v, hs)) or "нет"


def stupeni(R: dict, T: dict) -> str:
    """Графы одностороннего правила (X-012) — после n_vhodov; прежние графы двустороннего правила — после пометки MARK, без изменений."""
    head = ["stupen", "forma", "n_vhodov"]
    head += [f"h{h}_vklad_{w}_pct" for h in HS for w in ("full", "2019")] + ["B_pct", "planka", "v_vorotah_B_do_5pct", "chisla_huzhe_5pct", MARK]
    for h in HS:
        head += [f"h{h}_{s}" for s in ("M17_dev", "M17_full", "D1_full", "M17_2019", "otkl_full_pct", "otkl_2019_pct",
                                       "koridor_full", "koridor_2019", "M16_bez_IRAO_full", "M16_bez_IRAO_2019")]
    rows = []
    for c in cands(R):
        v = O.vklady(c.fact, T)
        b = O.mera(v)
        r = [c.key[0], c.key[1], c.n_inputs] + [pc(v[(w, h)]) for h in HS for w in WINDOWS]
        r += [pc(b), O.planka(b), yn(O.v_vorotah(b)), huzhe_txt(v), ""]
        for h in HS:
            m, ff, f9 = R[c.key][h], c.fact[("full", h)], c.fact[("test2019", h)]
            r += [num(m["dev"]), num(ff), num(m["d1"]), num(f9), pct(otkl(ff, T[("full", h)])), pct(otkl(f9, T[("test2019", h)])),
                  yn(in_band(ff, T[("full", h)])), yn(in_band(f9, T[("test2019", h)])), num(m["m16_full"]), num(m["m16_t19"])]
        rows.append(r + [n_in(c, T)])
    return to_csv(head + ["chisl_v_koridore_iz_6"], rows)


def picks(sel: dict) -> list:
    """[(картина, h, кандидат, статус, основание)]: общая (если есть, или ближайшая) и по горизонтам (если отличается или общей нет)."""
    out = []
    c = sel["obshchaya"]
    if c is not None:
        why = f"все 6 чисел в коридоре ±5 %; попадающих {sel['n_obshchih']}; лучшая по среднему рангу М17 dev"
    else:
        c, why = sel["blizhajshaya"], "нет попадающих по всем шести числам; ближайшая по максимуму |отклонения|"
    if c is not None:
        out += [("obshchaya", h, c, "vybrana" if sel["obshchaya"] else "blizhajshaya", why) for h in HS]
    per = []
    for h in HS:
        p = sel["po_h"][h]
        if p is not None:
            per.append(("po_gorizontam", h, p, "vybrana", f"оба числа h{h} в коридоре; попадающих {sel['n_h'][h]}; лучшая по М17 dev"))
        else:
            per.append(("po_gorizontam", h, sel["blizhajshaya_h"][h], "blizhajshaya", f"h{h}: нет попадающих; ближайшая по максимуму |отклонения|"))
    if sel["obshchaya"] is None or any(p[2].key != sel["obshchaya"].key for p in per):
        out += per
    return out


def vybor(sel: dict, T: dict) -> str:
    rows = []
    for kart, h, c, st, why in picks(sel):
        hs = HS if kart == "obshchaya" else (h,)
        rows.append([kart, h, c.key[0], c.key[1], st, f"{why}; М17 dev h{h} = {num(c.dev[h])}; макс. |откл.| "
                     f"{num(worst(c, T, hs) * 100, 2)} %; чисел в коридоре {n_in(c, T)} из 6"])
    return to_csv(["kartina", "h", "stupen", "forma", "status", "osnovanie"], rows)


def tikery(R: dict, sel: dict) -> str:
    rows, seen = [], set()
    for kart, h, c, st, _ in picks(sel):
        if (kart, c.key, h) in seen:
            continue
        seen.add((kart, c.key, h))
        m = R[c.key][h]
        rows += [[kart, c.key[0], c.key[1], h, t, st, num(m["tik_full"][t]), num(m["tik_t19"][t])] for t in m["tik_full"].index]
    return to_csv(["kartina", "stupen", "forma", "h", "tiker", "status", "qlike_full", "qlike_2019"], rows)


def po_godam(R: dict, sel: dict) -> str:
    keys = list(dict.fromkeys((c.key, h) for _, h, c, _, _ in picks(sel)))
    if ("T1", "exp") in R:
        keys += [(("T1", "exp"), h) for h in HS if (("T1", "exp"), h) not in keys]
    rows = []
    for k, h in keys:
        m = R[k][h]
        rows += [[k[0], k[1], h, y, num(m["pool"].get(y)), num(m["m17y"].get(y))] for y in range(2017, 2026)]
    return to_csv(["stupen", "forma", "h", "god", "qlike_pul_goda", "M17_goda"], rows)
