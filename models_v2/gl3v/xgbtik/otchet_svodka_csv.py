"""Сводка по правилу X-012: виды (картины А, Б, общая модель) и csv в `docs/plany/xgb/tik/svodka/`. Числа с запятой, проценты; метки времени нет."""
from __future__ import annotations

from . import otchet_obshchaya as G0, otchet_odnost as O
from .otchet_metrika import otkl
from .otchet_tablicy import HS, huzhe_txt, num, pc, pct, to_csv
from .otchet_vybor import Cand

TITLES = {"A": "картина А — одна пара (ступень, форма) на три горизонта", "B": "картина Б — своя пара на каждый горизонт",
          "obshchaya_osn": "общая модель по всем бумагам, основное окно (I120 · XL6·К1 · L6)",
          "obshchaya_strog": "общая модель по всем бумагам, строгое окно (I120 · XL6·К1 · L6)",
          "spravka_T0": "справка: общая модель в базовой спецификации T0, форма exp (в выбор не входит)"}
T0_KEY = ("T0", "exp")  # справочная строка: форма exp (карточка, раздел 1); остальные формы T0 — в полной таблице
HEAD = ["kartina", "h", "stupen", "forma", "M17_dev", "M17_full", "M17_2019", "D1_full", "otkl_full_pct", "otkl_2019_pct", "vklad_full_pct",
        "vklad_2019_pct", "mera_gorizonta_pct", "planka_gorizonta", "chisla_huzhe_5pct", "B_kartiny_pct", "planka_kartiny",
        "M16_bez_IRAO_full", "M16_bez_IRAO_2019"]


def vrow(kart: str, h: int, stupen: str, forma: str, ff, f9, T: dict, **kw) -> dict:
    """Вид одной версии на одном горизонте: два числа, отклонения, вклады, мера горизонта b_h, планка."""
    vf, v9 = O.vklad(ff, T[("full", h)]), O.vklad(f9, T[("test2019", h)])
    b = max(vf, v9)
    d = {"kart": kart, "h": h, "stupen": stupen, "forma": forma, "ff": ff, "f9": f9, "of": otkl(ff, T[("full", h)]), "o9": otkl(f9, T[("test2019", h)]),
         "vf": vf, "v9": v9, "b": b, "planka": O.planka(b), "huzhe": huzhe_txt({("full", h): vf, ("test2019", h): v9}, (h,)),
         "dev": None, "d1": None, "m16f": None, "m169": None, "tikf": None, "tik9": None, "m17y": None}
    return d | kw


def _tik(kart: str, c: Cand, h: int, R: dict, T: dict) -> dict:
    m = R[c.key][h]
    return vrow(kart, h, c.key[0], c.key[1], m["full"], m["t19"], T, dev=m["dev"], d1=m["d1"], m16f=m["m16_full"], m169=m["m16_t19"],
                tikf=m["tik_full"], tik9=m["tik_t19"], m17y=m["m17y"], cand=c)


def pic(pid: str, rows: list) -> dict:
    """Картина: мера B = наибольшая мера горизонта; числа хуже +5 % — по всем её строкам."""
    B = max(r["b"] for r in rows)
    return {"id": pid, "title": TITLES[pid], "rows": rows, "B": B, "planka": O.planka(B), "vorota": O.v_vorotah(B),
            "huzhe": ", ".join(r["huzhe"] for r in rows if r["huzhe"] != "нет") or "нет"}


def general_rows(G: dict, w: str, T: dict, kart: str) -> list:
    """Строки общей модели одного окна по h1, h5, h22; пусто, если в csv нет какого-то из шести чисел."""
    fact = G["main"]["fact"][w]
    if not G0.complete(fact):
        return []
    osn = w == "osn"  # по бумагам, по годам и М16 в csv — только основное окно
    return [vrow(kart, h, G0.SPEC[h], G0.WIN_NAMES[w], fact[("full", h)], fact[("test2019", h)], T, d1=G["main"]["d1"][w].get(h),
                 m16f=G["m16_full"].get(h) if osn else None, m17y=G["gody"].get(h) if osn else None) for h in HS]


def views(R: dict, T: dict, G: dict, cs: list) -> dict:
    """{id: картина}: А, Б (если есть кандидаты) и общая модель (окна, у которых в csv есть все шесть чисел)."""
    out, a, b = {}, O.pick_a(cs, T), O.pick_b(cs, T)
    if a is not None:
        out["A"] = pic("A", [_tik("A", a, h, R, T) for h in HS])
        out["B"] = pic("B", [_tik("B", b[h], h, R, T) for h in HS])
    for w in G0.WINS:
        rows = general_rows(G, w, T, f"obshchaya_{w}")
        if rows:
            out[f"obshchaya_{w}"] = pic(f"obshchaya_{w}", rows)
    return out


def t0_pic(R: dict, T: dict, cs: list):
    """Картина-справка T0 · exp по шести числам, если пара открыта (есть в POPYTKI.csv); иначе None (тогда у T0 только dev)."""
    c = next((c for c in cs if c.key == T0_KEY), None)
    return None if c is None else pic("spravka_T0", [_tik("spravka_T0", c, h, R, T) for h in HS])


def hrow(p: dict, r: dict) -> list:
    return [r["kart"], r["h"], r["stupen"], r["forma"], num(r["dev"]), num(r["ff"]), num(r["f9"]), num(r["d1"]), pct(r["of"]), pct(r["o9"]),
            pc(r["vf"]), pc(r["v9"]), pc(r["b"]), r["planka"], r["huzhe"], pc(p["B"]) if p else "", p["planka"] if p else "",
            num(r["m16f"]), num(r["m169"])]


def vybor(pics: dict) -> str:
    """VYBOR.csv: обе картины (А и Б)."""
    return to_csv(HEAD, [hrow(p, r) for k in ("A", "B") if k in pics for p in [pics[k]] for r in p["rows"]])


def obshchaya(pics: dict, G: dict, T: dict, t0: dict | None, t0p: dict | None = None) -> str:
    """OBSHCHAYA.csv: общая модель (два окна) + справка: UPR8.XG5.I5 (h5) и Т0 · exp (шесть чисел и мера, если пара открыта `t0p`; иначе только dev `t0`)."""
    rows = [hrow(p, r) for k in ("obshchaya_osn", "obshchaya_strog") if k in pics for p in [pics[k]] for r in p["rows"]]
    for w in G0.WINS:
        f = G["i5"]["fact"][w]
        if ("full", 5) in f and ("test2019", 5) in f:
            rows.append(hrow(None, vrow(f"spravka_I5_{w}", 5, G0.I5, G0.WIN_NAMES[w], f[("full", 5)], f[("test2019", 5)], T, d1=G["i5"]["d1"][w].get(5))))
    if t0p is not None:
        rows += [hrow(t0p, r) for r in t0p["rows"]]
    for h in HS if t0 and t0p is None else ():
        rows.append(["spravka_T0", h, "T0", "exp (dev; full и 2019 не открыты)", num(t0.get(h))] + [""] * (len(HEAD) - 5))
    return to_csv(HEAD, rows)


def by_b(cs: list, T: dict) -> list:
    """Пары (без справки Т0) по возрастанию B; при равенстве — порядок ступеней."""
    rank = {c.key: i for i, c in enumerate(cs)}
    return sorted((c for c in cs if not c.pooled), key=lambda c: (O.r12(O.mera(O.vklady(c.fact, T))), rank[c.key]))


def vse_pary(R: dict, T: dict, cs: list) -> str:
    """VSE_PARY.csv: все открытые пары по возрастанию B (при равенстве — порядок ступеней)."""
    head = ["stupen", "forma"] + [f"h{h}_otkl_{w}_pct" for h in HS for w in ("full", "2019")] + ["B_pct", "planka", "chisla_huzhe_5pct", "primechanie"]
    rows = []
    for c in by_b(cs, T):
        v = O.vklady(c.fact, T)
        b = O.mera(v)
        rows.append([c.key[0], c.key[1]] + [pct(otkl(c.fact[(w, h)], T[(w, h)])) for h in HS for w in ("full", "test2019")]
                    + [pc(b), O.planka(b), huzhe_txt(v), O.note(c.key[0])])
    return to_csv(head, rows)


def tikery(pics: dict, G: dict) -> str:
    rows = []
    for k in ("A", "B", "obshchaya_osn"):
        for r in pics[k]["rows"] if k in pics else ():
            if k == "obshchaya_osn":
                rows += [[k, r["stupen"], r["forma"], r["h"], t, num(q), ""] for t, q in G["tik_full"].get(r["h"], {}).items()]
            else:
                rows += [[k, r["stupen"], r["forma"], r["h"], t, num(r["tikf"][t]), num(r["tik9"][t])] for t in r["tikf"].index]
    return to_csv(["kartina", "stupen", "forma", "h", "tiker", "qlike_full", "qlike_2019 (у общей модели нет в csv)"], rows)


def po_godam(pics: dict) -> str:
    rows = [[k, r["stupen"], r["forma"], r["h"], y, num(r["m17y"].get(y)) if r["m17y"] is not None else ""]
            for k in ("A", "B", "obshchaya_osn") if k in pics for r in pics[k]["rows"] for y in range(2017, 2026)]
    return to_csv(["kartina", "stupen", "forma", "h", "god", "M17_goda"], rows)
