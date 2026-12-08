"""X032-П п. 1-2: STROKI_SRAVNENIYA своим кодом и проверка выбора.
Выбор внутри опоры - по карточке круга 11 (п. 3-4), из STUPENI_K11.csv (M17_dev, допуск считается СВОИМ кодом по числам и целям CELI_K11.csv, чтение А):
  пул h1 - ступени v и b (конструкция - первая буква `konstr`), h5 и h22 - только v; допущена пара, у которой full А и 2019 не выше целей (и full+ на h5, h22);
  лучшая по dev допущенная; на h1 общая ступень v в пределах 0,1 % по dev от лучшей - вместо неё; допущенных нет - лучшая по dev из пула.
Числа выбранных пар (full А, full Б, 2019, dev) пересчитываются из ячеек и сверяются с STROKI_SRAVNENIYA.csv; число взятых целей - своё.
Контроль «не по full / 2019»: тот же отбор, но по full А (и по 2019) - отдельно покажет, что файл выбран иначе (иное решение), и что пары файла = пары выбора по dev.
Строка (в): конструкции прежней версии на опоре st (круг 10: T12_27st12 / T12_27stv100; круг 11 с запретом: T28stb100 / T28stv100) в формах прежней версии (VYBOR кр. 7: T2c30, T2c30, T2a)."""
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, "docs/plany/xgb/proverki/x032")
import x32_lib as L  # noqa: E402

TIE = 0.001
OLDFORM = {1: "T2c30", 5: "T2c30", 22: "T2a"}


def rows(path: str) -> list:
    out = []
    for r in L.read_semi(path):
        out.append({"stupen": r["stupen"], "forma": r["forma"], "h": int(r["h"]), "rol": r["rol"], "gruppa": r["gruppa"], "kind": r["konstr"][:1],
                    "dev": L.num(r["M17_dev"]), "full": L.num(r["M17_full_A"]), "fullB": L.num(r["M17_full_B"]), "2019": L.num(r["M17_2019"])})
    return out


def admitted(r: dict, g: dict) -> bool:
    return all(round(r[win], 12) <= round(b, 12) for _, win, b in L.checks(r["h"], g))


def key(r: dict, by: str = "dev") -> tuple:
    return (r[by], r["stupen"], r["forma"])


def select(R: list, o: str, h: int, g: dict, by: str = "dev") -> tuple:
    pool = [r for r in R if r["rol"] == "vybor" and r["gruppa"] == o and r["h"] == h and r["kind"] in (("v", "b") if h == 1 else ("v",))]
    adm = [r for r in pool if admitted(r, g)]
    if not adm:
        return min(pool, key=lambda r: key(r, by)), False
    top = min(adm, key=lambda r: key(r, by))
    if h == 1 and by == "dev":
        near = [r for r in adm if r["kind"] == "v" and r["dev"] <= top["dev"] * (1 + TIE)]
        if near:
            top = min(near, key=key)
    return top, True


def recompute(stage: str, form: str, h: int) -> dict:
    return L.pair_windows(stage, form, h)


def main() -> int:
    g = L.goals()
    R11, R10 = rows(L.TIK + "/krug_11/STUPENI_K11.csv"), rows(L.TIK + "/krug_10/STUPENI_K10.csv")
    import csv
    refrows = L.read_semi(L.ZAK + "/STROKI_SRAVNENIYA.csv")
    print("строк csv:", len(refrows))
    popytki = {(r["stupen"], r["forma"]) for r in csv.DictReader(open(L.TIK + "/POPYTKI.csv"), delimiter=";")}
    bad = 0
    tot = {}
    cmp_count = 0
    chosen = []  # (блок, подпись, h, ступень, форма)
    for blk, o in (("a", "l0c62g"), ("b", "lpc62g")):
        for h in L.HS:
            r, adm = select(R11, o, h, g)
            chosen.append((blk, "выбор", h, r["stupen"], r["forma"], adm))
            r2, _ = select(R11, o, h, g, "full")
            r3, _ = select(R11, o, h, g, "2019")
            same_full = (r2["stupen"], r2["forma"]) == (r["stupen"], r["forma"])
            same_19 = (r3["stupen"], r3["forma"]) == (r["stupen"], r["forma"])
            print(f"({blk}) h{h} выбор по dev: {r['stupen']} · {r['forma']} (допущена: {adm}); по full А выбрал бы {r2['stupen']} · {r2['forma']} ({'то же' if same_full else 'ДРУГАЯ'}); по 2019 {r3['stupen']} · {r3['forma']} ({'то же' if same_19 else 'ДРУГАЯ'})")
            o0 = [x for x in R11 if x["stupen"] == f"T28{o}_0" and x["h"] == h]
            b0 = min(o0, key=key)
            chosen.append((blk, "опора без дер.", h, b0["stupen"], b0["forma"], None))
    for h in L.HS:
        st = {1: "T12_27st12", 5: "T12_27stv100", 22: "T12_27stv100"}[h]
        chosen.append(("v", "честно, круг 10", h, st, OLDFORM[h], None))
        st = {1: "T28stb100", 5: "T28stv100", 22: "T28stv100"}[h]
        chosen.append(("v", "честно + запрет вых.", h, st, OLDFORM[h], None))
        o0 = [x for x in R11 if x["stupen"] == "T28st_0" and x["h"] == h]
        b0 = min(o0, key=key)
        chosen.append(("v", "st без дер.", h, b0["stupen"], b0["forma"], None))
    asis = {1: ("T12_18gp12", "T2c30"), 5: ("T12_20v100", "T2c30"), 22: ("T12_20v100", "T2a")}
    for h, (s, f) in asis.items():
        chosen.append(("v", "как была", h, s, f, None))
    ver = {int(r["h"]): r for r in L.read_semi(L.TIK + "/krug_11/VYBOR_K11.csv")}
    for h in L.HS:
        chosen.append(("0", "версия", h, ver[h]["stupen"], ver[h]["forma"], None))
    # сверка
    lines = {}
    for r in refrows:
        lines[(r["blok"], r["stroka"], int(r["h"]))] = r
    print("ключи csv (блок, строка):", sorted({(k[0], k[1]) for k in lines}))
    res = {}
    for blk, lab, h, st, fm, adm in chosen:
        if (st, fm) not in popytki:
            # допуск: ступени в POPYTKI записаны как в круге; проверим и по ступени
            print(f"ПАРА НЕ В POPYTKI: {st} · {fm}")
            bad += 1
        w = recompute(st, fm, h)
        gw = L.taken(w, h, g)
        res[(blk, lab, h)] = (st, fm, w, gw)
        tot.setdefault((blk, lab), [0, 0, []])
        tot[(blk, lab)][0] += gw[0]
        tot[(blk, lab)][1] += len(L.checks(h, g))
        tot[(blk, lab)][2] += [f"h{h} {x}" for x in gw[1]]
        r = lines.get((blk, lab, h))
        if r is None:
            print("нет строки csv:", blk, lab, h)
            bad += 1
            continue
        cmp_count += 1
        okp = r["stupen"] == st and r["forma"] == fm
        vals = {k: float(r[c]) for k, c in (("full", "full_A"), ("fullB", "full_B"), ("2019", "t2019"), ("dev", "dev"))}
        okn = all(round(w[k], 6) == round(v, 6) for k, v in vals.items())
        okt = int(r["celi_vzyato"]) == gw[0] and int(r["celi_vsego"]) == len(L.checks(h, g))
        if not (okp and okn and okt):
            bad += 1
            print("РАСХОЖДЕНИЕ", blk, lab, h, "файл:", r["stupen"], r["forma"], vals, r["celi_vzyato"], "мой:", st, fm, {k: round(v, 6) for k, v in w.items()}, gw[0])
    for (blk, lab), (n, t, f) in tot.items():
        print(f"итог {blk} / {lab}: взято {n} из {t}; не взяты: {', '.join(f) if f else '—'}")
    print(f"строк сверено: {cmp_count}; расхождений: {bad}")
    return bad


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
