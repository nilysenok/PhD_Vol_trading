"""M5: чтение таблиц для отчёта владельцу по честному варианту (`m_otchet.py`). Ничего не считает движком.

Все входы — относительно каталога `diap` (по умолчанию docs/plany/diap): `celi_chestnyj.csv`, `reestr_popytok.csv`,
`rychagi_vladelca.csv` (рычаг + правило отнесения, без номеров и чисел; см. `m_otchet_rychagi.py`), `razvedka_do_testa.csv`
(числа разведки со ссылкой на файл и дословный фрагмент; сборщик сверяет число с источником, `m_otchet_istochnik.py`), `ZHURNAL.md`,
`kartochki/K<N>_varianty.json`, `tables/*.csv`.
Обязательны только `celi_chestnyj.csv` и `tables/m_krug1_varianty.csv`; остальное необязательно: нет файла — раздел
пишет явную строку «ещё не посчитано» (см. `Kontekst.csv`).
Круги — все файлы `tables/m_krug<N>_varianty.csv` подряд с N = 1. Необязательные столбцы таблицы вариантов:
`pustoj` («да»/«нет»; нет столбца — пустой = «входов 0»), `sharpe_ew_2018_2021` и `vhodov_vsego_2018_2021`
(нет — берутся из `tables/m_validaciya.csv`: `krug, nomer, strategiya, sharpe_ew, vhodov_vsego`).
"""
import csv
import json
import re
import sys
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m_otchet_istochnik as IST  # noqa: E402
from l9_format import Otkaz  # noqa: E402

DIAP = Path(__file__).resolve().parents[2] / "docs/plany/diap"
POKAZ = ["sharpe_ew", "dohodnost_pct", "ekspoziciya_pct", "sdelok_vhodov_v_god", "prosadka_pct",
         "dolya_pribylnyh_dnej_pct"]
NAZV = {"sharpe_ew": "Шарп (равные веса, 17 бумаг)", "dohodnost_pct": "доходность, % годовых",
        "ekspoziciya_pct": "экспозиция, %", "sdelok_vhodov_v_god": "сделок в год",
        "prosadka_pct": "макс. просадка, %", "dolya_pribylnyh_dnej_pct": "доля прибыльных дней, %"}
KRATKO = {"sharpe_ew": "Шарп", "dohodnost_pct": "доходн., %", "ekspoziciya_pct": "эксп., %",
          "sdelok_vhodov_v_god": "сд./год", "prosadka_pct": "просадка, %", "dolya_pribylnyh_dnej_pct": "приб. дн., %"}
ZNAKOV = {"sharpe_ew": 3, "dohodnost_pct": 2, "ekspoziciya_pct": 2, "sdelok_vhodov_v_god": 2, "prosadka_pct": 2,
          "dolya_pribylnyh_dnej_pct": 1}
STRATEGII = ("S5", "S6")


def D(x):
    """Decimal из строки CSV; пусто — None."""
    s = str(x).strip()
    return Decimal(s) if s else None


def kl(v):
    return (v["krug"], v["nomer"], v["strategiya"])


def nomer_str(n):
    return f"{int(n):02d}"


class Kontekst:
    """Каталог входов `diap` и кэш прочитанных файлов."""

    def __init__(self, diap=None):
        self.diap = Path(diap) if diap else DIAP
        self.tabl = self.diap / "tables"
        self._kesh = {}

    def csv(self, imya, v_tablicah=True):
        """Строки CSV (словари) или None, если файла нет (файл есть, но пуст — [])."""
        f = (self.tabl if v_tablicah else self.diap) / imya
        if not f.is_file():
            return None
        if f not in self._kesh:
            with f.open(newline="", encoding="utf-8") as fh:
                self._kesh[f] = list(csv.DictReader(fh))
        return self._kesh[f]

    def spisok_tablic(self, shablon):
        return sorted(p.name for p in self.tabl.glob(shablon))

    def zhurnal(self):
        f = self.diap / "ZHURNAL.md"
        return f.read_text(encoding="utf-8").splitlines() if f.is_file() else None

    def json_kartochki(self, krug):
        f = self.diap / "kartochki" / f"K{krug}_varianty.json"
        return json.loads(f.read_text(encoding="utf-8")) if f.is_file() else None


def celi(ctx):
    """{(стратегия, показатель): Decimal} из celi_chestnyj.csv (обязательна, 12 строк)."""
    rows = ctx.csv("celi_chestnyj.csv", v_tablicah=False)
    if not rows:
        raise Otkaz(f"нет файла целей {ctx.diap / 'celi_chestnyj.csv'}")
    c = {(r["strategiya"], r["pokazatel"]): D(r["znachenie"]) for r in rows}
    for s in STRATEGII:
        for p in POKAZ:
            if (s, p) not in c:
                raise Otkaz(f"celi_chestnyj.csv: нет цели {s} {p}")
    return c


def otklonenie(znach, cel):
    """|значение − цель| / |цель| (одно определение меры, правило Д-008, п. 4)."""
    return abs(znach - cel) / abs(cel)


def _da(x):
    return str(x).strip() in ("да", "1", "True", "true")


def _validaciya(ctx):
    rows = ctx.csv("m_validaciya.csv") or []
    return {(int(r["krug"]), int(r["nomer"]), r["strategiya"]): r for r in rows}


def _nomer_povtora(x):
    """Значение столбца `povtor_rezultata` (номер более раннего варианта, возможно «№ 202») → число; пусто — 0 (повтора нет)."""
    m = re.search(r"\d+", str(x))
    return int(m.group()) if m else 0


def _povtory(vs):
    """Варианты без столбца `povtor_rezultata`: повтор — более ранний вариант той же стратегии с теми же шестью показателями и
    числом входов до 6-го знака (пустые варианты не помечаются). 0 — повтора нет."""
    dop = Decimal("0.000001")
    videli = {}
    for v in sorted(vs, key=lambda x: (x["krug"], x["nomer"], x["strategiya"])):
        kluch = (v["strategiya"], tuple(v["pokaz"][p].quantize(dop) for p in POKAZ), v["vhodov"])
        if v["povtor"] is None:
            v["povtor"] = 0 if v["pustoj"] else videli.get(kluch, 0)
        videli.setdefault(kluch, v["nomer"])


def _stroka_varianta(r, krug, cel, val):
    v = {"krug": krug, "nomer": int(r["nomer"]), "strategiya": r["strategiya"], "gruppa": r.get("gruppa", ""), "hash": r.get("hash", ""),
         "otlichie": r.get("otlichie", ""), "chestnyj": _da(r.get("chestnyj", "да")),
         "mera": D(r["mera_strategii"]), "vhodov": int(Decimal(r["vhodov_vsego"]))}
    v["bez_pozicij"] = int(Decimal(r["bumag_bez_pozicij"])) if r.get("bumag_bez_pozicij", "") != "" else None
    v["pokaz"] = {p: D(r[p]) for p in POKAZ}
    v["otkl"] = {p: D(r["otkl_" + p]) for p in POKAZ}
    v["pustoj"] = _da(r["pustoj"]) if "pustoj" in r and r["pustoj"] != "" else v["vhodov"] == 0
    v["sharpe_vyshe"] = v["pokaz"]["sharpe_ew"] > 0
    for p in POKAZ:  # отклонение — по целям; расхождение с таблицей — отказ
        if abs(otklonenie(v["pokaz"][p], cel[(v["strategiya"], p)]) - v["otkl"][p]) > Decimal("0.00001"):
            raise Otkaz(f"круг {krug}, № {v['nomer']}, {v['strategiya']}: отклонение «{p}» в таблице не равно расчёту по целям")
    if abs(max(v["otkl"].values()) - v["mera"]) > Decimal("0.00001"):
        raise Otkaz(f"круг {krug}, № {v['nomer']}, {v['strategiya']}: мера не равна наибольшему из шести отклонений")
    v["sharpe_ov"] = D(r.get("sharpe_obratnye_vol", ""))  # Шарп S5 при весах, обратных волатильности (M8a); нет столбца — None
    v["ves_bez_sdelok"] = D(r.get("obr_vol_ves_bez_sdelok_pct", ""))  # наибольшая по годам доля веса на бумагах без сделок, % (M9a); нет — None
    v["povtor"] = _nomer_povtora(r["povtor_rezultata"]) if "povtor_rezultata" in r else None  # None — столбца нет (считается кодом)
    v["val_sharpe"] = D(r.get("sharpe_ew_2018_2021", ""))
    v["val_vhodov"] = D(r.get("vhodov_vsego_2018_2021", ""))
    z = val.get((krug, v["nomer"], v["strategiya"]))
    if z:  # чего нет в столбцах таблицы вариантов — берём из m_validaciya.csv
        v["val_sharpe"] = v["val_sharpe"] if v["val_sharpe"] is not None else D(z["sharpe_ew"])
        v["val_vhodov"] = v["val_vhodov"] if v["val_vhodov"] is not None else D(z["vhodov_vsego"])
    return v


def nomera_krugov(ctx):
    """Номера кругов: по файлам `m_krug<N>_varianty.csv` и по реестру вместе. Пропуск номера или круг только в одном из двух
    источников — отказ (круг не должен теряться молча)."""
    fajly = sorted(int(m[1]) for x in ctx.spisok_tablic("m_krug*_varianty.csv") if (m := re.fullmatch(r"m_krug(\d+)_varianty\.csv", x)))
    rows = reestr(ctx)
    v_reestre = None if rows is None else sorted({int(r["krug"]) for r in rows if r["krug"] not in ("0", "")})
    if not fajly:
        raise Otkaz(f"нет таблицы кругов {ctx.tabl / 'm_krug1_varianty.csv'}")
    if v_reestre is not None and v_reestre != fajly:
        raise Otkaz("круги в реестре попыток и в файлах `m_krug<N>_varianty.csv` не совпадают: в реестре "
                    f"{v_reestre}, в файлах {fajly}")
    if fajly != list(range(1, fajly[-1] + 1)):
        raise Otkaz(f"пропущен номер круга: есть {fajly}")
    return fajly


def _sverit_s_reestrom(ctx, vs):
    """Каждая строка таблицы вариантов найдена в реестре по (круг, стратегия, хэш) и равна ему по шести показателям и мере;
    число строк круга в таблице равно числу строк реестра (подмена строки без пересчёта реестра — отказ)."""
    rows = reestr(ctx)
    if rows is None:
        return
    po = {}
    for r in rows:
        if r["krug"] not in ("0", ""):
            po.setdefault((int(r["krug"]), r["strategiya"]), []).append(r)
    for (k, s), z in po.items():
        n = sum(1 for v in vs if v["krug"] == k and v["strategiya"] == s)
        if n != len(z):
            raise Otkaz(f"круг {k}, {s}: в реестре {len(z)} строк, в таблице вариантов {n}")
    for v in vs:
        s = v["strategiya"]
        r = next((x for x in reversed(po.get((v["krug"], s), [])) if x["hash"] == v["hash"]), None)
        if r is None:
            raise Otkaz(f"круг {v['krug']}, № {v['nomer']}, {s}: хэша {v['hash']!r} нет в реестре попыток")
        dop = Decimal("0.000001")
        raznye = [p for p in POKAZ if D(r[f"{s}_{p}"]) is None or abs(D(r[f"{s}_{p}"]) - v["pokaz"][p]) > dop]
        if raznye or D(r["mera"]) is None or abs(D(r["mera"]) - v["mera"]) > dop:
            raise Otkaz(f"круг {v['krug']}, № {v['nomer']}, {s}: строка таблицы вариантов не равна строке реестра "
                        f"(показатели {raznye or 'равны'}, мера таблицы {v['mera']}, реестра {r['mera']})")


def varianty(ctx):
    """Все варианты всех кругов (список словарей), по порядку кругов, затем номеров и стратегий. Нет круга 1 — отказ."""
    if "varianty" in ctx._kesh:
        return ctx._kesh["varianty"]
    cel = celi(ctx)
    val = _validaciya(ctx)
    res = []
    for krug in nomera_krugov(ctx):
        res += [_stroka_varianta(r, krug, cel, val) for r in ctx.csv(f"m_krug{krug}_varianty.csv")]
    _sverit_s_reestrom(ctx, res)
    _povtory(res)
    ctx._kesh["varianty"] = res
    return res


def krugi(ctx):
    return sorted({v["krug"] for v in varianty(ctx)})


def obshchie(ctx, krug):
    """Номера вариантов круга «одни параметры на все 17 бумаг»: по полю `ob_ekt` карточки K<N>_varianty.json;
    нет карточки — по тексту отличия («17», «общие»)."""
    j = ctx.json_kartochki(krug)
    if j:
        return {int(n) for n, d in j["varianty"].items() if d.get("pole", {}).get("ob_ekt") == "obshchie"}
    return {v["nomer"] for v in varianty(ctx) if v["krug"] == krug and
            ("17" in v["otlichie"] or "общие" in v["otlichie"])}


def reestr(ctx):
    return ctx.csv("reestr_popytok.csv", v_tablicah=False)


def popytki(ctx):
    """Число попыток по реестру (правило Д-010, п. 3: по стратегиям; строка круга 0 содержит обе стратегии и
    считается попыткой каждой). Нет реестра — None.
    «vsego» — все строки стратегии (с нечестными строками круга 0: потолки, окно с годом); «chestnyh» — честные попытки на
    тестовом периоде; «razlichnyh» — из честных различные по результату (шесть показателей совпали до 6 знаков — одна)."""
    rows = reestr(ctx)
    if rows is None:
        return None
    dop = Decimal("0.000001")
    vsego, chestnyh, raznye = {}, {}, {}
    for s in STRATEGII:
        moi = [r for r in rows if r["krug"] == "0" or r["strategiya"] == s]
        chest = [r for r in moi if _da(r["chestnyj"])]
        vsego[s], chestnyh[s] = len(moi), len(chest)
        raznye[s] = len({tuple(D(r[f"{s}_{p}"]).quantize(dop) for p in POKAZ) for r in chest})
    po_krugam = {}
    for r in rows:
        if r["krug"] != "0":
            po_krugam[int(r["krug"])] = po_krugam.get(int(r["krug"]), 0) + 1
    k0 = [r for r in rows if r["krug"] == "0"]
    return {"vsego": vsego, "chestnyh": chestnyh, "razlichnyh": raznye, "strok": len(rows), "krug0": len(k0),
            "krug0_chestnyh": sum(1 for r in k0 if _da(r["chestnyj"])), "po_krugam": po_krugam,
            "nechestnyh": sum(1 for r in rows if not _da(r["chestnyj"]))}


def razvedka_stroki(ctx):
    """Все строки `razvedka_do_testa.csv`, проверенные по источникам (`m_otchet_istochnik`: фрагмент отчёта аналитика есть в файле,
    число то же; иначе Otkaz). Нет файла — None."""
    rows = ctx.csv("razvedka_do_testa.csv", v_tablicah=False)
    if rows is None:
        return None
    if "razvedka_ok" not in ctx._kesh:
        IST.proverit(rows, ctx.diap)
        ctx._kesh["razvedka_ok"] = True
    return rows


def razvedka(ctx):
    """Строки разведки на годах до теста (без строк-фактов): последний круг каждой стратегии; нет файла — None."""
    rows = razvedka_stroki(ctx)
    if rows is None:
        return None
    osn = [r for r in rows if not r.get("fakt")]
    return {s: max((r for r in osn if r["strategiya"] == s), key=lambda r: int(r["krug"]), default=None) for s in STRATEGII}


def razvedka_fakt(ctx, strategiya, fakt):
    """Строка-факт разведки (`fakt` в таблице: sdvig_granicy, ves_perestanovka, ves_1_iz_636, ves_chestnyj_sejchas) или None."""
    rows = razvedka_stroki(ctx) or []
    return next((r for r in reversed(rows) if r["strategiya"] == strategiya and r.get("fakt") == fakt), None)


def razvedka_luchshij_sharp(ctx, strategiya):
    """(лучший Шарп на 2018–2021, круг строки) — по последней строке стратегии, где он указан; нет — None."""
    osn = [r for r in razvedka_stroki(ctx) or [] if not r.get("fakt") and r["strategiya"] == strategiya and r.get("luchshij_sharp")]
    r = max(osn, key=lambda x: int(x["krug"]), default=None)
    return (D(r["luchshij_sharp"]), int(r["krug"])) if r else None


def mera_kruga0(ctx):
    """Лучшая мера среди честных строк реестра круга 0 (общий исходный уровень для круга 1) или None."""
    rows = reestr(ctx) or []
    m = [D(r["mera"]) for r in rows if r["krug"] == "0" and _da(r["chestnyj"]) and r["mera"]]
    return min(m) if m else None


