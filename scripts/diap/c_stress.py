"""Ц7б: стресс-допуск круга 9 (Д-019, правила круга 9, п. 2). Только разработка (режим `razrabotka`), размер 1, окно R.

  python3 scripts/diap/c_stress.py <карточка> [--check] [--bez-zapisi] [--sha <sha_koda>]

Строки реестра с текущим `sha_koda` (или `--sha`), чьи хэши названы в `kartochki/<карточка>_varianty.json`, размер 1 и допуск Д-018 п. 1
(Шарп R1 > 0,5; R2 > 0,5; R > 1,0; входов ≥ 200) пересчитываются движком. Результат — `cel/dopusk_<карточка>.csv` (производный, перезаписывается).
S6: пять Шарпов на R — ставка ×2; без бумаги с наибольшей суммой результата (ряд обнулён, делитель прежний); 2017–2021; без 1 %
лучших сделок с входом в R (результат снят в день выхода); R2; SS = наименьший; плюс Шарп каждого года 2015–2021 (срез ряда R, шкала года).
Допуск Д9: SS > 1,0 и наименьший годовой Шарп > 0. S5: доля ночного разрыва в сумме результата ≥ 0,40; t ночного разрыва ≥ 3 в R1 и в R2;
вариант с ключом карточки `para_bez_polya` — только если его Шарп строго выше Шарпа пары и в R1, и в R2 (пары нет в реестре — отказ).
`--check` пересчитывает и сверяет с файлом до 1e-6 (код 0/1), ничего не пишет; `--bez-zapisi` — только таблица в консоль.
Круг 11 (ДОП4 раздел 6): при `stress` — ещё `ss_bez_5pct`, `dolya_bez_5pct`, `ubrano_sdelok_5pct` (лучшие 5 % сделок, k = max(1, round(0,05·N))), в конце
`KOLONKI_STRESS`; `--check` файла прежнего кода (без этих столбцов) сверяет общие столбцы и печатает, каких столбцов в файле нет."""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_progon as PR  # noqa: E402
import c_reestr as RE  # noqa: E402

GODY = tuple(range(2015, 2022))
DOPUSK_D018 = [["R1_sharpe_ew", ">", 0.5], ["R2_sharpe_ew", ">", 0.5], ["R_sharpe_ew", ">", 1.0], ["R_vhodov", ">=", 200]]
POROG_SS, POROG_DOLYA, POROG_T = 1.0, 0.40, 3.0
DOLYA_SDELOK = 0.01
DOLYA_SDELOK_5 = 0.05  # круг 11, ДОП4 раздел 6
OBNULYAEMYE = ("net", "eksp", "vhody", "oborot", "komissiya")
KOLONKI_S6 = (["ss_stavka_x2", "ss_bez_bumagi", "ss_2017_2021", "ss_bez_1pct", "ss_R2", "SS"] + [f"sh_{g}" for g in GODY]
              + ["sh_god_min", "ubrana_bumaga", "ubrano_sdelok"])
KOLONKI_S5 = ["dolya_nochi", "t_R1", "t_R2", "sharpe_R1", "sharpe_R2", "para_bez_polya", "sharpe_pary_R1", "sharpe_pary_R2"]
KOLONKI_STRESS = ["sharpe_R", "dolya_bez_1pct", "sdelok_R", "ss_bez_5pct", "dolya_bez_5pct", "ubrano_sdelok_5pct"]  # круг 10, ДОП3 раздел 4
# (ss_bez_1pct и ubrano_sdelok — уже в KOLONKI_S6); три последних — круг 11, ДОП4 раздел 6: в конец, прежние файлы их не содержат (`sverit` — по общим)
STRESS_KOLONKI = ("sharpe_R", "ss_bez_1pct", "dolya_bez_1pct", "ubrano_sdelok", "sdelok_R", "SS", "sh_god_min",
                  "ss_bez_5pct", "dolya_bez_5pct", "ubrano_sdelok_5pct")  # столбцы, допустимые в `stress`
KOLONKI = (["v", "hash_originala", "nomer", "nomer_v_kartochke", "strategiya"] + KOLONKI_S6 + KOLONKI_S5 + KOLONKI_STRESS
           + ["dopushchen_d9", "prichina"])
CELYE = {"v", "nomer", "nomer_v_kartochke", "ubrano_sdelok", "para_bez_polya", "dopushchen_d9", "sdelok_R", "ubrano_sdelok_5pct"}


class OtkazStress(ValueError):
    """Команда отказана: нет строк, нет пары фильтра, нет карточки."""


def okna_stress(okna):
    """Окна `c_dannye.OKNA` (R, R1, R2) и окно 2017–2021: с 01.01.2017 до конца R."""
    return {"R": okna["R"], "R1": okna["R1"], "R2": okna["R2"], "2017_2021": (pd.Timestamp("2017-01-01"), pd.Timestamp(okna["R"][1]))}


def _ili_nan(znacheniya):
    z = list(znacheniya)
    return float("nan") if any(math.isnan(x) for x in z) else float(min(z))


def _sharpe(pokaz, dni, stavka, okno, bumagi):
    return float(pokaz.pokazateli(dni, stavka, okno, bumagi)["sharpe_ew"])


def luchshaya_bumaga(dni, okno, bumagi, pokaz):
    """Бумага с наибольшей суммой результата (`summa_net`) на окне; равенство — первая по алфавиту."""
    return str(pokaz.po_bumagam(dni, okno, bumagi)["summa_net"].idxmax())


def bez_bumagi(dni, tiker):
    """Копия таблицы дней: ряд бумаги обнулён (net, eksp, vhody, oborot, komissiya); строки остаются, делитель портфеля прежний."""
    d = dni.copy()
    m = (d["ticker"] == tiker).to_numpy()
    for k in OBNULYAEMYE:
        d.loc[m, k] = 0.0
    return d


def sdelki_v_okne(sdelki, okno):
    """Сделки с входом в окно (включительно по последнему дню): их число — N для «без лучшего 1 %»."""
    a, b = pd.Timestamp(okno[0]), pd.Timestamp(okno[1])
    vh = pd.to_datetime(sdelki["vhod"])
    return sdelki[(vh >= a) & (vh < b + pd.Timedelta(days=1))]


def bez_luchshih_sdelok(dni, sdelki, okno, dolya=DOLYA_SDELOK):
    """(таблица дней без лучших сделок, сколько снято): из сделок с входом в окно — k = max(1, round(dolya·N)) с наибольшим `rezultat`;
    результат сделки вычитается из `net` дня её выхода у её бумаги (открытая сделка — последний день бумаги). `round` — как в Python."""
    s = sdelki_v_okne(sdelki, okno)
    if len(s) == 0:
        return dni.copy(), 0
    k = min(len(s), max(1, round(dolya * len(s))))
    luch = s.sort_values(["rezultat", "vhod", "ticker"], ascending=[False, True, True], kind="stable").head(k)
    posl = dni.groupby("ticker")["den"].max()
    den = pd.to_datetime(luch["vyhod"]).dt.normalize()
    den = den.where(den.notna(), luch["ticker"].map(posl))
    snyat = pd.Series(luch["rezultat"].to_numpy(dtype="float64"), index=pd.MultiIndex.from_arrays([luch["ticker"].to_numpy(), den.to_numpy()]))
    snyat = snyat.groupby(level=[0, 1]).sum()
    d = dni.copy()
    klyuch = pd.MultiIndex.from_arrays([d["ticker"].to_numpy(), d["den"].to_numpy()])
    if not snyat.index.isin(klyuch).all():
        raise OtkazStress("сделка выходит в день, которого нет в таблице дней бумаги")
    d["net"] = d["net"].to_numpy(dtype="float64") - snyat.reindex(klyuch).fillna(0.0).to_numpy()
    return d, int(k)


def sharpe_po_godam(dni, stavka, okno, bumagi, pokaz, gody=GODY):
    """Шарп каждого календарного года: срез ряда портфеля окна R, шкала года — `c_pokazateli.srez_goda` (одно определение)."""
    rp = pokaz.ryad_portfelya(dni, stavka, okno, bumagi)
    return {g: float(pokaz.srez_goda(rp, pd.Timestamp(g, 1, 1), pd.Timestamp(g, 12, 31))["sharpe_ew"]) for g in gody}


def stress_s6(dni, sdelki, stavka, bumagi, okna, pokaz, gody=GODY):
    """Величины S6: пять Шарпов, SS, годовые Шарпы, их наименьший, убранная бумага и число снятых сделок."""
    R = okna["R"]
    ub = luchshaya_bumaga(dni, R, bumagi, pokaz)
    dni1, k = bez_luchshih_sdelok(dni, sdelki, R)
    v = {"ss_stavka_x2": _sharpe(pokaz, dni, stavka * 2.0, R, bumagi), "ss_bez_bumagi": _sharpe(pokaz, bez_bumagi(dni, ub), stavka, R, bumagi),
         "ss_2017_2021": _sharpe(pokaz, dni, stavka, okna["2017_2021"], bumagi), "ss_bez_1pct": _sharpe(pokaz, dni1, stavka, R, bumagi),
         "ss_R2": _sharpe(pokaz, dni, stavka, okna["R2"], bumagi)}
    v["SS"] = _ili_nan(v.values())
    god = sharpe_po_godam(dni, stavka, R, bumagi, pokaz, gody)
    v.update({f"sh_{g}": x for g, x in god.items()})
    v.update({"sh_god_min": _ili_nan(god.values()), "ubrana_bumaga": ub, "ubrano_sdelok": k})
    return v


def stress_s5(rynok, rez, okna, pokaz):
    """Величины S5: доля ночного разрыва в сумме результата на R и t ночного разрыва в R1 и R2 (`c_pokazateli.nochnaya_dolya`)."""
    n = pokaz.nochnaya_dolya(rynok, rez, okna)
    return {"dolya_nochi": n["dolya"], "t_R1": n["t_R1"], "t_R2": n["t_R2"]}


def _pochemu(uslovie, tekst):
    return [] if uslovie else [tekst]


def dopusk_s6(v):
    """Допуск Д9 для S6 → (0/1, причина): SS > 1,0 и наименьший годовой Шарп > 0 (NaN — не допущен)."""
    p = (_pochemu(v["SS"] > POROG_SS, f"SS {v['SS']:.3f} не > {POROG_SS}") +
         _pochemu(v["sh_god_min"] > 0.0, f"наименьший годовой Шарп {v['sh_god_min']:.3f} не > 0"))
    return int(not p), "; ".join(p)


def dopusk_s5(v, para=None):
    """Допуск Д9 для S5 → (0/1, причина): доля ≥ 0,40; t ≥ 3 в R1 и R2; при `para` = (Шарп пары R1, R2) — Шарп варианта строго выше в обеих."""
    p = (_pochemu(v["dolya_nochi"] >= POROG_DOLYA, f"доля ночи {v['dolya_nochi']:.3f} < {POROG_DOLYA}") +
         _pochemu(v["t_R1"] >= POROG_T, f"t ночи R1 {v['t_R1']:.2f} < {POROG_T}") + _pochemu(v["t_R2"] >= POROG_T, f"t ночи R2 {v['t_R2']:.2f} < {POROG_T}"))
    p += _para_prichiny(v, para)
    return int(not p), "; ".join(p)


def _para_prichiny(v, para):
    """Правило фильтра `para_bez_polya`: Шарп варианта строго выше Шарпа пары в R1 и в R2 (`para` None — правила нет); список причин отказа."""
    if para is None:
        return []
    return (_pochemu(v["sharpe_R1"] > para[0], f"Шарп R1 {v['sharpe_R1']:.3f} не выше пары {para[0]:.3f}")
            + _pochemu(v["sharpe_R2"] > para[1], f"Шарп R2 {v['sharpe_R2']:.3f} не выше пары {para[1]:.3f}"))


def _proverit_usloviya(usl):
    for u in usl:
        if len(u) != 3 or u[0] not in STRESS_KOLONKI or u[1] not in PR.OPERACII or isinstance(u[2], bool) or not isinstance(u[2], (int, float)):
            raise OtkazStress(f"отказ: условие stress {u!r} — нужно [столбец из {list(STRESS_KOLONKI)}, > | >= | < | <=, число]")
    return [list(u) for u in usl]


def proverit_stress(usl):
    """Условия карточки `stress`: список троек `[столбец, операция, число]` (общие для обеих стратегий) или словарь `{"S5": [...], "S6": [...]}`
    (условия по стратегиям; стратегия без ключа — прежнее правило Д9). Числа — дирижёра, в коде порога нет: неизвестный столбец, операция, не
    число или неизвестная стратегия — `OtkazStress` (код 2). Возврат — тот же вид (список или словарь) в нормальной форме."""
    if isinstance(usl, dict):
        if not set(usl) <= {"S5", "S6"}:
            raise OtkazStress(f"отказ: stress по стратегиям — ключи только S5, S6, получено {sorted(usl)}")
        return {s: _proverit_usloviya(u) for s, u in usl.items()}
    return _proverit_usloviya(usl)


def usloviya_strategii(stress, s):
    """Условия `stress` для стратегии `s` (None — для неё условий нет, действует правило Д9)."""
    return stress.get(s) if isinstance(stress, dict) else stress


def stress_s5_gody(dni, stavka, okno, bumagi, pokaz, gody=GODY):
    """Круг 12 (ДОП5 раздел 6): у S5 с условиями `stress` — `sh_2015…sh_2021` и `sh_god_min` той же `sharpe_po_godam` (срез ряда R, шкала года);
    `SS` у S5 остаётся пустым."""
    god = sharpe_po_godam(dni, stavka, okno, bumagi, pokaz, gody)
    return {**{f"sh_{g}": x for g, x in god.items()}, "sh_god_min": _ili_nan(god.values())}


def stress_obshchee(rez, stavka, bumagi, okna, pokaz, s5=False):
    """Для обеих стратегий: `sharpe_R`, `ss_bez_1pct` (Шарп R без лучшего 1 % сделок), `dolya_bez_1pct` = ss_bez_1pct / sharpe_R (при
    sharpe_R ≤ 0 — NaN), `ubrano_sdelok`, `sdelok_R` (сделки с входом в R); круг 11 — то же для лучших 5 %: `ss_bez_5pct`, `dolya_bez_5pct`,
    `ubrano_sdelok_5pct` (k = max(1, round(0,05·N)): N = 140 → 7, N = 50 → 2)."""
    R = okna["R"]
    dni1, k = bez_luchshih_sdelok(rez["dni"], rez["sdelki"], R)
    dni5, k5 = bez_luchshih_sdelok(rez["dni"], rez["sdelki"], R, DOLYA_SDELOK_5)
    sh, bez, bez5 = (_sharpe(pokaz, d, stavka, R, bumagi) for d in (rez["dni"], dni1, dni5))
    v = {"sharpe_R": sh, "ss_bez_1pct": bez, "dolya_bez_1pct": bez / sh if sh > 0 else float("nan"), "ubrano_sdelok": k,
         "sdelok_R": len(sdelki_v_okne(rez["sdelki"], R)), "ss_bez_5pct": bez5,
         "dolya_bez_5pct": bez5 / sh if sh > 0 else float("nan"), "ubrano_sdelok_5pct": k5}
    if s5:  # у S5 годовые Шарпы не считались (столбцы были пусты); при `stress` — считаются (круг 12)
        v.update(stress_s5_gody(rez["dni"], stavka, R, bumagi, pokaz))
    return v


def dopusk_stress(z, usl):
    """Допуск по карточке (`stress`) → (0/1, причина): все условия верны; NaN — не верно."""
    p = []
    for kol, op, porog in usl:
        x = RE.chislo(z.get(kol))
        if math.isnan(x) or not PR.OPERACII[op](x, float(porog)):
            p.append(f"{kol} {_z(x, 3)} не {op} {porog}")
    return int(not p), "; ".join(p)


def varianty_v_reestre(kart, reestr, sha, variant):
    """Варианты карточки, чьи хэши есть в реестре с `sha` (строка может быть записана под другой карточкой — пул по хэшам, не по полю
    `kartochka`): [{nomer_v_kartochke, hash, op, stroka, para}]. Ключ `para_bez_polya` без строки пары в реестре — `OtkazStress`."""
    po_hash = {}
    for r in reestr:
        if r["sha_koda"] == sha:
            po_hash.setdefault(r["hash"], r)
    vse = []
    for v in kart["varianty"]:
        op = variant.normalizovat(v["opisanie"])
        h = variant.hash_opisaniya(op)
        vse.append({"nomer_v_kartochke": v["nomer"], "hash": h, "op": op, "stroka": po_hash.get(h), "para": v.get("para_bez_polya")})
    po_nomeru = {e["nomer_v_kartochke"]: e for e in vse}
    for e in vse:
        if e["para"] is not None and (e["para"] not in po_nomeru or po_nomeru[e["para"]]["stroka"] is None):
            raise OtkazStress(f"отказ: пары {e['para']} (para_bez_polya варианта {e['nomer_v_kartochke']}) нет в реестре с sha_koda {sha[:8]}")
    return vse


def _stroka(e, po_nomeru, rynok, dvizhok, pokaz, okna, stress=None):
    """Строка файла допуска; `stress` — условия карточки (список) или None (правило Д9 круга 9, как было)."""
    op, r = e["op"], e["stroka"]
    s5 = op["strategiya"] == "S5"
    rez = dvizhok.poschitat(rynok, op, s_poziciyami=s5)
    z = {k: "" for k in KOLONKI}
    z.update({"v": 1, "hash_originala": e["hash"], "nomer": int(r["nomer"]), "nomer_v_kartochke": e["nomer_v_kartochke"], "strategiya": op["strategiya"]})
    if s5:
        z.update(stress_s5(rynok, rez, okna, pokaz))
        z.update({"sharpe_R1": RE.chislo(r["R1_sharpe_ew"]), "sharpe_R2": RE.chislo(r["R2_sharpe_ew"])})
        para = None
        if e["para"] is not None:
            pr = po_nomeru[e["para"]]["stroka"]
            para = (RE.chislo(pr["R1_sharpe_ew"]), RE.chislo(pr["R2_sharpe_ew"]))
            z.update({"para_bez_polya": e["para"], "sharpe_pary_R1": para[0], "sharpe_pary_R2": para[1]})
        z["dopushchen_d9"], z["prichina"] = dopusk_s5(z, para)
    else:
        z.update(stress_s6(rez["dni"], rez["sdelki"], rynok["stavka"], list(rynok["bumagi"]), okna, pokaz))
        z["dopushchen_d9"], z["prichina"] = dopusk_s6(z)
    usl = usloviya_strategii(stress, op["strategiya"])
    if usl is not None:
        z.update(stress_obshchee(rez, rynok["stavka"], list(rynok["bumagi"]), okna, pokaz, s5=s5))
        z["dopushchen_d9"], z["prichina"] = dopusk_stress(z, usl)
        if s5 and para is not None:  # `para_bez_polya` действует и при `stress`: Шарп строго выше пары в R1 и в R2
            plus = _para_prichiny(z, para)
            z["dopushchen_d9"] = int(z["dopushchen_d9"] == 1 and not plus)
            z["prichina"] = "; ".join(x for x in (z["prichina"], *plus) if x)
    return z


def vyschitat(karta, papka=PR.CEL, papka_kart=PR.KARTOCHKI, sha=None, dannye=None, dvizhok=None, pokaz=None, variant=None, puti=None):
    """Строки таблицы допуска Д9 по карточке (список словарей по `KOLONKI`). Режим данных — только `razrabotka`."""
    dannye, dvizhok, pokaz, variant = PR._moduli(dannye, dvizhok, pokaz, variant)
    try:
        kart = PR.chitat_kartochku(karta, papka_kart)
    except OSError as e:
        raise OtkazStress(f"отказ: карточки {karta} нет: {e}")
    sha = sha or dannye.sha_koda()
    vse = varianty_v_reestre(kart, RE.chitat(papka), sha, variant)
    po_nomeru = {e["nomer_v_kartochke"]: e for e in vse}
    stress = proverit_stress(kart["stress"]) if kart.get("stress") is not None else None
    pul = kart.get("dopusk", []) if stress is not None else DOPUSK_D018  # карточка со `stress` — пул по её `dopusk`, иначе Д-018 п. 1
    nuzhnye = [e for e in vse if e["stroka"] is not None and float(e["op"].get("razmer", 1.0)) == 1.0 and PR.dopushchen(e["stroka"], pul)]
    if not nuzhnye:
        raise OtkazStress(f"отказ: в реестре нет строк карточки {karta} с sha_koda {sha[:8]}, размером 1 и допуском Д-018 п. 1")
    rynki, okna = {}, okna_stress(dannye.OKNA)
    return [_stroka(e, po_nomeru, PR._rynok(e["op"]["tf"], rynki, dannye, puti), dvizhok, pokaz, okna, stress) for e in nuzhnye]


def put_dopuska(karta, papka=PR.CEL):
    return Path(papka) / f"dopusk_{karta}.csv"


def _v_csv(stroka):
    return {k: RE.fmt(k, stroka.get(k), CELYE) for k in KOLONKI}


def zapisat(stroki, put):
    """Перезаписать файл допуска (производный): заголовок `KOLONKI`, числа — шесть знаков, NaN — пусто."""
    Path(put).parent.mkdir(parents=True, exist_ok=True)
    with open(put, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, KOLONKI, lineterminator="\n")
        w.writeheader()
        w.writerows(_v_csv(s) for s in stroki)


def kolonki_faila(put):
    """Столбцы заголовка файла допуска (файла нет — пусто)."""
    if not Path(put).exists():
        return []
    with open(put, encoding="utf-8", newline="") as f:
        return next(csv.reader(f), [])


MOZHNO_NE_SVERYAT = ("ss_bez_5pct", "dolya_bez_5pct", "ubrano_sdelok_5pct")  # круг 11: прежние файлы (`dopusk_C10.csv`) их не содержат


def ne_sverennye(put):
    """Столбцы из `MOZHNO_NE_SVERYAT`, которых нет в заголовке файла (файл прежнего кода: добавлены в конец — `sverit` их не сверяет).
    Отсутствие любого другого столбца `KOLONKI` — расхождение `sverit`, а не пропуск."""
    est = kolonki_faila(put)
    return [k for k in KOLONKI if k in MOZHNO_NE_SVERYAT and k not in est] if est else []


def sverit(stroki, put):
    """Расхождения пересчёта с файлом (пусто — совпало до 1e-6): нет файла, другой набор хэшей, другое поле. Сверка — по столбцам, которые есть
    и в файле, и в `KOLONKI`: файл прежнего кода без трёх столбцов 5 % (`dopusk_C10.csv`) сверяется, а не пересобирается; чего в файле нет —
    `ne_sverennye` (печатает `main`). Нет любого иного столбца `KOLONKI` (первым — `dopushchen_d9`, `prichina`) или есть лишний — расхождение."""
    if not Path(put).exists():
        return [f"файла {Path(put).name} нет"]
    kol_f = kolonki_faila(put)
    est = {r["hash_originala"]: r for r in RE.chitat_csv(put)}
    nov = {s["hash_originala"]: _v_csv(s) for s in stroki}
    plohie = [f"набор хэшей: в файле {sorted(est)}, пересчёт {sorted(nov)}"] if set(est) != set(nov) else []
    plohie += [f"столбец файла {k} неизвестен коду" for k in kol_f if k not in KOLONKI]
    plohie += [f"в файле нет столбца {k}" for k in KOLONKI if k not in kol_f and k not in MOZHNO_NE_SVERYAT]
    obshchie = [k for k in KOLONKI if k in kol_f]
    for h in sorted(set(est) & set(nov)):
        plohie += [f"{h} {k}: в файле {est[h].get(k)!r}, пересчёт {nov[h][k]!r}" for k in obshchie if not RE.ravny(est[h].get(k), nov[h][k])]
    return plohie


def _z(x, znakov=2):
    return "—" if x is None or x == "" or (isinstance(x, float) and math.isnan(x)) else f"{float(x):.{znakov}f}".replace(".", ",")


def tablica(stroki):
    """Краткая таблица для консоли."""
    t = [f"{'№':>5} {'S':<3} {'SS / доля ночи':>15} {'год мин / t R1':>15} {'t R2':>6} {'Д9':>3}  причина"]
    for s in stroki:
        s6 = s["strategiya"] == "S6"
        t.append(f"{s['nomer']:>5} {s['strategiya']:<3} {_z(s['SS'] if s6 else s['dolya_nochi']):>15} "
                 f"{_z(s['sh_god_min'] if s6 else s['t_R1']):>15} {'' if s6 else _z(s['t_R2']):>6} {s['dopushchen_d9']:>3}  {s['prichina']}")
    return "\n".join(t) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description="Стресс-допуск Д9 круга 9 (только разработка)")
    ap.add_argument("kartochka")
    ap.add_argument("--check", action="store_true", help="пересчитать и сверить с файлом (код 0/1), ничего не писать")
    ap.add_argument("--bez-zapisi", action="store_true", help="только таблица в консоль")
    ap.add_argument("--sha", help="sha_koda строк реестра (по умолчанию — текущий)")
    a = ap.parse_args(argv)
    try:
        stroki = vyschitat(a.kartochka, sha=a.sha)
    except OtkazStress as e:
        print(e, file=sys.stderr)
        return 2
    print(tablica(stroki), end="")
    put = put_dopuska(a.kartochka)
    if a.check:
        plohie, ne = sverit(stroki, put), ne_sverennye(put)
        print("\n".join(plohie) if plohie else f"{put.name}: пересчёт совпал с файлом ({len(stroki)} строк)")
        if ne:  # файл прежнего кода: сверка не молчит о том, чего не сверяла
            print(f"не сверялось (столбцов нет в файле): {', '.join(ne)}")
        return 1 if plohie else 0
    if not a.bez_zapisi:
        zapisat(stroki, put)
        print(f"записано: {put}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
