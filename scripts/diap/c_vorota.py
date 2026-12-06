"""Ц3: ворота — пропуска, замок, открытие проверки (стык 23 контракта, раздел 2.5).

`otkryt(nomer)` — порядок строгий, первый отказ останавливает: (1) строка реестра есть и хэш её описания пересчитан и равен записанному;
(2) в `propuska.csv` есть строка с этими номером, стратегией, хэшем и непустыми `data`, `proveril`; (3) `sha_koda` пропуска = текущий =
записанный в реестре; (4) пары нет ни в замке, ни в `vorota.csv`; (5) строка замка дописана; (6) только теперь `zagruzit("proverka")`
внутри `dannye.vorota(...)`; (7) показатели R (сверка со строкой реестра), V, V25, V26, Шарп V при ряде диссертации; (8) папка
`vorota/<№>/`, строка `vorota.csv`, печать файлов (`vorota_pechat.csv`). Отказ — `SystemExit(2)` с текстом «отказ: …». Режим `proverka`
вызывается только здесь. Ц7а: после (5) строка замка КОММИТИТСЯ (`lock: opening <№> <стратегия> <хэш>`; неудача — отказ до чтения), после
(8) — второй коммит результата; сверка открытий с git, пересчётом и печатью — `c_vorota_sverka.py` (`c.py --check`).
Отступление от контракта 2.5: в `vorota.csv` после последнего столбца добавлены `V_skos`, `V_kurtosis` (для DSR)."""
from __future__ import annotations

import csv
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_progon as PR  # noqa: E402
import c_reestr as RE  # noqa: E402
import c_vorota_sverka as SV  # noqa: E402

CEL = RE.CEL
OKNA_V = ("V", "V25")  # окна полного счёта; V26 — срез ряда окна V (`pokaz_vorot`, ДОП3 раздел 5, уточнение дирижёра: столбцы V26_* заполняются)
KOLONKI_ZAMKA = ["v", "vremya", "nomer", "strategiya", "hash"]
OTST = ("sharpe_ew", "dohodnost_pct", "prosadka_pct", "dolya_pribylnyh_dnej_pct")
KOLONKI = (["v", "nomer_otkrytiya", "vremya", "nomer", "strategiya", "hash", "sha_koda", "klyuch_vhodov", "sverka_R"]
           + [f"{w}_{k}" for w in (*OKNA_V, "V26") for k in RE.POKAZ9] + [f"V_otst_{k}" for k in OTST]
           + ["V_mera", "V25_mera", "V_sharpe_ew_ryad_dissertacii", "V_skos", "V_kurtosis"])
CELYE = {"v", "nomer_otkrytiya", "nomer", "sverka_R"} | {c for c in KOLONKI if c.endswith("_n_dnej") or c.endswith("_vhodov")}
KOLONKI_PERESCH = [*KOLONKI, "nomer_otkrytiya_bazy"]  # `cel/peresch.csv` (ДОП3 раздел 7): столбцы `vorota.csv` плюс номер открытия базы


class OtkazOtkrytiya(SystemExit):
    """`SystemExit` с кодом 2 и текстом «отказ: …» (str — текст)."""

    def __init__(self, tekst):
        super().__init__(2)
        self.tekst = f"отказ: {tekst}"

    def __str__(self):
        return self.tekst


def put_zamka(papka=CEL):
    return Path(papka) / "vorota_zamok.csv"


def put_vorot(papka=CEL):
    return Path(papka) / "vorota.csv"


def put_propuskov(papka=CEL):
    return Path(papka) / "propuska.csv"


def _fmt(k, x):
    return RE.fmt(k, x, CELYE)


def _dopisat_csv(put, kolonki, stroka):
    put.parent.mkdir(parents=True, exist_ok=True)
    novyj = not put.exists() or put.stat().st_size == 0
    with open(put, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, kolonki, lineterminator="\n")
        if novyj:
            w.writeheader()
        w.writerow({k: _fmt(k, stroka.get(k)) for k in kolonki})


def _zapisat_zamok(papka, r, now):
    """Строка замка (v, vremya, nomer, strategiya, hash) — до чтения данных проверки."""
    _dopisat_csv(put_zamka(papka), KOLONKI_ZAMKA, {"v": 1, "vremya": (now or datetime.now()).strftime("%Y-%m-%d %H:%M:%S"),
                                                     "nomer": r["nomer"], "strategiya": r["strategiya"], "hash": r["hash"]})


def _proverit_dopusk(nomer, papka, sha_seychas, variant):
    """Шаги (1)–(4): возвращает строку реестра; иначе OtkazOtkrytiya. Данных не читает, замка не пишет."""
    stroki = {r["nomer"]: r for r in RE.chitat(papka)}
    r = stroki.get(str(nomer))
    if r is None:
        raise OtkazOtkrytiya(f"в реестре нет строки {nomer}")
    if variant.hash_opisaniya(variant.normalizovat(json.loads(r["opisanie"]))) != r["hash"]:
        raise OtkazOtkrytiya(f"хэш описания строки {nomer} не равен записанному ({r['hash']})")
    pp = [p for p in RE.chitat_csv(put_propuskov(papka)) if p.get("nomer") == str(nomer) and p.get("strategiya") == r["strategiya"]
          and p.get("hash") == r["hash"] and (p.get("data") or "").strip() and (p.get("proveril") or "").strip()]
    if not pp:
        raise OtkazOtkrytiya(f"в {put_propuskov(papka).name} нет пропуска для строки {nomer} ({r['strategiya']} {r['hash']}) "
                             "с датой и проверившим")
    if pp[-1].get("sha_koda") != sha_seychas or r["sha_koda"] != sha_seychas:
        raise OtkazOtkrytiya(f"sha_koda не сходится: пропуск {pp[-1].get('sha_koda')!r}, реестр {r['sha_koda']!r}, сейчас {sha_seychas!r}")
    para = (r["strategiya"], r["hash"])
    for put, chto in ((put_zamka(papka), "замок есть (открытие начато)"), (put_vorot(papka), "уже открывалась")):
        if any((x["strategiya"], x["hash"]) == para for x in RE.chitat_csv(put)):
            raise OtkazOtkrytiya(f"пара {para[0]} {para[1]}: {chto}; повторное открытие запрещено, решает дирижёр")
    return r


def _L(okno):
    return ((pd.Timestamp(okno[1]) - pd.Timestamp(okno[0])).days + 1) / 365.25


def _pokaz_okon(rez, rynok, okna, pokaz, stavka=None):
    return {w: pokaz.pokazateli(rez["dni"], rynok["stavka"] if stavka is None else stavka, okna[w], rynok["bumagi"]) for w in okna}


def pokaz_vorot(rez, rynok, okna, pokaz):
    """Показатели R, V, V25 (полный счёт окна) и V26 — срез ряда окна V (ДОП3 раздел 5; один способ)."""
    pok = _pokaz_okon(rez, rynok, {w: okna[w] for w in ("R", *OKNA_V)}, pokaz)
    pok["V26"] = SV.pokazateli_v26(rez["dni"], rynok["stavka"], okna, rynok["bumagi"], pokaz)
    return pok


def _sverka_R(pok_r, r):
    return int(all(RE.ravny(r[f"R_{k}"], RE.fmt(f"R_{k}", pok_r.get(k))) for k in RE.POKAZ9))


def _stroka(nomer_otk, vremya, r, sha, pok, pokaz, rez_diss, rynok_klyuch, sverka):
    s = r["strategiya"]
    z = {"v": 1, "nomer_otkrytiya": nomer_otk, "vremya": vremya, "nomer": int(r["nomer"]), "strategiya": s, "hash": r["hash"],
         "sha_koda": sha, "klyuch_vhodov": RE.klyuch_vhodov(rynok_klyuch, sha), "sverka_R": sverka}
    for w in (*OKNA_V, "V26"):
        z.update({f"{w}_{k}": pok[w].get(k) for k in RE.POKAZ9})
    otst = pokaz.otstavaniya(s, pok["V"])
    z.update({f"V_otst_{k}": otst[k] for k in OTST})
    z.update(V_mera=pokaz.mera(s, pok["V"]), V25_mera=pokaz.mera(s, pok["V25"]), V_sharpe_ew_ryad_dissertacii=rez_diss,
             V_skos=pok["V"].get("skos"), V_kurtosis=pok["V"].get("kurtosis"))
    return z


def _zapisat_papku(papka, nomer_otk, rez, op, nachalo):
    """`vorota/<№>/`: dni.parquet, pozicii.parquet, sdelki.csv (строки с днём ≥ начала проверки), opisanie.json."""
    if not isinstance(rez.get("pozicii"), pd.DataFrame):
        raise ValueError("poschitat(s_poziciyami=True) не вернул таблицу позиций")
    d = Path(papka) / "vorota" / str(nomer_otk)
    d.mkdir(parents=True, exist_ok=True)
    rez["dni"][pd.to_datetime(rez["dni"]["den"]) >= nachalo].to_parquet(d / "dni.parquet", index=False)
    rez["pozicii"][pd.to_datetime(rez["pozicii"]["vremya"]) >= nachalo].to_parquet(d / "pozicii.parquet", index=False)
    sd = rez["sdelki"]
    sd[pd.to_datetime(sd["vhod"]) >= nachalo].to_csv(d / "sdelki.csv", index=False)
    (d / "opisanie.json").write_text(RE.kanon_json(op), encoding="utf-8")


def _kommit_git(fajly, soobshchenie):
    """(успех, текст): `git add` и коммит только этих файлов (`git commit --no-verify -q -m … -- <файлы>`: чужое в индексе не попадает)."""
    koren = RE.ROOT.resolve()
    try:
        otn = [Path(f).resolve().relative_to(koren).as_posix() for f in fajly]
    except ValueError:
        return False, "файл вне проекта"
    for kom in (["add", "--", *otn], ["commit", "--no-verify", "-q", "-m", soobshchenie, "--", *otn]):
        try:
            r = subprocess.run(["git", "-C", str(koren), *kom], capture_output=True, text=True, timeout=120)
        except (OSError, subprocess.SubprocessError) as e:
            return False, f"git не запущен: {e}"
        if r.returncode != 0:
            return False, f"git {kom[0]}: {(r.stderr or r.stdout).strip()[:200]}"
    return True, ""


def kommit_po_umolchaniyu(papka):
    """Коммит замка и результата: настоящий `cel/` проекта — `git`; подменённый каталог (тесты) следа в git не оставляет."""
    return _kommit_git if Path(papka).resolve() == Path(CEL).resolve() else (lambda fajly, soobshchenie: (True, ""))


def otkryt(nomer, papka=CEL, dannye=None, dvizhok=None, pokaz=None, variant=None, puti=None, now=None, kommit=None):
    """Открыть проверку для строки реестра `nomer`; возвращает словарь строки `vorota.csv` (значения как записаны). `kommit(файлы, текст)` →
    (успех, текст) — подмена коммита (по умолчанию `git`): замок коммитится ДО чтения данных (неудача — отказ), результат — после записи."""
    if dannye is None and puti is None and Path(papka).resolve() != Path(CEL).resolve():
        raise OtkazOtkrytiya("чужой каталог cel при настоящих путях данных: замок и результат писались бы мимо проекта "
                             "(подмена каталога допустима только вместе с подменой путей данных)")
    dannye, dvizhok, pokaz, variant = PR._moduli(dannye, dvizhok, pokaz, variant)
    papka = Path(papka)
    kommit = kommit or kommit_po_umolchaniyu(papka)
    sha = dannye.sha_koda()
    r = _proverit_dopusk(nomer, papka, sha, variant)  # шаги 1–4: данные не читаются, замок не пишется
    op = json.loads(r["opisanie"])
    _zapisat_zamok(papka, r, now)  # шаг 5
    ok, tekst = kommit([put_zamka(papka)], f"lock: opening {nomer} {r['strategiya']} {r['hash']}")
    if not ok:
        raise OtkazOtkrytiya(f"замок записан, но не закоммичен ({tekst}); данные проверки не читались, решает дирижёр")
    with dannye.vorota(r["strategiya"], r["hash"], put_zamka=put_zamka(papka), put_vorot=put_vorot(papka)):  # шаг 6
        rynok = dannye.zagruzit("proverka", op["tf"], kesh=False, puti=puti)
        rez = dvizhok.poschitat(rynok, op, s_poziciyami=True)
        okna = dannye.OKNA
        pok = pokaz_vorot(rez, rynok, okna, pokaz)  # шаг 7
        diss = pokaz.pokazateli(rez["dni"], dannye.stavka("proverka", "dissertacii", puti=puti), okna["V"], rynok["bumagi"])["sharpe_ew"]
    nomer_otk = len(RE.chitat_csv(put_vorot(papka))) + 1
    z = _stroka(nomer_otk, (now or datetime.now()).strftime("%Y-%m-%d %H:%M:%S"), r, sha, pok, pokaz, diss,
                rynok["klyuch"], _sverka_R(pok["R"], r))
    _zapisat_papku(papka, nomer_otk, rez, op, pd.Timestamp(okna["V"][0]))  # шаг 8
    _dopisat_csv(put_vorot(papka), KOLONKI, z)
    SV.zapisat_pechat(papka, nomer_otk)  # sha256 файлов папки (К2)
    ok, tekst = kommit(put_vorota_fajly(papka, nomer_otk), f"opening {nomer} result: {r['strategiya']} {r['hash']}")
    if not ok:  # результат уже записан и пересчитывается `--check`; не коммитится — предупреждение, не отказ
        print(f"предупреждение: результат открытия {nomer_otk} записан, но не закоммичен ({tekst})", file=sys.stderr)
    return {k: _fmt(k, z.get(k)) for k in KOLONKI}


def put_vorota_fajly(papka, nomer_otk):
    """Файлы результата открытия для коммита: `vorota.csv`, папка `vorota/<№>/`, `vorota_pechat.csv`."""
    return [put_vorot(papka), Path(papka) / "vorota" / str(nomer_otk), SV.put_pechati(papka)]


def sverit_vorota(papka=CEL):
    """Согласованность `vorota.csv` с замком, пропусками и реестром: список расхождений (пусто — цело). Данных не читает."""
    plohie = []
    zamok = [(z["strategiya"], z["hash"], z["nomer"]) for z in RE.chitat_csv(put_zamka(papka))]
    vorota = RE.chitat_csv(put_vorot(papka))
    reestr = {r["nomer"]: r for r in RE.chitat(papka)}
    propuska = RE.chitat_csv(put_propuskov(papka))
    parz = [(s, h) for s, h, _ in zamok]
    for para in sorted({p for p in parz if parz.count(p) > 1}):
        plohie.append(f"замок: пара {para[0]} {para[1]} записана больше одного раза")
    paryv = [(v["strategiya"], v["hash"]) for v in vorota]
    for para in sorted({p for p in paryv if paryv.count(p) > 1}):
        plohie.append(f"vorota.csv: пара {para[0]} {para[1]} открыта больше одного раза")
    for v in vorota:
        i = f"открытие {v['nomer_otkrytiya']} (строка реестра {v['nomer']})"
        if (v["strategiya"], v["hash"], v["nomer"]) not in zamok:
            plohie.append(f"{i}: в замке нет строки (замок пишется до чтения данных)")
        r = reestr.get(v["nomer"])
        if r is None or (r["strategiya"], r["hash"]) != (v["strategiya"], v["hash"]) or r["sha_koda"] != v["sha_koda"]:
            plohie.append(f"{i}: реестр не подтверждает стратегию, хэш и sha_koda")
        pp = [p for p in propuska if p.get("nomer") == v["nomer"] and p.get("strategiya") == v["strategiya"] and p.get("hash") == v["hash"]
              and (p.get("data") or "").strip() and (p.get("proveril") or "").strip() and p.get("sha_koda") == v["sha_koda"]]
        if not pp:
            plohie.append(f"{i}: нет пропуска с датой, проверившим и тем же sha_koda")
        if v.get("sverka_R") != "1":
            plohie.append(f"{i}: sverka_R = {v.get('sverka_R')!r} — показатели R открытия не равны строке реестра")
        if not (Path(papka) / "vorota" / v["nomer_otkrytiya"] / "dni.parquet").exists():
            plohie.append(f"{i}: нет папки vorota/{v['nomer_otkrytiya']}/ с днями")
    otkr = {(v["strategiya"], v["hash"]) for v in vorota}
    ustoj = [(u["strategiya"], u["hash"]) for u in RE.chitat_csv(Path(papka) / "ustoj_prosmotry.csv")]  # замок соседей `--ustoj` (Ц7а)
    for para in sorted(set(ustoj) - set(parz)):
        plohie.append(f"ustoj_prosmotry.csv: сосед {para[0]} {para[1]} без строки замка (замок пишется до чтения данных)")
    for s, h, n in zamok:
        if "@" not in h and (s, h) not in otkr and (s, h) not in set(ustoj):  # замки с «@» — пересчёт-просмотр, закрывает `peresch.csv`
            plohie.append(f"замок без результата: строка {n} ({s} {h}) — открытие упало после замка, решает дирижёр")
    return plohie + SV.zamki_peresch(papka)[0]
