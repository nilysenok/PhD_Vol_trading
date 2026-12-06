"""Ц11ж: пересчёт открытого варианта на проверке новым кодом — ПРОСМОТР, не открытие (`C_KONTRAKT_DOP3.md`, раздел 7).

`python3 scripts/diap/luchshij_c_peresch.py <№ строки реестра>` (имя вне маски `c_*.py`: `sha_koda` не меняет). Порядок строгий, первый
отказ останавливает, до строки замка данные не читаются: (1) строка дирижёра в `cel/propuska_peresch.csv` (`v, data, nomer, sha_koda,
razreshil`: номер строки реестра, текущий `sha_koda`, непустые `data` и `razreshil`); (2) строка реестра есть, хэш её описания пересчитан и
равен записанному; (3) вариант открыт (его пара есть в `vorota.csv`); (4) в реестре есть строка этой пары с текущим `sha_koda`;
(5) в `cel/peresch.csv` нет строки (пара, `sha_koda`); (6) строка замка `<хэш>@<sha_koda[:8]>` дописана и закоммичена до чтения; (7) только
теперь `dannye.vorota(..., put_vorot=peresch.csv)` → `zagruzit("proverka")` → показатели R, V, V25; (8) строка `cel/peresch.csv`
(столбцы `vorota.csv` плюс `nomer_otkrytiya_bazy`) и папка `cel/peresch/<№>_<sha8>/` (дни, позиции, сделки, описание). Строка `peresch.csv`
закрывает замок с «@» (`c_vorota_sverka.zamki_peresch`); в N DSR не входит (тот же вариант). Отказ — `OtkazOtkrytiya` (код 2).
Читает период проверки: запускать только по разрешению дирижёра (строка в `propuska_peresch.csv`)."""
from __future__ import annotations

import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_progon as PR  # noqa: E402
import c_reestr as RE  # noqa: E402
import c_vorota as VO  # noqa: E402
import c_vorota_sverka as SV  # noqa: E402

CEL = RE.CEL
KOLONKI_PECHATI = ["v", "nomer", "sha8", "fajl", "sha256"]
OtkazOtkrytiya = VO.OtkazOtkrytiya


def put_propuskov(papka=CEL):
    return Path(papka) / "propuska_peresch.csv"


def zamok_hash(hash_, sha):
    return f"{hash_}@{sha[:8]}"


def _propusk(nomer, sha, papka):
    """Строка дирижёра для этого номера и текущего `sha_koda` с датой и разрешившим; нет — отказ (данные не читаются, замок не пишется)."""
    pp = [p for p in RE.chitat_csv(put_propuskov(papka)) if p.get("nomer") == str(nomer) and p.get("sha_koda") == sha
          and (p.get("data") or "").strip() and (p.get("razreshil") or "").strip()]
    if not pp:
        raise OtkazOtkrytiya(f"в {put_propuskov(papka).name} нет разрешения для строки {nomer} при sha_koda {sha[:8]!r} (нужны data и razreshil)")
    return pp[-1]


def _proverit(nomer, sha, papka, variant):
    """Шаги (1)–(5): (строка реестра с текущим sha, номер открытия базы). Данных не читает, замка не пишет."""
    _propusk(nomer, sha, papka)
    stroki = RE.chitat(papka)
    r0 = next((r for r in stroki if r["nomer"] == str(nomer)), None)
    if r0 is None:
        raise OtkazOtkrytiya(f"в реестре нет строки {nomer}")
    if variant.hash_opisaniya(variant.normalizovat(json.loads(r0["opisanie"]))) != r0["hash"]:
        raise OtkazOtkrytiya(f"хэш описания строки {nomer} не равен записанному ({r0['hash']})")
    para = (r0["strategiya"], r0["hash"])
    baza = [v for v in RE.chitat_csv(VO.put_vorot(papka)) if (v["strategiya"], v["hash"]) == para]
    if not baza:
        raise OtkazOtkrytiya(f"вариант {para[0]} {para[1]} не открывался: пересчёт-просмотр только для открытого, не открытие")
    r = next((x for x in reversed(stroki) if (x["strategiya"], x["hash"]) == para and x["sha_koda"] == sha), None)
    if r is None:
        raise OtkazOtkrytiya(f"в реестре нет строки пары {para[0]} {para[1]} с текущим sha_koda {sha[:8]!r}: сначала пересчёт на разработке")
    zh = zamok_hash(para[1], sha)
    if any((x["strategiya"], x["hash"]) == (para[0], zh) for x in RE.chitat_csv(SV.put_peresch(papka))):
        raise OtkazOtkrytiya(f"пара {para[0]} {para[1]} при sha_koda {sha[:8]}: уже пересчитана (peresch.csv); повтор запрещён")
    if any((z["strategiya"], z["hash"]) == (para[0], zh) for z in RE.chitat_csv(VO.put_zamka(papka))):
        raise OtkazOtkrytiya(f"пара {para[0]} {para[1]}: замок {zh} есть (пересчёт начат); повтор запрещён, решает дирижёр")
    return r, baza[0]["nomer_otkrytiya"]


def _zapisat_zamok(papka, r, zh, now):
    VO._dopisat_csv(VO.put_zamka(papka), VO.KOLONKI_ZAMKA, {"v": 1, "vremya": (now or datetime.now()).strftime("%Y-%m-%d %H:%M:%S"),
                                                            "nomer": r["nomer"], "strategiya": r["strategiya"], "hash": zh})


def _chitat_i_poschitat(papka, r, zh, op, dannye, dvizhok, pokaz, puti):
    """Шаг (7): единственное место, где читается период проверки; внутри ворот со строкой замка и `peresch.csv` как файлом результата."""
    with dannye.vorota(r["strategiya"], zh, put_zamka=VO.put_zamka(papka), put_vorot=SV.put_peresch(papka)):
        rynok = dannye.zagruzit("proverka", op["tf"], kesh=False, puti=puti)
        rez = dvizhok.poschitat(rynok, op, s_poziciyami=True)
        okna = dannye.OKNA
        pok = VO.pokaz_vorot(rez, rynok, okna, pokaz)
        diss = pokaz.pokazateli(rez["dni"], dannye.stavka("proverka", "dissertacii", puti=puti), okna["V"], rynok["bumagi"])["sharpe_ew"]
    return rynok, rez, pok, diss


def _zapisat_papku(d, rez, op, nachalo):
    """`peresch/<№>_<sha8>/`: dni.parquet, pozicii.parquet, sdelki.csv (с дня ≥ начала проверки), opisanie.json — как у открытия."""
    if not isinstance(rez.get("pozicii"), pd.DataFrame):
        raise ValueError("poschitat(s_poziciyami=True) не вернул таблицу позиций")
    d.mkdir(parents=True, exist_ok=True)
    rez["dni"][pd.to_datetime(rez["dni"]["den"]) >= nachalo].to_parquet(d / "dni.parquet", index=False)
    rez["pozicii"][pd.to_datetime(rez["pozicii"]["vremya"]) >= nachalo].to_parquet(d / "pozicii.parquet", index=False)
    sd = rez["sdelki"]
    sd[pd.to_datetime(sd["vhod"]) >= nachalo].to_csv(d / "sdelki.csv", index=False)
    (d / "opisanie.json").write_text(RE.kanon_json(op), encoding="utf-8")


def put_pechati(papka=CEL):
    return Path(papka) / "peresch_pechat.csv"


def _fajly(d):
    return sorted(p.name for p in d.iterdir() if p.is_file()) if d.is_dir() else []


def zapisat_pechat(papka, nomer, sha8):
    """Печать sha256 файлов папки `peresch/<№>_<sha8>/` в `peresch_pechat.csv` (`v, nomer, sha8, fajl, sha256`); повтор для пары — отказ."""
    d, put = Path(papka) / "peresch" / f"{nomer}_{sha8}", put_pechati(papka)
    if any((r["nomer"], r["sha8"]) == (str(nomer), sha8) for r in RE.chitat_csv(put)):
        raise OtkazOtkrytiya(f"печать папки {nomer}_{sha8} уже записана — повтор отказан")
    novyj = not put.exists() or put.stat().st_size == 0
    with open(put, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, KOLONKI_PECHATI, lineterminator="\n")
        if novyj:
            w.writeheader()
        w.writerows({"v": 1, "nomer": nomer, "sha8": sha8, "fajl": im, "sha256": SV._sha(d / im)} for im in _fajly(d))


def sverit_pechat_peresch(papka=CEL):
    """Расхождения папок `peresch/<№>_<sha8>/` с `peresch_pechat.csv`: папка без печати, файл изменён/удалён/добавлен, печать без папки."""
    plohie, zapisi = [], {}
    for r in RE.chitat_csv(put_pechati(papka)):
        zapisi.setdefault(f"{r['nomer']}_{r['sha8']}", {})[r["fajl"]] = r["sha256"]
    koren = Path(papka) / "peresch"
    papki = sorted(p.name for p in koren.iterdir() if p.is_dir()) if koren.is_dir() else []
    for im in papki:
        if im not in zapisi:
            plohie.append(f"peresch/{im}: печати файлов нет")
            continue
        est = _fajly(koren / im)
        plohie += [f"peresch/{im}: файл {f} удалён (есть в печати)" for f in sorted(set(zapisi[im]) - set(est))]
        for f in est:
            if f not in zapisi[im]:
                plohie.append(f"peresch/{im}: файл {f} добавлен после печати")
            elif SV._sha(koren / im / f) != zapisi[im][f]:
                plohie.append(f"peresch/{im}: файл {f} изменён после печати (sha256 не совпал)")
    plohie += [f"печать peresch/{im} есть, а папки нет" for im in sorted(set(zapisi) - set(papki))]
    return plohie


def peresch(nomer, papka=CEL, dannye=None, dvizhok=None, pokaz=None, variant=None, puti=None, now=None, kommit=None):
    """Просмотр открытого варианта новым кодом; возвращает словарь строки `peresch.csv` (значения как записаны). Подмены — как у `c_vorota.otkryt`."""
    if dannye is None and puti is None and Path(papka).resolve() != Path(CEL).resolve():
        raise OtkazOtkrytiya("чужой каталог cel при настоящих путях данных: замок и результат писались бы мимо проекта")
    dannye, dvizhok, pokaz, variant = PR._moduli(dannye, dvizhok, pokaz, variant)
    papka = Path(papka)
    kommit = kommit or VO.kommit_po_umolchaniyu(papka)
    sha = dannye.sha_koda()
    r, baza = _proverit(nomer, sha, papka, variant)
    op, zh = json.loads(r["opisanie"]), zamok_hash(r["hash"], sha)
    _zapisat_zamok(papka, r, zh, now)  # шаг 6: замок — до чтения
    ok, tekst = kommit([VO.put_zamka(papka)], f"lock: peresch {nomer} {r['strategiya']} {zh}")
    if not ok:
        raise OtkazOtkrytiya(f"замок записан, но не закоммичен ({tekst}); данные проверки не читались, решает дирижёр")
    rynok, rez, pok, diss = _chitat_i_poschitat(papka, r, zh, op, dannye, dvizhok, pokaz, puti)
    nomer_p = len(RE.chitat_csv(SV.put_peresch(papka))) + 1
    z = VO._stroka(nomer_p, (now or datetime.now()).strftime("%Y-%m-%d %H:%M:%S"), {**r, "hash": zh}, sha, pok, pokaz, diss,
                   rynok["klyuch"], VO._sverka_R(pok["R"], r))
    z["nomer_otkrytiya_bazy"] = baza
    d = papka / "peresch" / f"{nomer}_{sha[:8]}"
    _zapisat_papku(d, rez, op, pd.Timestamp(dannye.OKNA["V"][0]))
    zapisat_pechat(papka, nomer, sha[:8])
    VO._dopisat_csv(SV.put_peresch(papka), VO.KOLONKI_PERESCH, z)  # шаг 8
    ok, tekst = kommit([SV.put_peresch(papka), put_pechati(papka), d], f"peresch {nomer} result: {r['strategiya']} {zh}")
    if not ok:
        print(f"предупреждение: результат пересчёта {nomer_p} записан, но не закоммичен ({tekst})", file=sys.stderr)
    return {k: VO._fmt(k, z.get(k)) for k in VO.KOLONKI_PERESCH}


def main(argv=None, papka=CEL, **podmeny):
    if len(argv if argv is not None else sys.argv[1:]) != 1:
        print("использование: luchshij_c_peresch.py <№ строки реестра>", file=sys.stderr)
        return 2
    try:
        z = peresch(int((argv if argv is not None else sys.argv[1:])[0]), papka=papka, **podmeny)
    except OtkazOtkrytiya as e:
        print(str(e), file=sys.stderr)
        return 2
    print(f"пересчёт-просмотр: {z['strategiya']} {z['hash']}, база — открытие {z['nomer_otkrytiya_bazy']}, "
          f"Шарп V {z['V_sharpe_ew']}, мера V {z['V_mera']}, сверка R {z['sverka_R']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
