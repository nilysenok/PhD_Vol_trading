"""Ц7а (К2, ревизор Ц9к): сверка открытий проверки — `c.py --check` и печать файлов открытия. Данных проверки не читает: только сохранённые
`vorota/<№>/dni.parquet`, основной ряд ставки и файлы `cel/`.

(а) `vorota.csv`, `vorota_zamok.csv`, `propuska.csv`, `vorota_pechat.csv` из `git show HEAD:` — начало текущих (строки не исчезают и не
меняются; новые дописываются); (б) показатели V, V25, V26 каждого открытия пересчитаны из `dni.parquet` и ряда ставки и равны строке
`vorota.csv` до 1e-6; (в) sha256 файлов папки `vorota/<№>/` в `cel/vorota_pechat.csv` (`nomer_otkrytiya, fajl, sha256`): новые открытия
пишут печать сами, уже сделанные — один раз командой `c.py --pechat-vorot` (повтор для записанного номера — отказ)."""
from __future__ import annotations

import csv
import hashlib
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_reestr as RE  # noqa: E402

CEL = RE.CEL
KOLONKI_PECHATI = ["nomer_otkrytiya", "fajl", "sha256"]
FAJLY_GIT = ("vorota.csv", "vorota_zamok.csv", "propuska.csv", "vorota_pechat.csv")
OKNA_V = ("V", "V25", "V26")
TOCHNOST = 1e-6


class PechatUzheEst(ValueError):
    """Печать открытия уже записана (или записывать нечего): повтор отказан."""


def put_pechati(papka=CEL):
    return Path(papka) / "vorota_pechat.csv"


def _sha(put):
    h = hashlib.sha256()
    with open(put, "rb") as f:
        for kusok in iter(lambda: f.read(1 << 20), b""):
            h.update(kusok)
    return h.hexdigest()


def _fajly_papki(papka, nomer):
    d = Path(papka) / "vorota" / str(nomer)
    return sorted(p.name for p in d.iterdir() if p.is_file()) if d.is_dir() else []


def _nomera_otkrytij(papka):
    return [v["nomer_otkrytiya"] for v in RE.chitat_csv(Path(papka) / "vorota.csv")]


def _dopisat(papka, stroki):
    put = put_pechati(papka)
    novyj = not put.exists() or put.stat().st_size == 0
    with open(put, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, KOLONKI_PECHATI, lineterminator="\n")
        if novyj:
            w.writeheader()
        w.writerows(stroki)


def zapisat_pechat(papka, nomer):
    """Печать файлов папки открытия `nomer` (после записи папки). Для этого номера печать уже есть — `PechatUzheEst`; папки нет — ValueError."""
    if any(r["nomer_otkrytiya"] == str(nomer) for r in RE.chitat_csv(put_pechati(papka))):
        raise PechatUzheEst(f"для открытия {nomer} печать уже записана — повтор отказан")
    imena = _fajly_papki(papka, nomer)
    if not imena:
        raise ValueError(f"папки vorota/{nomer}/ нет или она пуста: печатать нечего")
    _dopisat(papka, [{"nomer_otkrytiya": nomer, "fajl": im, "sha256": _sha(Path(papka) / "vorota" / str(nomer) / im)} for im in imena])
    return imena


def pechat_vorot(papka=CEL):
    """Команда `c.py --pechat-vorot`: печать для открытий из `vorota.csv`, у которых её ещё нет (уже записанные не трогает). Возвращает
    номера. Записывать нечего (печать есть у всех) — `PechatUzheEst`."""
    zapisany = {r["nomer_otkrytiya"] for r in RE.chitat_csv(put_pechati(papka))}
    novye = [n for n in _nomera_otkrytij(papka) if n not in zapisany]
    if not novye:
        raise PechatUzheEst("печать уже записана для всех открытий vorota.csv — повтор отказан")
    for n in novye:
        zapisat_pechat(papka, n)
    return novye


def sverit_pechat(papka=CEL):
    """Расхождения папок открытий с `vorota_pechat.csv`: нет печати, файл изменён/удалён/добавлен, печать без открытия."""
    plohie, pechat = [], RE.chitat_csv(put_pechati(papka))
    nomera = _nomera_otkrytij(papka)
    for n in nomera:
        zapisi = {r["fajl"]: r["sha256"] for r in pechat if r["nomer_otkrytiya"] == n}
        if not zapisi:
            plohie.append(f"открытие {n}: печати файлов нет (`c.py --pechat-vorot`)")
            continue
        est = _fajly_papki(papka, n)
        for im in sorted(set(zapisi) - set(est)):
            plohie.append(f"открытие {n}: файл {im} удалён (есть в печати)")
        for im in est:
            if im not in zapisi:
                plohie.append(f"открытие {n}: файл {im} добавлен после печати")
            elif _sha(Path(papka) / "vorota" / n / im) != zapisi[im]:
                plohie.append(f"открытие {n}: файл {im} изменён после печати (sha256 не совпал)")
    for n in sorted({r["nomer_otkrytiya"] for r in pechat} - set(nomera), key=str):
        plohie.append(f"печать открытия {n} есть, а открытия в vorota.csv нет")
    return plohie


def _nachalo_iz_git(put, git_show):
    """(расхождения, сообщение): строки файла из последнего коммита — начало текущих; файла в HEAD нет или он вне проекта — сообщение."""
    try:
        otn = Path(put).resolve().relative_to(RE.ROOT.resolve()).as_posix()
    except ValueError:
        return [], f"{Path(put).name}: вне проекта, сверка пропущена"
    staroe = git_show(otn)
    if staroe is None:
        return [], f"{Path(put).name}: в последнем коммите нет, сверка пропущена"
    st = staroe.splitlines()
    nov = Path(put).read_text(encoding="utf-8").splitlines() if Path(put).exists() else []
    if len(nov) < len(st):
        return [f"{Path(put).name}: строк {len(nov)} против {len(st)} в последнем коммите (строки исчезли)"], ""
    for i, (a, b) in enumerate(zip(st, nov)):
        if a != b:
            return [f"{Path(put).name}: строка {i} изменена после коммита"], ""
    return [], f"{Path(put).name}: {len(st)} строк коммита — начало текущих (новых {len(nov) - len(st)})"


def sverit_s_git(papka=CEL, git_show=RE._git_show):
    """(расхождения, сообщения) по `FAJLY_GIT`: строки не исчезают и не меняются (удаление открытия целиком — тоже расхождение)."""
    plohie, soob = [], []
    for im in FAJLY_GIT:
        p, s = _nachalo_iz_git(Path(papka) / im, git_show)
        plohie += p
        if s:
            soob.append(s)
    return plohie, soob


def _sravnit_okno(v, w, pok, plohie, i):
    for k in RE.POKAZ9:
        if not RE.ravny(v.get(f"{w}_{k}"), RE.fmt(f"{w}_{k}", pok.get(k)), TOCHNOST):
            plohie.append(f"{i}: {w}_{k} в vorota.csv {v.get(f'{w}_{k}')!r}, пересчёт из dni.parquet {RE.fmt(f'{w}_{k}', pok.get(k))!r}")


def sverit_peresch(papka=CEL, stavka=None, pokaz=None, dannye=None, puti=None):
    """Показатели V, V25, V26, меры V и V25, `V_skos`, `V_kurtosis` каждого открытия пересчитаны из `vorota/<№>/dni.parquet` и основного ряда
    ставки (`stavka` — подмена; иначе `dannye.stavka("proverka", "osnovnoj", puti)` — файлы ставки, не бары) и сверены со строкой
    `vorota.csv` до 1e-6. Ряд диссертации не пересчитывается (нужны ворота)."""
    plohie, vorota = [], RE.chitat_csv(Path(papka) / "vorota.csv")
    if not vorota:
        return plohie
    if dannye is None:
        import c_dannye as dannye
    if pokaz is None:
        import c_pokazateli as pokaz
    stavka = dannye.stavka("proverka", "osnovnoj", puti=puti) if stavka is None else stavka
    for v in vorota:
        put, i = Path(papka) / "vorota" / v["nomer_otkrytiya"] / "dni.parquet", f"открытие {v['nomer_otkrytiya']}"
        if not put.exists():
            continue  # об этом сообщает `sverit_vorota`
        dni = pd.read_parquet(put)
        pok = {w: pokaz.pokazateli(dni, stavka, dannye.OKNA[w], sorted(dni["ticker"].unique())) for w in OKNA_V}
        for w in OKNA_V:
            _sravnit_okno(v, w, pok[w], plohie, i)
        dop = {"V_mera": pokaz.mera(v["strategiya"], pok["V"]), "V25_mera": pokaz.mera(v["strategiya"], pok["V25"]),
               "V_skos": pok["V"].get("skos"), "V_kurtosis": pok["V"].get("kurtosis")}
        for k, x in dop.items():
            if not RE.ravny(v.get(k), RE.fmt(k, x), TOCHNOST):
                plohie.append(f"{i}: {k} в vorota.csv {v.get(k)!r}, пересчёт из dni.parquet {RE.fmt(k, x)!r}")
    return plohie
