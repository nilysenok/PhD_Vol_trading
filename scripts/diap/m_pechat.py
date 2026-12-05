"""M8a, замечание 2: печать реестра попыток — файл `reestr_pechat.csv` рядом с реестром, дописывается при каждой записи строки.
Строка печати: номер строки, хэш варианта, круг, номер варианта в карточке, стратегия, SHA-256 строки реестра «в столбцах на
момент записи», SHA-256 цепочки = хэш(предыдущая цепочка + хэш строки + круг + номер). Печать не зависит от коммита git: изменённая,
удалённая, переставленная или дописанная мимо записи строка реестра расходится с печатью (m_proverka, шаг «реестр»).
Выбор для столбца ключа входов (`klyuch_vhodov`): он в печать НЕ входит. Ключ у 55 прежних строк заполнялся позже пересчётом
(M6a), а у всех строк меняется при смене кода; его целостность держит отдельная проверка: ключ действует только по подтверждению
пересчёта с хэшами показателей и позиций (m_klyuchi.py, m_proverka.sh_podtverzhdeniya). Все остальные столбцы — в печати.
Запуск (один раз, для уже записанных строк): python3 scripts/diap/m_pechat.py --postroit — сверка с `git show HEAD:реестр`."""
import argparse
import csv
import hashlib
import io
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parents[2]
F_REESTR = ROOT / "docs/plany/diap/reestr_popytok.csv"
KOLONKI = ["nomer_stroki", "hash", "krug", "nomer", "strategiya", "sha_stroki", "cepochka", "stolbcy"]
BEZ_PECHATI = "klyuch_vhodov"
_POKAZ = ("sharpe_ew", "dohodnost_pct", "ekspoziciya_pct", "sdelok_vhodov_v_god", "prosadka_pct", "dolya_pribylnyh_dnej_pct")
# Перечень столбцов реестра, по которому посчитаны строки печати, записанные до M9a (без столбца `stolbcy`): записан здесь явно
# и от KOLONKI_REESTRA не зависит — новый столбец реестра прежние хэши не меняет.
STOLBCY_M8A = ("data_vremya", "hash", "opisanie", *[f"{s}_{k}" for s in ("S5", "S6") for k in _POKAZ],
               *[f"otkl_{s}_{k}" for s in ("S5", "S6") for k in _POKAZ], "mera", "planka", "chestnyj", "krug", "strategiya")
RAZDELITEL = ";"


class PechatNeSoshlas(Exception):
    """Реестр расходится с печатью (или печати нет, а строк больше одной)."""


def put_pechati(put_reestr):
    p = Path(put_reestr)
    return p.with_name("reestr_pechat.csv") if p.name == "reestr_popytok.csv" else p.with_name(p.stem + "_pechat.csv")


def tekushchie_stolbcy():
    """Столбцы реестра сейчас, без ключа входов — перечень, который пишется в новую строку печати."""
    import m_reestr as RE
    return [k for k in RE.KOLONKI_REESTRA if k != BEZ_PECHATI]


def stolbcy_stroki(p):
    """Перечень столбцов, по которому посчитан SHA строки печати p: записанный в самой строке (`stolbcy`), у строк до M9a — STOLBCY_M8A."""
    return (p.get("stolbcy") or "").split(RAZDELITEL) if p.get("stolbcy") else list(STOLBCY_M8A)


def sha_stroki(r, stolbcy=None):
    """SHA-256 значений столбцов строки реестра по перечню stolbcy (по умолчанию — столбцы реестра сейчас, без ключа входов); по
    именам столбцов, отсутствующий столбец — пустое поле. Печать хранит перечень в строке: добавленный позже столбец реестра её не ломает."""
    return hashlib.sha256(json.dumps([r.get(k) or "" for k in (stolbcy or tekushchie_stolbcy())], ensure_ascii=False).encode()).hexdigest()


def cepochka(predydushchaya, sha, krug, nomer):
    return hashlib.sha256(f"{predydushchaya}|{sha}|{krug}|{nomer}".encode()).hexdigest()


def chitat_reestr(put):
    """Строки csv (реестр, печать) — одна функция чтения (m_reestr.chitat_reestr)."""
    import m_reestr as RE
    return RE.chitat_reestr(put)


def chitat(put):
    """Строки печати; файла нет — пусто."""
    return chitat_reestr(put) if Path(put).exists() else []


def stroka_pechati(i, r, nomer, predydushchaya, s_perechnem=True):
    """Строка печати; перечень столбцов, по которому посчитан SHA, записывается в неё (s_perechnem=False — печать прежнего формата
    без столбца `stolbcy`: SHA по STOLBCY_M8A, как у строк, записанных до M9a)."""
    stolbcy = tekushchie_stolbcy() if s_perechnem else list(STOLBCY_M8A)
    sha = sha_stroki(r, stolbcy)
    return {"nomer_stroki": i, "hash": r["hash"], "krug": r["krug"], "nomer": nomer, "strategiya": r.get("strategiya") or "",
            "sha_stroki": sha, "cepochka": cepochka(predydushchaya, sha, r["krug"], nomer), "stolbcy": RAZDELITEL.join(stolbcy)}


def nesovpadeniya(stroki, pechat):
    """Список расхождений реестра (строки csv) с печатью: число строк; по каждой строке — хэш варианта, SHA строки (по перечню
    столбцов из самой строки печати), цепочка."""
    plohie = []
    if len(stroki) != len(pechat):
        plohie.append(f"строк в реестре {len(stroki)}, в печати {len(pechat)}")
    pred = ""
    for i, (r, p) in enumerate(zip(stroki, pechat), 1):
        sha = sha_stroki(r, stolbcy_stroki(p))
        if r["hash"] != p["hash"]:
            plohie.append(f"строка {i}: хэш варианта {r['hash']} ≠ в печати {p['hash']} (удалена или переставлена строка)")
        elif sha != p["sha_stroki"]:
            plohie.append(f"строка {i} (хэш {r['hash']}): столбцы изменены после записи")
        elif cepochka(pred, p["sha_stroki"], p["krug"], p["nomer"]) != p["cepochka"] or p["nomer_stroki"] != str(i):
            plohie.append(f"строка {i}: цепочка печати не сходится")
        pred = p["cepochka"]
    return plohie


def dopisat(put_reestr, nomer=""):
    """После дописывания строки в реестр: печать дополняется строкой (номер варианта — nomer). Расхождение прежних строк с печатью
    или больше одной непечатанной строки — отказ PechatNeSoshlas (запись в реестр при испорченной печати невозможна)."""
    stroki, pp = chitat_reestr(put_reestr), put_pechati(put_reestr)
    pechat = chitat(pp)
    novyh = len(stroki) - len(pechat)
    if novyh != 1:
        raise PechatNeSoshlas(f"{Path(put_reestr).name}: непечатанных строк {novyh}, ожидалась одна; печать — m_pechat.py --postroit")
    plohie = nesovpadeniya(stroki[:-1], pechat)
    if plohie:
        raise PechatNeSoshlas(f"{Path(put_reestr).name}: реестр расходится с печатью: {'; '.join(plohie[:3])}")
    pred = pechat[-1]["cepochka"] if pechat else ""
    est = pp.exists() and pp.stat().st_size > 0
    zagolovok = pp.read_text(encoding="utf-8").splitlines()[0].split(",") if est else KOLONKI  # файл прежнего формата — в нём же
    with open(pp, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, zagolovok, extrasaction="ignore")
        if not est:
            w.writeheader()
        w.writerow(stroka_pechati(len(stroki), stroki[-1], nomer, pred, "stolbcy" in zagolovok))


def pechat_v_head(put_reestr):
    """(строки печати в коммите HEAD или None, причина): `git show HEAD:<печать>`. Нет git, файла нет в HEAD или реестр вне копии —
    (None, причина): сверка не выполнена, и это называется в выводе проверки, а не «OK»."""
    pp = put_pechati(put_reestr)
    try:
        put_v_git = pp.resolve().relative_to(ROOT)
    except ValueError:
        return None, "печать вне копии проекта"
    try:
        r = subprocess.run(["git", "show", f"HEAD:{put_v_git}"], cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    except OSError as e:
        return None, f"git не запускается ({type(e).__name__})"
    if r.returncode:
        return None, f"git show HEAD → код {r.returncode}"
    return list(csv.DictReader(io.StringIO(r.stdout, newline=""))), ""


def sverit_s_head(put_reestr, pechat):
    """Печать в коммите HEAD — начало нынешней печати (цепочка закреплена вне себя): (число сверенных строк или None, расхождения,
    причина несверенности). Пересчитанная после правки печать расходится с HEAD по SHA и цепочке строки, которая правилась."""
    head, prichina = pechat_v_head(put_reestr)
    if head is None:
        return None, [], prichina
    plohie = [f"печать строка {i}: в HEAD {k}={v!r}, сейчас {pechat[i - 1].get(k)!r}" for i, h in enumerate(head, 1)
              for k, v in h.items() if i <= len(pechat) and pechat[i - 1].get(k) != v][:5]
    if len(head) > len(pechat):
        plohie.append(f"в печати HEAD {len(head)} строк, сейчас {len(pechat)}: строки удалены")
    return len(head), plohie, ""


def nomera_po_kartochkam(stroki):
    """{(круг, хэш): номер варианта} по карточкам K<N>_varianty.json: хэш описания варианта строки реестра в карточке круга строки."""
    import m_krug as K
    po_kartochke = {}
    for r in stroki:
        n = r["krug"]
        if not r.get("strategiya") or n in po_kartochke or not (K.KARTOCHKI / f"K{n}_varianty.json").exists():
            continue
        po_kartochke[n] = {(h, s): nom for nom, s, _, h in K.spisok_variantov(K.zagruzit_kartochku(f"K{n}"))}
    return {(r["krug"], r["hash"]): po_kartochke.get(r["krug"], {}).get((r["hash"], r["strategiya"]), "")
            for r in stroki if r.get("strategiya")}


def postroit(put_reestr=F_REESTR, sverka_head=True):
    """Печать для уже записанных строк — один раз из нынешнего реестра, сверив с `git show HEAD:реестр` (все столбцы, кроме ключа
    входов, у строк HEAD прежние). Номера вариантов — из карточек. Печать уже есть — отказ."""
    pp = put_pechati(put_reestr)
    if pp.exists():
        raise PechatNeSoshlas(f"{pp.name} уже есть: печать строится один раз")
    stroki = chitat_reestr(put_reestr)
    if sverka_head:
        try:
            put_v_git = Path(put_reestr).resolve().relative_to(ROOT)
        except ValueError:  # реестр вне копии (проверка на синтетике): путь в git — имя файла
            put_v_git = Path(put_reestr).name
        r = subprocess.run(["git", "show", f"HEAD:{put_v_git}"], cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
        if r.returncode:
            raise PechatNeSoshlas(f"git show HEAD → код {r.returncode}: {r.stderr.strip()[:200]}")
        head = list(csv.DictReader(io.StringIO(r.stdout, newline="")))
        for i, h in enumerate(head):
            if i >= len(stroki) or any(stroki[i].get(k, "") != (v or "") for k, v in h.items() if k != BEZ_PECHATI):
                raise PechatNeSoshlas(f"строка {i + 2} реестра расходится с HEAD: печать не строится")
    nomera = nomera_po_kartochkam(stroki)
    pred, itog = "", []  # печать строится один раз и сразу с перечнем столбцов
    for i, r in enumerate(stroki, 1):
        p = stroka_pechati(i, r, nomera.get((r["krug"], r["hash"]), ""), pred)
        itog.append(p)
        pred = p["cepochka"]
    with open(pp, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, KOLONKI)
        w.writeheader()
        w.writerows(itog)
    return len(itog)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--postroit", action="store_true", help="построить печать один раз из нынешнего реестра")
    ap.add_argument("--reestr", default=str(F_REESTR))
    a = ap.parse_args()
    if a.postroit:
        print(f"печать построена: строк {postroit(a.reestr)}")
    else:
        plohie = nesovpadeniya(chitat_reestr(a.reestr), chitat(put_pechati(a.reestr)))
        print("OK" if not plohie else "НЕ OK: " + "; ".join(plohie))
        raise SystemExit(1 if plohie else 0)


if __name__ == "__main__":
    main()
