"""Ц3: реестр попыток этапа «Ц» (только дополнение) и его печать — цепочка хэшей (устройство — `m_pechat.py`, `m_reestr.py`).

Файлы лежат в `docs/plany/diap/cel/` (в тестах — во временном каталоге): `reestr.csv` и `reestr_pechat.csv`.
Строка печати: `v, nomer, hash, sha_stroki, cepochka`; `sha_stroki` — sha256 всех столбцов строки реестра (в том числе
`klyuch_vhodov`: у строк Ц ключ входов пишется вместе со строкой и потом не меняется), `cepochka` =
sha256(прежняя | sha_stroki | nomer). Правка, удаление или перестановка старой строки расходится с печатью; дописывание в реестр
при расходящейся печати отказано. Попытка = разная пара (strategiya, hash); строка с уже виденной парой получает `povtor_stroki`.
Отступление от контракта 2.5: после `klyuch_vhodov` добавлены `R_skos`, `R_kurtosis` (нужны для DSR; в девяти столбцах окна их нет)."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import subprocess
from datetime import datetime
from numbers import Integral, Real
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CEL = ROOT / "docs/plany/diap/cel"
F_CELI = ROOT / "docs/plany/diap/celi_chestnyj.csv"
POKAZ9 = ("sharpe_ew", "sharpe_ew_252", "dohodnost_pct", "prosadka_pct", "dolya_pribylnyh_dnej_pct", "ekspoziciya_pct",
          "sdelok_vhodov_v_god", "n_dnej", "vhodov")
KOLONKI = (["v", "nomer", "vremya", "krug", "kartochka", "nomer_v_kartochke", "strategiya", "hash", "opisanie"]
           + [f"{w}_{k}" for w in ("R", "R1", "R2") for k in POKAZ9]
           + ["R_mera", "pustoj", "dopushchen", "povtor_stroki", "sha_koda", "klyuch_vhodov", "R_skos", "R_kurtosis"])
KOLONKI_PECHATI = ["v", "nomer", "hash", "sha_stroki", "cepochka"]
# столбцы-целые: остальные числа пишутся с шестью знаками
CELYE = {"v", "nomer", "krug", "nomer_v_kartochke", "pustoj", "dopushchen", "povtor_stroki"} | {
    c for c in KOLONKI if c.endswith("_n_dnej") or (c.endswith("_vhodov") and c != "klyuch_vhodov")}


class PechatNeSoshlas(Exception):
    """Реестр расходится с печатью (или печати нет, а строки есть): дописывать нельзя."""


def put_reestra(papka=CEL):
    return Path(papka) / "reestr.csv"


def put_pechati(papka=CEL):
    return Path(papka) / "reestr_pechat.csv"


def fmt(kolonka, x, celye=None):
    """Значение для csv: строка — как есть; целые столбцы (`celye`, по умолчанию — реестра) — целое; остальные числа — шесть знаков;
    NaN и None — пусто."""
    if x is None:
        return ""
    if isinstance(x, str):
        return x
    if isinstance(x, bool):
        return str(int(x))
    if isinstance(x, Real) and not math.isfinite(float(x)):
        return ""
    if kolonka in (CELYE if celye is None else celye) or isinstance(x, Integral):
        return str(int(x))
    s = f"{float(x):.6f}"
    return "0.000000" if s == "-0.000000" else s


def chislo(s):
    """Число из поля csv; пусто и нечисло — NaN."""
    try:
        return float(s)
    except (TypeError, ValueError):
        return float("nan")


def ravny(a, b, dopusk=1e-6):
    """Два поля csv равны до `dopusk`: оба пусты — равны; одно пусто — нет; нечисловые — по тексту."""
    x, y = chislo(a), chislo(b)
    if math.isnan(x) or math.isnan(y):
        return math.isnan(x) and math.isnan(y) and (a or "") == (b or "")
    return abs(x - y) <= dopusk + 1e-9


def kanon_json(op):
    return json.dumps(op, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def klyuch_vhodov(klyuch_rynka, sha_koda, f_celi=F_CELI):
    """Контракт, раздел 6: sha256(`rynok["klyuch"]` + `sha_koda()` + sha256 `celi_chestnyj.csv`)."""
    sha_celej = hashlib.sha256(Path(f_celi).read_bytes()).hexdigest()
    return hashlib.sha256((str(klyuch_rynka) + str(sha_koda) + sha_celej).encode()).hexdigest()


def chitat_csv(put):
    """Строки csv (список словарей, значения — строки); файла нет — пусто."""
    if not Path(put).exists():
        return []
    with open(put, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def chitat(papka=CEL):
    return chitat_csv(put_reestra(papka))


def sha_stroki(r):
    return hashlib.sha256(json.dumps([r.get(k) or "" for k in KOLONKI], ensure_ascii=False).encode()).hexdigest()


def cepochka(predydushchaya, sha, nomer):
    return hashlib.sha256(f"{predydushchaya}|{sha}|{nomer}".encode()).hexdigest()


def proverit_pechat(papka=CEL):
    """Список расхождений реестра с печатью (пусто — цело): число строк; по строке — номер, хэш, sha, цепочка."""
    stroki, pechat = chitat(papka), chitat_csv(put_pechati(papka))
    plohie = []
    if len(stroki) != len(pechat):
        plohie.append(f"строк в реестре {len(stroki)}, в печати {len(pechat)}")
    pred = ""
    for i, (r, p) in enumerate(zip(stroki, pechat), 1):
        if r.get("nomer") != str(i) or p.get("nomer") != str(i):
            plohie.append(f"строка {i}: номер {r.get('nomer')!r} в реестре, {p.get('nomer')!r} в печати")
        elif r.get("hash") != p.get("hash"):
            plohie.append(f"строка {i}: хэш {r.get('hash')} ≠ в печати {p.get('hash')} (удалена или переставлена)")
        elif sha_stroki(r) != p.get("sha_stroki"):
            plohie.append(f"строка {i} (хэш {r.get('hash')}): столбцы изменены после записи")
        elif cepochka(pred, p["sha_stroki"], i) != p.get("cepochka"):
            plohie.append(f"строка {i}: цепочка печати не сходится")
        pred = p.get("cepochka", "")
    return plohie


def _git_show(otnositelnyj):
    """Текст файла из последнего коммита (`git show HEAD:путь`); нет файла в HEAD, нет git или репозитория — None."""
    try:
        r = subprocess.run(["git", "-C", str(ROOT), "show", "HEAD:" + otnositelnyj], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout if r.returncode == 0 else None


def sverit_s_git(papka=CEL, git_show=_git_show):
    """(расхождения, сообщение): прежние строки `reestr_pechat.csv` из последнего коммита обязаны быть началом текущих — срезанный хвост,
    правка и перестановка выдают себя (цепочка печати сама по себе пересчитывается целиком и этого не видит). Нет файла в HEAD, нет
    git или каталог вне проекта — сообщение, не ошибка. `git_show(относительный путь)` — подмена для тестов."""
    put = put_pechati(papka)
    try:
        otn = Path(put).resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return [], "печать вне проекта: сверка с git пропущена"
    staroe = git_show(otn)
    if staroe is None:
        return [], "в последнем коммите печати нет: сверка с git пропущена"
    st = staroe.splitlines()
    nov = Path(put).read_text(encoding="utf-8").splitlines() if Path(put).exists() else []
    if len(nov) < len(st):
        return [f"печать короче, чем в последнем коммите: {len(nov)} строк против {len(st)} (срезан хвост)"], ""
    for i, (a, b) in enumerate(zip(st, nov)):
        if a != b:
            return [f"строка {i} печати расходится с последним коммитом (изменена или переставлена)"], ""
    return [], f"прежние {len(st)} строк печати из последнего коммита — начало текущих (новых: {len(nov) - len(st)})"


def chitat_prosmotry(papka=CEL):
    """Просмотры разработки вне реестра: число строк (без заголовка) всех `prosmotry_*.csv` — {"S5", "S6", "prochie"}; стратегия — по
    окончанию имени файла (`…_S5.csv`)."""
    itog = {"S5": 0, "S6": 0, "prochie": 0}
    for f in sorted(Path(papka).glob("prosmotry_*.csv")):
        k = next((s for s in ("S5", "S6") if f.stem.endswith("_" + s)), "prochie")
        itog[k] += len(chitat_csv(f))
    return itog


def popytki(stroki, strategiya):
    """Число разных хэшей стратегии в строках реестра (повтор попыткой не считается)."""
    return len({r["hash"] for r in stroki if r.get("strategiya") == strategiya})


def dopisat(stroka, papka=CEL):
    """Дописать строку в реестр и печать; возвращает номер строки. Номер, `v`, `povtor_stroki` ставит функция; `vremya` — если не задано.
    Печать расходится с реестром — отказ PechatNeSoshlas до записи."""
    papka = Path(papka)
    papka.mkdir(parents=True, exist_ok=True)
    plohie = proverit_pechat(papka)
    if plohie:
        raise PechatNeSoshlas("реестр расходится с печатью, запись отказана: " + "; ".join(plohie[:3]))
    if not stroka.get("strategiya") or not stroka.get("hash"):
        raise ValueError("в строке реестра нужны strategiya и hash")
    neizv = set(stroka) - set(KOLONKI)
    if neizv:
        raise ValueError(f"столбцов нет в реестре: {sorted(neizv)}")
    stroki = chitat(papka)
    if stroki and list(stroki[0]) != KOLONKI:
        raise ValueError("заголовок reestr.csv не равен KOLONKI: файл другого формата, запись отказана")
    nomer = len(stroki) + 1
    r = {k: fmt(k, stroka.get(k)) for k in KOLONKI}
    r["v"], r["nomer"] = "1", str(nomer)
    r["vremya"] = r["vremya"] or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    r["povtor_stroki"] = next((x["nomer"] for x in stroki if x["strategiya"] == r["strategiya"] and x["hash"] == r["hash"]), "")
    pr, pp = put_reestra(papka), put_pechati(papka)
    pechat = chitat_csv(pp)
    pred = pechat[-1]["cepochka"] if pechat else ""
    sha = sha_stroki(r)
    for put, kolonki, znach in ((pr, KOLONKI, r),
                                (pp, KOLONKI_PECHATI, {"v": "1", "nomer": str(nomer), "hash": r["hash"], "sha_stroki": sha,
                                                       "cepochka": cepochka(pred, sha, nomer)})):
        novyj = not put.exists() or put.stat().st_size == 0
        with open(put, "a", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, kolonki, lineterminator="\n")
            if novyj:
                w.writeheader()
            w.writerow(znach)
    return nomer
