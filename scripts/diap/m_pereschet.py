"""M6a, замечание аналитика кода круга 2 № 2: строки реестра и таблицы валидации, посчитанные при прежних входах (55 строк
реестра — вовсе без ключа входов), пересчитываются ТЕКУЩИМ кодом во временный каталог и сверяются: 12 показателей строки круга 0
(S5 и S6 по шесть) или 6 показателей варианта круга 1–2 (допуск 1e-6), число входов и позиции частей побайтно.
Ключ входов заполняется ТОЛЬКО при совпадении; строка с прежним ключом при совпадении получает подтверждение «старый ключ →
текущий» (vyhod/m/pereschet_klyuchej.csv, m_klyuchi.py); несовпавшие остаются без ключа и без подтверждения — в отчёт первой
строкой. Круг 0 — по логике m_diagnostika.py: эталоны E1/E2 движком (M.schitat), потолки а/б/в — по записанным в описании
конфигурациям (m_granicy.itog_pozicij); позиции круга 0 не хранятся — сверяются только показатели. Реестр не пересоздаётся:
правится только пустой последний столбец. Запуск: python3 scripts/diap/m_pereschet.py [--processy 4] [--krugi 0,1,2] [--zapisat]"""
import argparse
import json
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import m_granicy as G  # noqa: E402
import m_klyuchi as KL  # noqa: E402
import m_krug as K  # noqa: E402
import m_otbor as M  # noqa: E402
import m_rezhim as R  # noqa: E402
import m_validaciya as VD  # noqa: E402
import m_vhody as V  # noqa: E402
from m_chtenie import Kesh  # noqa: E402


def maks_raznost(star, nov):
    """Наибольшая |разность| парных значений; пустое поле против числа (и наоборот) — бесконечность."""
    r = 0.0
    for a, b in zip(star, nov):
        if (a == "") != (b is None):
            return float("inf")
        r = max(r, abs(float(a) - float(b)) if a != "" else 0.0)
    return r


def chasti_sovpali(pk_staryj, pk_novyj, h, tikery):
    """Позиции всех частей варианта (первый бар и позиции) у старого и нового расчёта побайтно равны; нет старой части — нет."""
    try:
        a, b = K.prochitat_chasti(pk_staryj, h, tikery)[0], K.prochitat_chasti(pk_novyj, h, tikery)[0]
    except FileNotFoundError:
        return False
    return all(a[t][0] == b[t][0] and np.array_equal(a[t][1], b[t][1]) for t in tikery)


def stroka_podtverzhdeniya(rezhim, krug, n, s, h, staryj, tekushchij, raznost, sovpali):
    return {"rezhim": rezhim, "krug": krug, "nomer": n, "strategiya": s, "hash": h, "staryj_klyuch": staryj,
            "tekushchij_klyuch": tekushchij, "maks_raznost": f"{raznost:.3e}", "pozicii_sovpali": "да" if sovpali else "нет",
            "data": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}


def sovpalo(stroka):
    """Строка подтверждения: показатели в допуске и позиции совпали."""
    return stroka["pozicii_sovpali"] == "да" and float(stroka["maks_raznost"]) <= KL.DOPUSK


def zapolnit_klyuchi(put_reestr, po_hashu):
    """Пустой последний столбец (ключ входов) строк реестра с хэшем из po_hashu {хэш: ключ} — ключ; прежние байты не меняются.
    Возвращает число заполненных строк."""
    p = Path(put_reestr)
    stroki, n = p.read_bytes().split(b"\r\n"), 0
    for i, r in enumerate(stroki):
        pola = r.split(b",", 2)
        if r.endswith(b",") and len(pola) == 3 and pola[1].decode() in po_hashu:
            stroki[i], n = r + po_hashu[pola[1].decode()].encode(), n + 1
    tmp = p.with_suffix(".tmp")
    tmp.write_bytes(b"\r\n".join(stroki))
    tmp.replace(p)
    return n


def _stroki_kruga(rezhim, krug, put_reestr, put_val):
    if rezhim == "test":
        return [r for r in K.chitat_reestr(put_reestr) if r.get("strategiya") and r["krug"] == str(krug)]
    return [r for r in VD.chitat_tablicu(put_val) if r["krug"] == str(krug)]


def pereschitat_krug(kartochka, krug, rezhim, kesh, papka, tmp, processy, put_reestr=M.F_REESTR, put_val=VD.PUT_TABLICY,
                     stavka=None):
    """Варианты карточки, чьи строки лежат в реестре круга krug (test) или в m_validaciya.csv (validaciya), — текущим кодом в tmp.
    Возвращает строки подтверждений (в том числе несовпавшие: pozicii_sovpali «нет» или разность > 1e-6)."""
    po_hashu = {}
    for r in _stroki_kruga(rezhim, krug, put_reestr, put_val):
        po_hashu.setdefault(r["hash"], []).append(r)
    spisok = [x for x in K.spisok_variantov(K.zagruzit_kartochku(kartochka)) if x[3] in po_hashu]
    test = rezhim == "test"
    pk_star, pk = (K.papka_kruga(papka, krug), K.papka_kruga(tmp, krug)) if test else \
        (VD.papka_validacii(papka, krug), VD.papka_validacii(tmp, krug))
    vh = V.vhody(papka if kesh.papka else None, stavka, rezhim=rezhim)
    kl = V.klyuch(vh)
    K.vypolnit_zadachi(K.sostavit_zadachi(papka, pk, spisok, kesh.tikery, kl, rezhim, False), kesh, processy, kl)
    rf, celi, tmp_reestr, itog = M.stavka_klyuchevaya(stavka), M.prochitat_celi(), Path(tmp) / f"reestr_{krug}.csv", []
    for n, s, v, h in spisok:
        r = po_hashu[h][-1]
        if test:
            K.ocenit_i_zapisat(kesh, rf, celi, krug, pk, v, h, tmp_reestr, kl, vh)
            nov = next(q for q in K.chitat_reestr(tmp_reestr) if q["hash"] == h)
            raznost = maks_raznost([r[f"{s}_{k}"] for k in M.POKAZ], [float(nov[f"{s}_{k}"]) for k in M.POKAZ])
        else:
            it, _ = K.prochitat_chasti(pk, h, kesh.tikery)
            z = R.pokazateli_validacii(M.tablica_pozicij(kesh, it, dict(M.STRAT)[s], "variant"), rf)
            raznost = maks_raznost([r[k] for k in M.POKAZ], [z[k] for k in M.POKAZ])
            raznost = float("inf") if int(r["vhodov_vsego"]) != z["vhodov_vsego"] else raznost
        itog.append(stroka_podtverzhdeniya(rezhim, krug, n, s, h, r.get("klyuch_vhodov") or "", kl, raznost,
                                           chasti_sovpali(pk_star, pk, h, kesh.tikery)))
    return itog


def pereschitat_krug0(kesh, rf, celi, kl, processy, put_reestr=M.F_REESTR):
    """Круг 0 (m_diagnostika.py): [(хэш, имя, разность 12 показателей)]. Эталоны E1/E2 — M.schitat по записанному описанию
    (хэш описания должен совпасть), потолки — позиции по записанным конфигурациям (G.itog_pozicij) и M.pokazateli."""
    itog = []
    for r in (x for x in K.chitat_reestr(put_reestr) if x["krug"] == "0"):
        v = json.loads(r["opisanie"])
        star = [r[f"{s}_{k}"] for s in ("S5", "S6") for k in M.POKAZ]
        if "potolok" in v:
            fr = {s: M.tablica_pozicij(kesh, G.itog_pozicij(kesh, s, {t: list(c) for t, c in v["konfiguracii"][s].items()}),
                                       sn, "потолок") for s, sn in M.STRAT}
            z, imya, hv = M.pokazateli(fr, rf), f"потолок ({v['potolok']})", M.hash_opisaniya(v)
        else:
            z, imya, hv = M.schitat(kesh, v, rf, celi, None, processy=processy)["pokazateli"], "эталон E1/E2", \
                M.hash_opisaniya(M.normirovat(v))
        nov = [x for s in ("S5", "S6") for x in z[s]]
        itog.append((r["hash"], imya, maks_raznost(star, nov) if hv == r["hash"] else float("inf")))
    return itog


def pereschitat_vse(krugi, processy, papka=M.KESH_PO_UMOLCHANIYU, stavka=None):
    """Пересчёт во временный каталог (удаляется самим процессом): ({строки подтверждений}, [результаты круга 0], текущие ключи)."""
    tek, podtv, kruga0 = KL.tekushchie_klyuchi(papka, stavka), [], []
    with tempfile.TemporaryDirectory(prefix="m_pereschet_") as tmp:
        for krug in sorted(krugi):
            t0 = time.time()
            if krug == 0:
                kruga0 = pereschitat_krug0(Kesh(papka), M.stavka_klyuchevaya(stavka), M.prochitat_celi(), tek["test"], processy)
            else:
                for rezhim in ("test", "validaciya"):
                    kesh = Kesh(papka) if rezhim == "test" else R.kesh_validacii(papka)
                    podtv += pereschitat_krug(f"K{krug}", krug, rezhim, kesh, papka, tmp, processy, stavka=stavka)
            print(f"круг {krug}: {time.time() - t0:.0f} с", flush=True)
    return podtv, kruga0, tek


def zapisat_rezultat(podtv, kruga0, tek, put_reestr=M.F_REESTR, put_podtv=KL.PUT):
    """Подтверждения — в файл подтверждений (строки того же варианта, режима и ключей заменяются); ключ входов — в пустые поля
    реестра только у совпавших (круг 0 — по показателям). Возвращает (число заполненных строк реестра, несовпавшие строки)."""
    est = [r for r in KL.chitat_podtverzhdeniya(put_podtv) if not any(
        (r["rezhim"], r["hash"], r["staryj_klyuch"], r["tekushchij_klyuch"]) == (p["rezhim"], p["hash"], p["staryj_klyuch"],
                                                                              p["tekushchij_klyuch"]) for p in podtv)]
    KL.zapisat_podtverzhdeniya(est + podtv, put_podtv)
    po_hashu = {p["hash"]: p["tekushchij_klyuch"] for p in podtv if p["rezhim"] == "test" and p["staryj_klyuch"] == "" and sovpalo(p)}
    po_hashu.update({h: tek["test"] for h, _, raznost in kruga0 if raznost <= KL.DOPUSK})
    plohie = [p for p in podtv if not sovpalo(p)] + [x for x in kruga0 if x[2] > KL.DOPUSK]
    return zapolnit_klyuchi(put_reestr, po_hashu), plohie


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--processy", type=int, default=4)
    ap.add_argument("--krugi", default="0,1,2")
    ap.add_argument("--zapisat", action="store_true", help="записать подтверждения и заполнить ключи совпавших строк реестра")
    ap.add_argument("--kesh", default=str(M.KESH_PO_UMOLCHANIYU))
    a = ap.parse_args()
    podtv, kruga0, tek = pereschitat_vse([int(x) for x in a.krugi.split(",")], a.processy, a.kesh)
    plohie = [p for p in podtv if not sovpalo(p)] + [x for x in kruga0 if x[2] > KL.DOPUSK]
    print(f"подтверждений {len(podtv)}, круг 0: {len(kruga0)}; НЕ СОВПАЛО: {len(plohie)}")
    for p in plohie:
        print("  НЕ СОВПАЛО:", p)
    if a.zapisat:
        n, _ = zapisat_rezultat(podtv, kruga0, tek)
        print(f"записано: подтверждения {len(podtv)}, ключ заполнен в строках реестра: {n}")


if __name__ == "__main__":
    main()
