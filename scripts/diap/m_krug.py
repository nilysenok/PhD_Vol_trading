"""M2/M3: круг честного отбора по карточке — прогон всех вариантов на стратегию, реестр попыток и таблицы круга.
Запуск: python3 scripts/diap/m_krug.py --kartochka K1 --krug 1 [--processy 4] [--nomera 01,02] [--strategiya S5|S6]
  --period test (по умолчанию) | validaciya (годы до теста 2018–2021, m_validaciya.py; в реестр не пишет)
  --stavka файл (ставка, по умолчанию stavka_klyuchevaya.csv), --pereschitat (явный пересчёт при смене входов)
Вспомогательно: --uzkaya (число конфигураций узкой сетки), --sverka-e1 (вариант 01 против E1 из tables/m_etalony.csv),
--zapolnit-klyuch-e1 (после сверки: ключ входов в строки варианта 01 круга 1).
Готовность варианта — хэш описания И ключ входов (m_vhody.py, Д5): смена ставки, целей, манифеста кэша или кода при уже
посчитанном варианте — отказ с названием изменившегося входа. Вариант, уже стоящий в реестре в другом круге, не пересчитывается
и второй попытки не даёт. Позиции частей (по бумаге) — vyhod/m/krug<N>/chast/<хэш>_<бумага>.npz.
Статистики окон считаются один раз на (стратегия, бумага, окно, комиссия) и переиспользуются вариантами одной бумаги."""
import argparse
import csv
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import l7_ocenka as O  # noqa: E402
import m_klyuchi as KL  # noqa: E402
import m_krug_tablicy as T  # noqa: E402
import m_obshchij as OB  # noqa: E402
import m_otbor as M  # noqa: E402
import m_reestr as RE  # noqa: E402
import m_rezhim as R  # noqa: E402
import m_vhody as V  # noqa: E402
from m_chtenie import Kesh  # noqa: E402

KARTOCHKI = M.ROOT / "docs/plany/diap/kartochki"
ETALON = T.TABL / "m_etalony.csv"
_K = {}


def zagruzit_kartochku(kartochka):
    return json.loads((KARTOCHKI / f"{kartochka}_varianty.json").read_text(encoding="utf-8"))


def opisanie(kart, nomer, s):
    """Нормализованное описание варианта nomer для стратегии s: поля карточки + узкая сетка (условие на поля) + strategiya."""
    zap = kart["varianty"][nomer]
    v = dict(zap["pole"], strategiya=s)
    if zap.get("uzkaya"):
        v["setka_uslovie"] = kart[f"uzkaya_{s}"]
    return M.normirovat(v)


def spisok_variantov(kart, nomera=None, strategii=("S5", "S6")):
    """[(номер, стратегия, описание, хэш)] в порядке номеров; вариант, не заданный для стратегии (поле strategii), пропускается."""
    return [(n, s, v, M.hash_opisaniya(v)) for n in sorted(kart["varianty"]) if not nomera or n in nomera
            for s in strategii if s in kart["varianty"][n].get("strategii", ("S5", "S6")) for v in [opisanie(kart, n, s)]]


def chislo_uzkoj(kesh, kart):
    """{S5: число, S6: число} конфигураций узкой сетки по условию на поля (карточка K1, толкование 3)."""
    return {s: int(kesh.maska_setki(s, kart[f"uzkaya_{s}"]).sum()) for s in ("S5", "S6")}


def papka_kruga(papka_kesha, krug):
    p = Path(papka_kesha) / f"krug{krug}"
    (p / "chast").mkdir(parents=True, exist_ok=True)
    (p / "dop").mkdir(parents=True, exist_ok=True)
    return p


def _put_chasti(pk, h, t):
    return pk / "chast" / f"{h}_{t}.npz"


def zapisat_chast(pk, h, t, i0, pos, karta_bumagi, klyuch=""):
    """Позиции бумаги варианта (с номером первого бара), карта выбора и ключ входов; запись через временный файл."""
    tmp = _put_chasti(pk, h, t).with_suffix(".tmp.npz")
    np.savez(tmp, i0=np.int64(i0), pos=np.asarray(pos, dtype=np.int8), karta=np.array(json.dumps(karta_bumagi)),
             klyuch=np.array(klyuch))
    tmp.replace(_put_chasti(pk, h, t))


def klyuch_chasti(pk, h, t):
    """Ключ входов, при котором посчитана часть; "" — часть записана до правила Д5 (ключа нет)."""
    z = np.load(_put_chasti(pk, h, t))
    return str(z["klyuch"]) if "klyuch" in z.files else ""


def prochitat_chasti(pk, h, tikery):
    """(итог {бумага: (i0, позиции)}, карта [(стратегия, бумага, дата, конфигурации)]) варианта; нет части — FileNotFoundError."""
    itog, karta = {}, []
    for t in tikery:
        z = np.load(_put_chasti(pk, h, t))
        itog[t] = (int(z["i0"]), z["pos"])
        karta += [tuple(x) for x in json.loads(str(z["karta"]))]
    return itog, karta


def _gotova(pk, h, tikery, klyuch, pereschitat):
    """Все части есть и посчитаны при этих входах (часть без ключа — до Д5, принимается). Часть с другим ключом — отказ
    OtkazVhodov; с явным --pereschitat — False (пересчёт)."""
    if not all(_put_chasti(pk, h, t).exists() for t in tikery):
        return False
    chuzhie = [t for t in tikery if klyuch and klyuch_chasti(pk, h, t) not in ("", klyuch)]
    if chuzhie and not pereschitat:
        raise V.OtkazVhodov(f"вариант {h}: части {chuzhie[:3]} посчитаны при других входах (ключ входов не {klyuch}); "
                            "пересчёт — только явным ключом --pereschitat")
    return not chuzhie


def vypolnit_zadachu(kesh, pk, s, tikery, varianty, emkost, klyuch="", rezhim=None, pereschitat=False):
    """Варианты (список (хэш, описание)) одной стратегии по бумагам tikery; Statistiki общая; готовые части (при тех же входах)
    не пересчитываются. rezhim — даты переотбора (None — обычный режим)."""
    S = M.Statistiki(emkost)
    kluch = lambda x: (x[1]["okno"], x[1]["pereotbor"], x[1]["komissiya_otbora"])  # noqa: E731  варианты одной группы подряд
    for h, v in sorted(varianty, key=kluch):
        if _gotova(pk, h, tikery, klyuch, pereschitat):
            continue
        karta = []
        itog = M.pozicii_strategii(kesh, s, v, S, tikery=tikery, karta=karta, rezhim=rezhim)
        for t in tikery:
            zapisat_chast(pk, h, t, itog[t][0], itog[t][1], [x for x in karta if x[1] == t], klyuch)


def kesh_rezhima(papka, rezhim):
    """Кэш из папки; в режиме validaciya — обрезанный по 31.12.2021 (R.kesh_validacii)."""
    return R.kesh_validacii(papka) if rezhim == "validaciya" else Kesh(papka)


def _rabotnik(z):
    papka, pk, s, t, varianty, klyuch, rezhim, pereschitat = z
    if (papka, rezhim) not in _K:
        _K[(papka, rezhim)] = kesh_rezhima(papka, rezhim)
    kesh = _K[(papka, rezhim)]
    vypolnit_zadachu(kesh, Path(pk), s, kesh.tikery if t is None else [t], varianty, 90 if t is None else 8, klyuch,
                     R.REZHIMY[rezhim], pereschitat)
    return s, t, len(varianty)


def vse_bumagi(v):
    """Вариант считается одной задачей по всем бумагам: общие параметры (одни на все бумаги), состав по среднему сетки
    (медиана по бумагам) и «общий уровень блока» (одна точка на все бумаги)."""
    return v["ob_ekt"] == "obshchie" or v["sostav"] == "po_srednemu_setki_okna" or OB.obshchij(v)


def vypolnit_zadachi(zad, kesh, processy, kl, pereschitat=False, t0=None):
    """Задачи sostavit_zadachi (режим — в самой задаче, z[6]): в этом процессе при processy ≤ 0 или кэше из памяти, иначе пулом
    процессов (spawn, кэш из папки). Один путь для обычного режима и режима валидации (m_validaciya.py)."""
    t0 = t0 or time.time()
    if processy <= 0 or not kesh.papka:
        for z in zad:
            vypolnit_zadachu(kesh, Path(z[1]), z[2], kesh.tikery if z[3] is None else [z[3]], z[4], 8 if z[3] else 90, kl,
                             R.REZHIMY[z[6]], pereschitat)
        return
    with mp.get_context("spawn").Pool(processy) as p:
        for s, t, n in p.imap_unordered(_rabotnik, zad):
            print(f"  {s} {t or 'общие'}: {n} вариантов, {time.time() - t0:.0f} с", flush=True)


def sostavit_zadachi(papka, pk, k_schetu, tikery=None, klyuch="", rezhim="test", pereschitat=False):
    """Задачи по (стратегия, бумага) для вариантов по бумаге и (стратегия, все бумаги) для общих параметров и состава по
    среднему сетки; S6 первой. tikery — бумаги кэша (по умолчанию из папки)."""
    zad, tikery = [], tikery or Kesh(papka).tikery
    for s in ("S6", "S5"):
        po_s = [(h, v) for (_, s2, v, h) in k_schetu if s2 == s]
        obsh = [x for x in po_s if vse_bumagi(x[1])]
        dop = (str(papka), str(pk))
        if obsh:
            zad.append((*dop, s, None, obsh, klyuch, rezhim, pereschitat))
        rest = [x for x in po_s if not vse_bumagi(x[1])]
        if rest:
            zad += [(*dop, s, t, rest, klyuch, rezhim, pereschitat) for t in tikery]
    return zad


def chitat_reestr(put=M.F_REESTR):
    with open(put, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _put_dop(pk, h):
    return pk / "dop" / f"{h}.json"


def chitat_dop(pk, h, krug_zapisi=None):
    """Малый файл итогов варианта: в папке круга pk, иначе в папке круга строки реестра; нет — None."""
    for p in [_put_dop(pk, h)] + ([_put_dop(pk.parent / f"krug{krug_zapisi}", h)] if krug_zapisi else []):
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    return None


def ocenit_i_zapisat(kesh, rf, celi, krug, pk, v, h, put_reestr, klyuch="", vhody=None, nomer=""):
    """Позиции частей → показатели периода печати → мера стратегии → строка реестра и малый файл итогов варианта (с ключом
    и входами, при которых он посчитан); nomer — номер варианта в карточке (в печать реестра)."""
    s = v["strategiya"]
    RE.razreshit_zapis(RE.rezhim_kesha(kesh), put_reestr)  # режим выводится из кэша; отказ до расчёта, а не после него
    itog, _ = prochitat_chasti(pk, h, kesh.tikery)
    row = O.ocenit(M.tablica_pozicij(kesh, itog, dict(M.STRAT)[s], "variant"), rf, s, O.P1_END)[2]
    z = [float(row[k]) for k in M.POKAZ]
    otkl, m, planka = M.mera_strategii(z, celi[s])
    # режим выводится из кэша (обрезан по 31.12.2021 — validaciya): запись в реестр отказывается и на уровне функции записи
    RE.zapisat_reestr(v, {s: z}, otkl, m, planka, krug, put_reestr, klyuch, rezhim=RE.rezhim_kesha(kesh), nomer=nomer)
    _put_dop(pk, h).write_text(json.dumps({"bumag_bez_pozicij": int(row["bumag_bez_pozicij"]),
                                           "vhodov_vsego": int(row["sdelok_vhodov"]), "klyuch_vhodov": klyuch,
                                           "vhody": vhody or {}}), encoding="utf-8")
    return m, planka


def vybrat_k_schetu(spisok, reestr, pk, vh, pereschitat=False):
    """Варианты к счёту: нет строки реестра ни в одном круге (или явный --pereschitat, когда ни один ключ строк не действует).
    Вариант готов, если ключ одной из его строк действует: равен текущему или подтверждён пересчётом (m_klyuchi — то же
    определение, что у m_proverka.py и режима валидации). Нет действующего ключа (в том числе пустой) — отказ OtkazVhodov с
    именами изменившихся входов. Недостающие файлы готового варианта восстанавливает m_vosstanov.py, строку не добавляя."""
    kl, po_hashu = V.klyuch(vh), {}  # vh — входы режима test (m_vhody.vhody(..., rezhim="test"))
    tek, podtv = {"test": kl}, KL.chitat_podtverzhdeniya(KL.put_podtverzhdenij(pk))
    for r in reestr:
        if r.get("strategiya"):
            po_hashu.setdefault(r["hash"], []).append(r)
    k_schetu = []
    for x in spisok:
        n, s, _, h = x
        rows = po_hashu.get(h, [])
        if not rows:
            k_schetu.append(x)
        elif KL.gotov_po_klyuchu("test", h, [r.get("klyuch_vhodov") or "" for r in rows], tek, podtv):
            continue
        elif pereschitat:
            k_schetu.append(x)
        else:
            r = ([r for r in rows if r.get("klyuch_vhodov")] or rows)[-1]
            dop = chitat_dop(pk, h, r["krug"]) or {}
            V.proverit(dop.get("vhody") or {"(входы прежнего расчёта не записаны)": ""}, vh, f"вариант {n} {s} ({h}, круг {r['krug']})")
            raise V.OtkazVhodov(f"вариант {n} {s} ({h}, круг {r['krug']}): ключ входов строки не действует (нет совпадения с "
                                f"текущим {kl} и нет подтверждения пересчётом)")
    return k_schetu


def vosstanovit_chasti(spisok, k_schetu, reestr, kesh, papka, rf, kl, vh, processy):
    """Готовые варианты (не к счёту), у которых недостаёт частей или файла итогов, — пересчёт во временный каталог, сверка со
    строкой реестра и копирование недостающего; строки реестра не добавляются (m_vosstanov.py). Возвращает число вариантов."""
    import m_vosstanov as VO
    k_schetu_h, po_hashu = {x[3] for x in k_schetu}, {}
    for r in reestr:
        if r.get("strategiya"):
            po_hashu.setdefault(r["hash"], []).append(r)
    spisok_gotovyh = [x for x in spisok if x[3] not in k_schetu_h]
    nuzhny = VO.k_vosstanovleniyu(spisok_gotovyh, po_hashu, "test", papka, kesh.tikery)
    for x, row, pk_v in nuzhny:
        chastej = VO.vosstanovit(kesh, papka, rf, x, row, pk_v, "test", kl, vh, processy)
        print(f"  {x[0]} {x[1]}: восстановлено частей {chastej}, строка реестра та же", flush=True)
    return len(nuzhny)


def tablica_variantov(*a, **k):
    import m_tablicy2 as T2
    return T2.tablica_variantov(*a, **k)


def tablicy_kruga(*a, **k):
    import m_tablicy2 as T2
    return T2.tablicy_kruga(*a, **k)


def zapustit_krug(kartochka, krug, processy, papka=M.KESH_PO_UMOLCHANIYU, nomera=None, strategii=("S5", "S6"),
                  put_reestr=M.F_REESTR, stavka=None, kesh=None, tabl=T.TABL, pereschitat=False):
    """kesh задан (тесты) или processy ≤ 0 — задачи в этом процессе; иначе пул процессов (spawn) с кэшем из папки."""
    kart = zagruzit_kartochku(kartochka)
    spisok = spisok_variantov(kart, nomera, strategii)
    pk = papka_kruga(papka, krug)
    papka_vh = papka if kesh is None else None  # кэш из памяти (тесты) — в ключе «кэш в памяти»
    vh = V.vhody(papka_vh, stavka, rezhim="test")
    reestr = chitat_reestr(put_reestr) if Path(put_reestr).exists() else []
    k_schetu = vybrat_k_schetu(spisok, reestr, pk, vh, pereschitat)
    print(f"вариантов {len(spisok)}, к счёту {len(k_schetu)}", flush=True)
    t0, kl = time.time(), V.klyuch(vh)
    kesh = kesh or Kesh(papka)
    rf, celi = M.stavka_klyuchevaya(stavka), M.prochitat_celi()
    vosstanovit_chasti(spisok, k_schetu, reestr, kesh, papka, rf, kl, vh, processy)
    zad = sostavit_zadachi(papka, pk, k_schetu, kesh.tikery, kl, "test", pereschitat)
    vypolnit_zadachi(zad, kesh, processy, kl, pereschitat, t0)
    for n, s, v, h in k_schetu:
        m, pl = ocenit_i_zapisat(kesh, rf, celi, krug, pk, v, h, put_reestr, kl, vh, nomer=n)
        print(f"  {n} {s}: мера {m:.4f} {pl}", flush=True)
    if not nomera and tuple(strategii) == ("S5", "S6"):
        tek = {"test": kl, "validaciya": V.klyuch(V.vhody(papka_vh, stavka, rezhim="validaciya"))}
        tablicy_kruga(kesh, rf, celi, kart, krug, spisok, put_reestr, pk, tabl,
                      klyuchi=(tek, KL.chitat_podtverzhdeniya(Path(papka) / "pereschet_klyuchej.csv")))
    print(f"готово за {time.time() - t0:.0f} с", flush=True)


def sverka_e1(kartochka, krug, put_reestr=M.F_REESTR, etalon=ETALON, dopusk=1e-9):
    """Вариант 01 (реестр, круг krug) против строк E1 в m_etalony.csv: 12 показателей; возвращает макс. разность."""
    import pandas as pd
    kart, et = zagruzit_kartochku(kartochka), pd.read_csv(etalon)
    reg = {r["hash"]: r for r in chitat_reestr(put_reestr)}
    maks = 0.0
    for s in ("S5", "S6"):
        e = et[et["stroka"].str.startswith("E1") & (et["strategiya"] == s)].iloc[0]
        r = reg[M.hash_opisaniya(opisanie(kart, "01", s))]
        maks = max([maks] + [abs(float(r[f"{s}_{k}"]) - float(e[k])) for k in M.POKAZ])
    if maks > dopusk:
        raise SystemExit(f"E1: расхождение {maks:.3e} > {dopusk}")
    return maks


def zapolnit_klyuch_e1(kartochka, krug, put_reestr=M.F_REESTR, papka=M.KESH_PO_UMOLCHANIYU, stavka=None):
    """Строкам варианта 01 без ключа входов — текущий ключ, только после сверки с E1 (посчитаны на текущих входах, если
    сверка даёт 0). Правит только пустой последний столбец и малые файлы итогов; прежние байты строк не меняются."""
    sverka_e1(kartochka, krug, put_reestr)
    M.migrirovat_reestr(put_reestr)  # справа добавляются пустые столбцы strategiya / klyuch_vhodov (если их ещё нет)
    kart, vh = zagruzit_kartochku(kartochka), V.vhody(papka, stavka)
    hashi = {M.hash_opisaniya(opisanie(kart, "01", s)) for s in ("S5", "S6")}
    p, kl, n = Path(put_reestr), V.klyuch(vh), 0
    stroki = p.read_bytes().split(b"\r\n")
    for i, r in enumerate(stroki):
        if r.endswith(b",") and any(f",{h},".encode() in r[:60] for h in hashi):
            stroki[i], n = r + kl.encode(), n + 1
    tmp = p.with_suffix(".tmp")
    tmp.write_bytes(b"\r\n".join(stroki))
    tmp.replace(p)
    for h in hashi:
        f = _put_dop(papka_kruga(papka, krug), h)
        d = json.loads(f.read_text(encoding="utf-8"))
        f.write_text(json.dumps({**d, "klyuch_vhodov": kl, "vhody": vh}), encoding="utf-8")
    return n, kl


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--kartochka", default="K1")
    ap.add_argument("--krug", type=int, default=None, help="по умолчанию — номер карточки (K1 → 1, K2 → 2)")
    ap.add_argument("--processy", type=int, default=4)
    ap.add_argument("--nomera", default=None, help="например 01,02 (подмножество вариантов; таблицы не пишутся)")
    ap.add_argument("--strategiya", default=None, choices=("S5", "S6"))
    ap.add_argument("--kesh", default=str(M.KESH_PO_UMOLCHANIYU))
    ap.add_argument("--stavka", default=None)
    ap.add_argument("--period", default="test", choices=("test", "validaciya"))
    ap.add_argument("--pereschitat", action="store_true")
    ap.add_argument("--uzkaya", action="store_true")
    ap.add_argument("--sverka-e1", action="store_true")
    ap.add_argument("--zapolnit-klyuch-e1", action="store_true")
    a = ap.parse_args()
    krug = a.krug or int(a.kartochka[1:])
    nomera, strategii = (a.nomera.split(",") if a.nomera else None), ((a.strategiya,) if a.strategiya else ("S5", "S6"))
    try:
        if a.uzkaya:
            for s, n in chislo_uzkoj(Kesh(a.kesh), zagruzit_kartochku(a.kartochka)).items():
                print(f"{s} узкая сетка: {n} конфигураций")
        elif a.sverka_e1:
            print(f"E1: 12 показателей совпали, макс. разность {sverka_e1(a.kartochka, krug):.2e} ≤ 1e-9")
        elif a.zapolnit_klyuch_e1:
            print("ключ входов записан: строк %d, ключ %s" % zapolnit_klyuch_e1(a.kartochka, krug, papka=a.kesh, stavka=a.stavka))
        elif a.period == "validaciya":
            import m_validaciya as VD
            VD.zapustit_validaciyu(a.kartochka, krug, a.processy, a.kesh, nomera, strategii, stavka=a.stavka,
                                   pereschitat=a.pereschitat)
        else:
            zapustit_krug(a.kartochka, krug, a.processy, a.kesh, nomera, strategii, stavka=a.stavka, pereschitat=a.pereschitat)
    except V.OtkazVhodov as e:
        raise SystemExit(f"ОТКАЗ (входы изменились): {e}")


if __name__ == "__main__":
    main()
