"""M3: прогон карточки в режиме «годы до теста» (`m_krug.py --kartochka K1|K2 --period validaciya`, Д-010 уточнение 4).
Каждый вариант считается тем же способом на 2018–2021 (m_rezhim.py: кэш обрезан по 31.12.2021 до расчётов); результат — строка
tables/m_validaciya.csv (krug, nomer, strategiya, hash, шесть показателей, vhodov_vsego, pustoj, klyuch_vhodov), дополняется по
хэшу описания: вариант, уже стоящий в таблице при тех же входах, не пересчитывается; при других входах — отказ OtkazVhodov
(пересчёт — только явным ключом, новая строка добавляется, старая остаётся). В реестр попыток режим не пишет: это не попытки на
тестовом периоде. Части позиций — vyhod/m/validaciya/krug<N>/."""
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import m_klyuchi as KL  # noqa: E402
import m_krug as K  # noqa: E402
import m_krug_tablicy as T  # noqa: E402
import m_obratnye_vol as OV  # noqa: E402
import m_otbor as M  # noqa: E402
import m_rezhim as R  # noqa: E402
import m_vhody as V  # noqa: E402

PUT_TABLICY = T.TABL / "m_validaciya.csv"
KOLONKI = ["krug", "nomer", "strategiya", "hash"] + M.POKAZ + ["vhodov_vsego", "pustoj", "klyuch_vhodov", "rezhim", "sharpe_obratnye_vol"]


def papka_validacii(papka, krug):
    p = Path(papka) / "validaciya" / f"krug{krug}"
    (p / "chast").mkdir(parents=True, exist_ok=True)
    (p / "dop").mkdir(parents=True, exist_ok=True)
    return p


def chitat_tablicu(put=PUT_TABLICY):
    if not Path(put).exists():
        return []
    with open(put, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def migrirovat_tablicu(put):
    """Таблица без столбца rezhim (до M6a) и sharpe_obratnye_vol (до M8a): справа добавляются rezhim = «validaciya» и пустой
    sharpe_obratnye_vol всем строкам (заполняет пересборка m_perestroit.py из частей); остальное без изменений."""
    p = Path(put)
    chasti = p.read_bytes().split(b"\r\n")
    est = chasti[0].split(b",")
    dop = [(b"rezhim", b"validaciya"), (b"sharpe_obratnye_vol", b"")]
    net = [(k, z) for k, z in dop if k not in est]
    if not net:
        return False
    novye = [chasti[0] + b"".join(b"," + k for k, _ in net)] + [r + b"".join(b"," + z for _, z in net) for r in chasti[1:] if r]
    tmp = p.with_suffix(".tmp")
    tmp.write_bytes(b"\r\n".join(novye) + b"\r\n")
    tmp.replace(p)
    return True


def dopisat_stroki(stroki, put=PUT_TABLICY):
    est = Path(put).exists() and Path(put).stat().st_size > 0
    if est:
        migrirovat_tablicu(put)
    with open(put, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, KOLONKI)
        if not est:
            w.writeheader()
        w.writerows(stroki)


def vybrat_k_schetu(spisok, stroki, pk, vh, pereschitat=False):
    """Варианты к счёту: нет строки с этим хэшем (или явный пересчёт, когда ни один ключ строк не действует). Вариант готов,
    если ключ одной из его строк действует: равен текущему или подтверждён пересчётом (m_klyuchi — то же определение, что у
    m_krug.py и m_proverka.py); иначе — отказ OtkazVhodov с именами изменившихся входов."""
    kl, po_hashu = V.klyuch(vh), {}
    tek, podtv = {"validaciya": kl}, KL.chitat_podtverzhdeniya(KL.put_podtverzhdenij(pk))
    for r in stroki:
        po_hashu.setdefault(r["hash"], []).append(r)
    k_schetu = []
    for x in spisok:
        n, s, _, h = x
        rows = po_hashu.get(h, [])
        if not rows:
            k_schetu.append(x)
        elif KL.gotov_po_klyuchu("validaciya", h, [r["klyuch_vhodov"] for r in rows], tek, podtv):
            continue
        elif pereschitat:
            k_schetu.append(x)
        else:
            f = pk / "dop" / f"{h}.json"
            staroe = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {"(входы прежнего расчёта не записаны)": ""}
            V.proverit(staroe, vh, f"вариант {n} {s} ({h}), валидация 2018–2021")
            raise V.OtkazVhodov(f"вариант {n} {s} ({h}): ключ входов {rows[-1]['klyuch_vhodov']} ≠ {kl}, подтверждения пересчётом нет")
    return k_schetu


def stroka_validacii(krug, n, s, h, z, kl):
    sh = z.get("sharpe_obratnye_vol")
    return {"krug": krug, "nomer": int(n), "strategiya": s, "hash": h, **{k: round(float(z[k]), 6) for k in M.POKAZ},
            "vhodov_vsego": z["vhodov_vsego"], "pustoj": "да" if z["vhodov_vsego"] == 0 else "нет", "klyuch_vhodov": kl,
            "rezhim": "validaciya", "sharpe_obratnye_vol": "" if sh is None else round(float(sh), 6)}


def vosstanovit_chasti(spisok, k_schetu, stroki, kesh, papka, rf, kl, vh, processy):
    """Готовые варианты (не к счёту) с недостающими частями или файлом итогов — пересчёт во временный каталог, сверка со строкой
    m_validaciya.csv (шесть показателей, число входов) и копирование недостающего; строка таблицы не добавляется."""
    import m_vosstanov as VO
    k_schetu_h, po_hashu = {x[3] for x in k_schetu}, {}
    for r in stroki:
        po_hashu.setdefault(r["hash"], []).append(r)
    nuzhny = VO.k_vosstanovleniyu([x for x in spisok if x[3] not in k_schetu_h], po_hashu, "validaciya", papka, kesh.tikery)
    for x, row, pk_v in nuzhny:
        chastej = VO.vosstanovit(kesh, papka, rf, x, row, pk_v, "validaciya", kl, vh, processy)
        print(f"  {x[0]} {x[1]}: восстановлено частей {chastej}, строка таблицы та же", flush=True)
    return len(nuzhny)


def zapustit_validaciyu(kartochka, krug, processy, papka=M.KESH_PO_UMOLCHANIYU, nomera=None, strategii=("S5", "S6"),
                        stavka=None, pereschitat=False, kesh=None, put=PUT_TABLICY):
    """kesh задан (тесты; уже обрезанный по 31.12.2021) или processy ≤ 0 — в этом процессе; иначе пул процессов (spawn)."""
    spisok = K.spisok_variantov(K.zagruzit_kartochku(kartochka), nomera, strategii)
    pk = papka_validacii(papka, krug)
    vh = V.vhody(papka if kesh is None else None, stavka, rezhim="validaciya")
    kl, stroki = V.klyuch(vh), chitat_tablicu(put)
    k_schetu = vybrat_k_schetu(spisok, stroki, pk, vh, pereschitat)
    print(f"валидация 2018–2021: вариантов {len(spisok)}, к счёту {len(k_schetu)}", flush=True)
    t0 = time.time()
    kesh = kesh or R.kesh_validacii(papka)
    R.proverit_kesh(kesh)
    rf, novye = M.stavka_klyuchevaya(stavka), []
    vosstanovit_chasti(spisok, k_schetu, stroki, kesh, papka, rf, kl, vh, processy)
    zad = K.sostavit_zadachi(papka, pk, k_schetu, kesh.tikery, kl, "validaciya", pereschitat)
    K.vypolnit_zadachi(zad, kesh, processy, kl, pereschitat, t0)
    for n, s, v, h in k_schetu:
        itog, _ = K.prochitat_chasti(pk, h, kesh.tikery)
        tabl = M.tablica_pozicij(kesh, itog, dict(M.STRAT)[s], "variant")
        z = {**R.pokazateli_validacii(tabl, rf), "sharpe_obratnye_vol": OV.validaciya(tabl, rf, s)}
        novye.append(stroka_validacii(krug, n, s, h, z, kl))
        (pk / "dop" / f"{h}.json").write_text(json.dumps(vh), encoding="utf-8")
        print(f"  {n} {s}: Шарп {z['sharpe_ew']:.3f}, входов {z['vhodov_vsego']}", flush=True)
    dopisat_stroki(novye, put)
    import m_vybor  # таблица выбора по 2018–2021 пересобирается из таблиц кругов и m_validaciya.csv
    m_vybor.postroit(Path(put).parent)
    print(f"готово за {time.time() - t0:.0f} с, строк добавлено {len(novye)}", flush=True)
