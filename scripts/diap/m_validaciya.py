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

import m_krug as K  # noqa: E402
import m_krug_tablicy as T  # noqa: E402
import m_otbor as M  # noqa: E402
import m_rezhim as R  # noqa: E402
import m_vhody as V  # noqa: E402

PUT_TABLICY = T.TABL / "m_validaciya.csv"
KOLONKI = ["krug", "nomer", "strategiya", "hash"] + M.POKAZ + ["vhodov_vsego", "pustoj", "klyuch_vhodov", "rezhim"]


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
    """Таблица без столбца rezhim (до M6a): справа добавляется rezhim = «validaciya» всем строкам; остальное без изменений."""
    p = Path(put)
    chasti = p.read_bytes().split(b"\r\n")
    if b"rezhim" in chasti[0].split(b","):
        return False
    novye = [chasti[0] + b",rezhim"] + [r + b",validaciya" for r in chasti[1:] if r]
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
    """Варианты к счёту: нет строки с этим хэшем (или явный пересчёт при другом ключе). Строка с тем же ключом входов — готово;
    с другим — отказ OtkazVhodov с именами изменившихся входов."""
    kl, po_hashu = V.klyuch(vh), {}
    for r in stroki:
        po_hashu.setdefault(r["hash"], []).append(r)
    k_schetu = []
    for x in spisok:
        n, s, _, h = x
        rows = po_hashu.get(h, [])
        if not rows or kl in {r["klyuch_vhodov"] for r in rows}:
            if not rows:
                k_schetu.append(x)
            continue
        if pereschitat:
            k_schetu.append(x)
            continue
        f = pk / "dop" / f"{h}.json"
        staroe = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {"(входы прежнего расчёта не записаны)": ""}
        V.proverit(staroe, vh, f"вариант {n} {s} ({h}), валидация 2018–2021")
        raise V.OtkazVhodov(f"вариант {n} {s} ({h}): ключ входов {rows[-1]['klyuch_vhodov']} ≠ {kl}")
    return k_schetu


def stroka_validacii(krug, n, s, h, z, kl):
    return {"krug": krug, "nomer": int(n), "strategiya": s, "hash": h, **{k: round(float(z[k]), 6) for k in M.POKAZ},
            "vhodov_vsego": z["vhodov_vsego"], "pustoj": "да" if z["vhodov_vsego"] == 0 else "нет", "klyuch_vhodov": kl,
            "rezhim": "validaciya"}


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
    zad = K.sostavit_zadachi(papka, pk, k_schetu, kesh.tikery, kl, "validaciya", pereschitat)
    K.vypolnit_zadachi(zad, kesh, processy, kl, pereschitat, t0)
    rf, novye = M.stavka_klyuchevaya(stavka), []
    for n, s, v, h in k_schetu:
        itog, _ = K.prochitat_chasti(pk, h, kesh.tikery)
        z = R.pokazateli_validacii(M.tablica_pozicij(kesh, itog, dict(M.STRAT)[s], "variant"), rf)
        novye.append(stroka_validacii(krug, n, s, h, z, kl))
        (pk / "dop" / f"{h}.json").write_text(json.dumps(vh), encoding="utf-8")
        print(f"  {n} {s}: Шарп {z['sharpe_ew']:.3f}, входов {z['vhodov_vsego']}", flush=True)
    dopisat_stroki(novye, put)
    import m_vybor  # таблица выбора по 2018–2021 пересобирается из таблиц кругов и m_validaciya.csv
    m_vybor.postroit(Path(put).parent)
    print(f"готово за {time.time() - t0:.0f} с, строк добавлено {len(novye)}", flush=True)
