"""M8a: шаги цепочки m_proverka.py, добавленные по замечаниям аналитика кода круга 3 (`krugi/ch3_kod.md`): карточки против
реестра и печати (замечание 3), файл подтверждений ключей против реестра и частей (5), круг 0 (6), устойчивость M7 (7).
Шаги ничего не пишут в проект (пересчёты — во временные каталоги и в памяти). Шаг упал — исключение Net с причиной."""
import csv
import random
import subprocess
import sys
import tempfile
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import m_klyuchi as KL  # noqa: E402
import m_krug as K  # noqa: E402
import m_krug_tablicy as T  # noqa: E402
import m_otbor as M  # noqa: E402
import m_pechat as PE  # noqa: E402
import m_pereschet as P  # noqa: E402
import m_rezhim as R  # noqa: E402
import m_validaciya as VD  # noqa: E402
from m_chtenie import Kesh  # noqa: E402

ROOT = M.ROOT
STROK_KRUGA0 = 5
PROCESSY = 4


class Net(Exception):
    """Шаг не прошёл; текст — причина."""


def _nomera_failov(papka, shablon, stem_pref, stem_suf):
    return {p.name[len(stem_pref):-len(stem_suf)] for p in Path(papka).glob(shablon)}


def sh_kartochki(k):
    """Карточка против реестра, печати и таблиц (замечание 3): (а) круги карточек K<N>_varianty.json, реестра и таблиц
    m_krug<N>_varianty.csv совпадают — лишний круг без карточки или реестра отказ; (б) описание каждого варианта карточки
    (хэш) стоит в реестре, а каждая строка реестра круга N — в карточке этого круга; (в) номер ↔ хэш однозначны и совпадают
    с номером, записанным в печати реестра в момент записи, и с таблицей круга: обмен номеров в карточке после счёта — отказ."""
    stroki = [r for r in K.chitat_reestr(k.reestr) if r.get("strategiya")]
    pechat = {(p["krug"], p["hash"]): p for p in PE.chitat(PE.put_pechati(k.reestr))}
    kart = _nomera_failov(K.KARTOCHKI, "K*_varianty.json", "K", "_varianty.json")
    reestr = {r["krug"] for r in stroki}
    tabl = _nomera_failov(k.tabl, "m_krug*_varianty.csv", "m_krug", "_varianty.csv")
    objavleny = {n for n in _nomera_failov(K.KARTOCHKI, "K*.md", "K", ".md") if n.isdigit()}  # круг объявлен карточкой K<N>.md
    if objavleny - (kart & reestr & tabl):
        raise Net(f"карточка круга {sorted(objavleny - (kart & reestr & tabl), key=int)} объявлена (K<N>.md), а круга нет целиком: "
                  f"карточки-json {sorted(kart)}, реестр {sorted(reestr)}, таблицы {sorted(tabl)} (круг удалён или не посчитан)")
    if not (kart == reestr == tabl):
        raise Net(f"круги не совпадают: карточки {sorted(kart)}, реестр {sorted(reestr)}, таблицы {sorted(tabl)} "
                  "(круг без карточки или без строк реестра/таблицы)")
    chislo = 0
    for n in sorted(kart, key=int):
        spisok = K.spisok_variantov(K.zagruzit_kartochku(f"K{n}"))
        po_nomeru = {(nom, s): h for nom, s, _, h in spisok}
        hashi = [h for _, s, _, h in spisok if s == "S5"], [h for _, s, _, h in spisok if s == "S6"]
        if any(len(set(x)) != len(x) for x in hashi):
            raise Net(f"карточка K{n}: два номера с одним описанием (номер ↔ хэш не однозначны)")
        v_reestre = {r["hash"] for r in stroki}
        for nom, s, _, h in spisok:
            p = pechat.get((n, h))
            if h not in v_reestre:
                raise Net(f"карточка K{n}: № {nom} {s} (хэш {h}) не стоит в реестре — описание изменено после счёта")
            if p is not None and p["nomer"] != nom:
                raise Net(f"карточка K{n}: № {nom} {s} → {h}, а в печати реестра этот вариант записан как № {p['nomer']} (обмен номеров)")
            chislo += 1
        for r in (x for x in stroki if x["krug"] == n):
            p = pechat.get((n, r["hash"]))
            if (r["hash"], r["strategiya"]) not in {(h, s) for _, s, _, h in spisok}:
                raise Net(f"реестр: круг {n}, хэш {r['hash']}: описания нет в карточке K{n}")
            if p is not None and p["nomer"] and po_nomeru.get((p["nomer"], r["strategiya"])) != r["hash"]:
                raise Net(f"реестр: круг {n}, хэш {r['hash']} записан как № {p['nomer']}, в карточке K{n} под этим номером другой вариант")
        po_celomu = {(int(nom), s): h for (nom, s), h in po_nomeru.items()}
        with open(Path(k.tabl) / f"m_krug{n}_varianty.csv", encoding="utf-8", newline="") as f:
            for t in csv.DictReader(f):
                if po_celomu.get((int(t["nomer"]), t["strategiya"])) != t["hash"]:
                    raise Net(f"таблица круга {n}: № {t['nomer']} {t['strategiya']} → {t['hash']}, в карточке — другой вариант")
    return f"кругов {len(kart)}, вариантов в карточках {chislo}: описания, номера и хэши совпадают с реестром, печатью и таблицами"


def _istochnik(k, rezhim, p):
    """Строка реестра (test, круг 0 тоже) или таблицы валидации, на которую ссылается подтверждение; нет — Net."""
    if rezhim == "test":
        rows = [r for r in K.chitat_reestr(k.reestr) if r["hash"] == p["hash"] and (r.get("klyuch_vhodov") or "") == p["staryj_klyuch"]]
    else:
        rows = [r for r in VD.chitat_tablicu(Path(k.tabl) / "m_validaciya.csv")
                if r["hash"] == p["hash"] and r["klyuch_vhodov"] == p["staryj_klyuch"]]
    if not rows:
        raise Net(f"подтверждение {rezhim} круг {p['krug']} № {p['nomer']} хэш {p['hash']}: нет строки с ключом {p['staryj_klyuch'] or 'пусто'}")
    return rows[-1]


def sh_podtverzhdeniya(k):
    """Файл подтверждений ключей (pereschet_klyuchej.csv) не принимается на веру (замечание 5): каждая строка ссылается на строку
    реестра или таблицы валидации с тем же хэшем и старым ключом, хэш показателей и хэш позиций частей равны посчитанным по
    файлам сейчас, разность показателей не больше 1e-6, ключ «текущий» — действующий ключ режима. Дописанная руками строка
    не сходится хотя бы по одному из этих условий."""
    podtv, tek = KL.chitat_podtverzhdeniya(Path(k.kesh) / "pereschet_klyuchej.csv"), KL.tekushchie_klyuchi(k.kesh)
    tikery = Kesh(k.kesh).tikery if podtv else []
    for p in podtv:
        rezhim = p["rezhim"]
        pk = Path(k.kesh) / ("validaciya" if rezhim == "validaciya" else "") / f"krug{p['krug']}"
        if p.get("hash_pokazatelej") is None or p.get("hash_pozicij") is None:
            raise Net(f"подтверждение {rezhim} хэш {p['hash']}: нет хэшей показателей и позиций (устаревший формат)")
        r = _istochnik(k, rezhim, p)
        znach = ([r[f"{x}_{c}"] for x in ("S5", "S6") for c in M.POKAZ] if str(p["krug"]) == "0" else
                 [r[f"{p['strategiya']}_{c}"] for c in M.POKAZ] if rezhim == "test" else [r[c] for c in M.POKAZ] + [r["vhodov_vsego"]])
        if p["hash_pokazatelej"] != KL.hash_pokazatelej(znach):
            raise Net(f"подтверждение {rezhim} круг {p['krug']} хэш {p['hash']}: хэш показателей не равен хэшу показателей строки")
        if str(p["krug"]) != "0":
            try:
                hp = KL.hash_pozicij(pk, p["hash"], tikery)
            except FileNotFoundError as e:
                raise Net(f"подтверждение {rezhim} хэш {p['hash']}: нет части позиций ({e.filename})")
            if hp != p["hash_pozicij"]:
                raise Net(f"подтверждение {rezhim} круг {p['krug']} хэш {p['hash']}: хэш позиций частей не равен записанному")
        if not P.sovpalo(p) or p["tekushchij_klyuch"] != tek[rezhim]:
            raise Net(f"подтверждение {rezhim} хэш {p['hash']}: не совпало (разность {p['maks_raznost']}) или ключ не текущий")
    chestno = ("; подтверждения пересчётом НЕ проверялись (быстрая проверка; выборочный пересчёт — в полной m_proverka.py)"
               if getattr(k, "bystraya", False) else "")
    return f"строк подтверждений {len(podtv)}: хэши показателей и позиций сходятся с реестром, таблицей валидации и частями{chestno}"


CHISLO_VYBORKI = 3  # не меньше трёх строк подтверждений пересчитываются движком (M9a, замечание 3)


def zerno_zapuska(k):
    """Зерно выборки — дата запуска (ГГГГММДД); k.zerno (тесты) — заданное."""
    return getattr(k, "zerno", None) or int(date.today().strftime("%Y%m%d"))


def vybrat_podtverzhdeniya(podtv, zerno, chislo=CHISLO_VYBORKI):
    """Случайные (зерно zerno) не меньше chislo строк подтверждений кругов ≥ 1 (позиции хранятся; круг 0 — отдельный шаг)."""
    kandidaty = [p for p in podtv if str(p["krug"]) != "0"]
    return random.Random(zerno).sample(kandidaty, min(chislo, len(kandidaty)))


def sh_podtv_vyborochno(k):
    """Подтверждения не принимаются на веру и в полной проверке (M9a, замечание 3): выбранные строки (зерно из даты запуска, оно же
    пишется в вывод) пересчитываются движком текущего кода (m_pereschet.pereschitat_krug, только их варианты); расхождение с
    записью (показатели > 1e-6, позиции, хэши показателей и позиций) — НЕ OK. Правка движка с подтверждениями, дописанными руками
    с верно посчитанными хэшами, ловится, когда в выборку попал изменившийся вариант (выборка — не все строки)."""
    podtv = KL.chitat_podtverzhdeniya(Path(k.kesh) / "pereschet_klyuchej.csv")
    zerno = zerno_zapuska(k)
    vybor = vybrat_podtverzhdeniya(podtv, zerno)
    if len(vybor) < min(CHISLO_VYBORKI, len(podtv)):
        raise Net(f"в выборку попало {len(vybor)} строк подтверждений (нужно не меньше {CHISLO_VYBORKI})")
    po_gruppam = {}
    for p in vybor:
        po_gruppam.setdefault((p["rezhim"], int(p["krug"])), {})[p["hash"]] = p
    plohie = []
    with tempfile.TemporaryDirectory(prefix="m_vyborka_") as tmp:
        for (rezhim, krug), hashi in sorted(po_gruppam.items()):
            kesh = Kesh(k.kesh) if rezhim == "test" else R.kesh_validacii(k.kesh)
            novye = P.pereschitat_krug(f"K{krug}", krug, rezhim, kesh, k.kesh, tmp, getattr(k, "processy", PROCESSY),
                                       put_reestr=k.reestr, put_val=Path(k.tabl) / "m_validaciya.csv", hashi=set(hashi))
            for n in novye:
                z = hashi[n["hash"]]
                if not P.sovpalo(n) or (n["hash_pokazatelej"], n["hash_pozicij"]) != (z["hash_pokazatelej"], z["hash_pozicij"]):
                    plohie.append(f"{rezhim} круг {krug} № {n['nomer']} {n['hash']}: пересчёт не совпал (разность {n['maks_raznost']}, "
                                  f"позиции {n['pozicii_sovpali']})")
    if plohie:
        raise Net("выборочный пересчёт подтверждений: " + "; ".join(plohie))
    return f"зерно {zerno} (дата запуска): пересчитано движком {len(vybor)} из {len(podtv)} строк подтверждений, все совпали"


def krug0(k):
    """(итог, словарь сохранённого, кэш, ряд ставки, цели) пересчёта круга 0; один пересчёт на цепочку (кладётся в k.krug0)."""
    if getattr(k, "krug0", None) is None:
        kesh, rf, celi, sohr = Kesh(k.kesh), M.stavka_klyuchevaya(), M.prochitat_celi(), {}
        itog = P.pereschitat_krug0(kesh, rf, celi, "-", getattr(k, "processy", PROCESSY), put_reestr=k.reestr, sohr=sohr)
        k.krug0 = (itog, sohr, kesh, rf, celi)
    return k.krug0


def sh_krug0(k):
    """Круг 0 (замечание 6): пять строк реестра воспроизводятся — эталоны E1, E2 движком, потолки — по сохранённым в описании
    номерам конфигураций; разность 12 показателей не больше 1e-6, хэш описания совпадает."""
    itog = krug0(k)[0]
    ozhidalos = getattr(k, "strok_kruga0", STROK_KRUGA0)
    if len(itog) != ozhidalos:
        raise Net(f"строк круга 0 в реестре {len(itog)}, ожидалось {ozhidalos}")
    plohie = [(h, imya, r) for h, imya, r in itog if not r <= KL.DOPUSK]
    if plohie:
        raise Net(f"круг 0 не воспроизводится: {plohie}")
    return f"{len(itog)} строк круга 0 пересчитаны, наибольшая разность {max(r for _, _, r in itog):.2e} ≤ {KL.DOPUSK}"


def sh_ustojchivost(k):
    """Устойчивость M7 (замечание 7): `m_ustojch.py --check` (код 0) и варианты в таблицах устойчивости — это лучшая пара
    m_pary.csv (строка «все»), роль luchshij_po_mere, и пара m_vybor_po_validacii.csv, роль vybran_po_2018_2021. После нового круга
    без перезапуска m_ustojch таблицы описывают прежнюю пару — «НЕ OK»."""
    import pandas as pd
    pary, vybor = pd.read_csv(Path(k.tabl) / "m_pary.csv", dtype={"krug": str}), pd.read_csv(Path(k.tabl) / "m_vybor_po_validacii.csv")
    vse = pd.concat([pd.read_csv(p) for p in sorted(Path(k.tabl).glob("m_krug*_varianty.csv"))], ignore_index=True)
    lu = T.luchshij_po_strategii(_s_pustoj(vse))
    vse_pary = pary[(pary["krug"] == "все") & (pary["pravilo"] == T.PRAVILO_NOVOE)].iloc[-1]
    ozhidaemye = set()
    for s in ("S5", "S6"):
        if int(vse_pary[f"nomer_{s}"]) != int(lu[s]["nomer"]):
            raise Net(f"m_pary.csv: лучший {s} № {vse_pary[f'nomer_{s}']} не равен лучшему по таблицам кругов № {lu[s]['nomer']}")
        ozhidaemye.add(("luchshij_po_mere", s, int(lu[s]["krug"]), int(lu[s]["nomer"]), lu[s]["hash"]))
    for _, r in vybor[vybor["stroka"] == "выбран по 2018–2021"].iterrows():
        ozhidaemye.add(("vybran_po_2018_2021", r["strategiya"], int(r["krug"]), int(r["nomer"]), r["hash"]))
    plohie = []
    for imya in ("m_ustojch_gody", "m_ustojch_ispolnenie", "m_ustojch_butstrap", "m_ustojch_bez_bumagi", "m_ustojch_sdvig", "m_period2", "m_hvost"):
        f = pd.read_csv(Path(k.tabl) / f"{imya}.csv")
        est = {(r.rol, r.strategiya, int(r.krug), int(r.nomer), r.hash) for r in f.itertuples()}
        if est != ozhidaemye:
            plohie.append(f"{imya}.csv: варианты {sorted(est - ozhidaemye)} не те, что в m_pary/m_vybor (нет {sorted(ozhidaemye - est)})")
    if plohie:
        raise Net("таблицы устойчивости описывают не ту пару (m_ustojch.py не перезапущен после нового круга?): " + "; ".join(plohie))
    r = subprocess.run([sys.executable, str(ROOT / "scripts/diap/m_ustojch.py"), "--check", "--kesh", str(k.kesh), "--tabl", str(k.tabl)],
                       cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    if r.returncode:
        raise Net(f"m_ustojch.py --check → код {r.returncode}: {(r.stdout + r.stderr).strip()[-300:]}")
    return f"варианты семи таблиц устойчивости — лучшая пара и пара по 2018–2021; m_ustojch.py --check: {r.stdout.strip().splitlines()[-2] if r.stdout.strip() else 'OK'}"


def _s_pustoj(vse):
    """Таблица кругов со столбцом pustoj (как m_tablicy2.vse_krugi), без чтения файлов."""
    if "pustoj" not in vse.columns:
        vse = vse.assign(pustoj=["да" if x == 0 else "нет" for x in vse["vhodov_vsego"]])
    return vse
