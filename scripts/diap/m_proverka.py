#!/usr/bin/env python3
"""M6a, раздел Б: одна команда проверки цепочки честного отбора. Ничего не пишет (ни реестр, ни таблицы, ни кэш, ни pyc).
python3 scripts/diap/m_proverka.py [--limit 900] [--tabl каталог таблиц] [--reestr файл] [--shagi подстрока,подстрока]

Шаги (строка на шаг: «OK» / «НЕ OK», причина, секунды; код возврата 1 при любом «НЕ OK»; шаги идут все; у каждого лимит времени):
  1. сверка E1               вариант 01 круга 1 = эталон E1 (12 показателей, 1e-9)
  2. реестр                  только дополнение: хэши уникальны; реестр = печать `reestr_pechat.csv` (изменённая, удалённая,
                             переставленная, дописанная мимо записи строка — «НЕ OK»; без опоры на коммит, m_pechat.py)
     таблицы кругов          m_krug<N>_varianty.csv: прежние байты строк из HEAD — начало строк новой таблицы (новые столбцы справа)
     карточки                карточки K<N>_varianty.json = реестр = печать = таблицы: круги, описания (хэши), номера (m_proverka_dop)
  3. реестр из частей        каждая строка кругов ≥ 1 воспроизводится из частей позиций (после округления до 6 знаков: разность 0)
  4. таблицы пересобираются  круги, пары, валидация, выбор по валидации, лучшая пара — с нуля в памяти, побайтно (m_perestroit)
  5. мера и планка           отклонения, мера, планка строк таблиц и реестра — независимой функцией из показателей и целей
  6. ключи входов            ключ каждой строки реестра и валидации = текущему или подтверждён пересчётом (m_pereschet)
     подтверждения           строки файла подтверждений ссылаются на строки реестра и частей (хэши показателей и позиций);
                             в быстрой проверке пересчёт подтверждений не делается (так и пишется в выводе)
     выборочный пересчёт     (долгий) не меньше 3 случайных строк подтверждений пересчитываются движком, зерно — дата запуска
  7. даты                    в таблицах кругов нет дат после 30.12.2025
  8. круг 0, M1 (долгие)     пять строк круга 0 и таблицы M1 пересчитаны (m_proverka_dop, m_proverka_m1)
  9. устойчивость M7         m_ustojch.py --check; варианты таблиц устойчивости — лучшая пара и пара по 2018–2021
 10. отчёт                   m_otchet.py --check (если сборщик есть)
 11. pytest                  tests/diap -k "test_m_ and not integr" (быстрые) и -m integr (мутации в копии кода, отдельным шагом)
Шаг не уложился в лимит, нет файла шага или падает с исключением — «НЕ OK» с названной причиной, не пропуск.
Ключи: --bez-pytest, --bez-otcheta, --bez-dolgih (без шагов «долгий» и «устойчивость»: их гонит полная проверка)."""
import argparse
import csv
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))

import m_klyuchi as KL  # noqa: E402
import m_krug as K  # noqa: E402
import m_krug_tablicy as T  # noqa: E402
import m_otbor as M  # noqa: E402
import m_pechat as PE  # noqa: E402
import m_perestroit as PS  # noqa: E402
import m_proverka_dop as D2  # noqa: E402
import m_proverka_m1 as M1  # noqa: E402
import m_validaciya as VD  # noqa: E402

ROOT = M.ROOT
KONEC_PECHATI = "2025-12-30"
LIMIT_S = 900
POKAZ = M.POKAZ
Net = D2.Net  # один класс «шаг не прошёл» на все модули шагов


def celi_nezavisimo():
    """{стратегия: [6 целей]} из файла целей без m_otbor.mera (проверка меры — независимая функция)."""
    cel = {}
    with open(M.F_CELI, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            cel.setdefault(r["strategiya"], {})[r["pokazatel"]] = float(r["znachenie"])
    return {s: [c[k] for k in POKAZ] for s, c in cel.items()}


def planka_nezavisimo(m, sharpe):
    for imya, lim in (("П5", 0.05), ("П10", 0.10), ("П20", 0.20), ("П50", 0.50)):
        if m <= lim:
            return imya
    return "П0" if sharpe > 0 else "нет"


def sh_e1(k):
    try:
        K.sverka_e1("K1", 1, k.reestr)
    except SystemExit as e:
        raise Net(str(e))
    return "12 показателей E1 совпали"


def sh_reestr(k):
    """Реестр только дополняется — по печати реестра (m_pechat.py), а не по последнему коммиту: изменённая, удалённая,
    переставленная строка и строка, дописанная мимо записи, расходятся с печатью. Ключ входов в печать не входит (m_pechat.py)."""
    tek = K.chitat_reestr(k.reestr)
    hashi = [r["hash"] for r in tek]
    if len(set(hashi)) != len(hashi):
        raise Net(f"повтор хэша описания: {sorted({h for h in hashi if hashi.count(h) > 1})[:3]}")
    pechat = PE.chitat(PE.put_pechati(k.reestr))
    if not pechat:
        raise Net(f"нет печати реестра {PE.put_pechati(k.reestr).name}: m_pechat.py --postroit")
    plohie = PE.nesovpadeniya(tek, pechat)
    if plohie:
        raise Net(f"реестр расходится с печатью: {'; '.join(plohie[:3])}")
    chislo, plohie, prichina = PE.sverit_s_head(k.reestr, pechat)  # печать закреплена вне себя: HEAD — начало нынешней (M9a, п. 5а)
    if plohie:
        raise Net(f"печать расходится с коммитом HEAD (пересчитана после правки?): {'; '.join(plohie[:3])}")
    s_head = f"печать на HEAD — начало нынешней ({chislo} строк)" if chislo is not None else f"не сверено с коммитом: {prichina}"
    return f"строк {len(tek)}, хэши уникальны, реестр = печать (цепочка {pechat[-1]['cepochka'][:12]}); {s_head}"


def sh_prezhnie_tablicy(k):
    """Таблицы вариантов кругов, уже лежащие в HEAD: прежние байты каждой строки — начало строки новой (новые столбцы — только справа)."""
    n = 0
    for fajl in sorted(Path(k.tabl).glob("m_krug*_varianty.csv")):
        r = subprocess.run(["git", "show", f"HEAD:docs/plany/diap/tables/{fajl.name}"], cwd=ROOT, capture_output=True)
        if r.returncode:
            continue  # таблицы нет в HEAD — новая
        staroe, novoe = r.stdout.decode("utf-8").splitlines(), fajl.read_bytes().decode("utf-8").splitlines()
        if len(novoe) < len(staroe):
            raise Net(f"{fajl.name}: строк {len(novoe)} меньше, чем в HEAD ({len(staroe)})")
        for i, (a, b) in enumerate(zip(staroe, novoe)):
            if not b.startswith(a):
                raise Net(f"{fajl.name}, строка {i + 1}: прежние байты изменены")
        n += 1
    return f"таблиц кругов, уже стоящих в HEAD, {n}: прежние байты строк на месте"


def sh_iz_chastej(k):
    from m_chtenie import Kesh
    import l7_ocenka as O
    kesh, rf = Kesh(k.kesh), M.stavka_klyuchevaya()
    n = 0
    for r in K.chitat_reestr(k.reestr):
        if not r.get("strategiya") or r["krug"] == "0":
            continue
        s = r["strategiya"]
        itog, _ = K.prochitat_chasti(K.papka_kruga(k.kesh, r["krug"]), r["hash"], kesh.tikery)
        row = O.ocenit(M.tablica_pozicij(kesh, itog, dict(M.STRAT)[s], "variant"), rf, s, O.P1_END)[2]
        for kol in POKAZ:
            if round(float(row[kol]), 6) != float(r[f"{s}_{kol}"]):
                raise Net(f"круг {r['krug']}, {s}, хэш {r['hash']}: {kol} из частей {round(float(row[kol]), 6)}, в реестре {r[f'{s}_{kol}']}")
        n += 1
    return f"{n} строк воспроизведены из частей, разность 0"


def sh_tablicy(k):
    tekst = PS.sobrat_vse(k.kesh, k.reestr, k.tabl)
    plohie = PS.raskhozhdeniya(tekst, k.tabl)
    if plohie:
        raise Net(f"таблицы расходятся с пересборкой побайтно: {', '.join(plohie)}")
    return f"{len(tekst)} таблиц пересобраны с нуля и совпали побайтно"


def chestnyj_po_opisaniyu(v):
    """«Честный» из описания строки, а не из столбца: параметры не выбраны задним числом (потолки круга 0 заданы номерами
    конфигураций, подобранными по периоду оценки) и окно отбора не включает оцениваемый год (nechestnoe_okno)."""
    return not ("potolok" in v or "konfiguracii" in v or v.get("nechestnoe_okno"))


def _mera_kruga0(r, celi):
    """Строка круга 0 (пара S5 + S6 в одной строке, без strategiya): 12 отклонений, мера пары и планка — из показателей и целей."""
    otkl = [abs(float(r[f"{s}_{x}"]) - c) / abs(c) for s in ("S5", "S6") for x, c in zip(POKAZ, celi[s])]
    zapisano = [float(r[f"otkl_{s}_{x}"]) for s in ("S5", "S6") for x in POKAZ]
    sharpe = min(float(r[f"S5_{POKAZ[0]}"]), float(r[f"S6_{POKAZ[0]}"]))
    if any(abs(a - b) > 5e-6 for a, b in zip(zapisano, otkl)):
        raise Net(f"реестр: круг 0, хэш {r['hash']}: отклонения не по показателям и целям")
    if abs(float(r["mera"]) - max(otkl)) > 5e-6 or r["planka"] != planka_nezavisimo(max(otkl), sharpe):
        raise Net(f"реестр: круг 0, хэш {r['hash']}: мера {r['mera']} / планка {r['planka']} не по показателям и целям "
                  f"(независимо: {max(otkl):.6f} / {planka_nezavisimo(max(otkl), sharpe)})")


def _chestnyj_stroki(r):
    """Столбец «честный» строки реестра против описания (все круги, включая круг 0)."""
    vyveden = "да" if chestnyj_po_opisaniyu(json.loads(r["opisanie"])) else "нет"
    if r["chestnyj"] != vyveden:
        raise Net(f"реестр: круг {r['krug']}, хэш {r['hash']}: «честный» = {r['chestnyj']}, по описанию строки — {vyveden}")


def sh_mera(k):
    celi, n = celi_nezavisimo(), 0
    for fajl in sorted(Path(k.tabl).glob("m_krug*_varianty.csv")):
        with open(fajl, encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                s, z = r["strategiya"], [float(r[x]) for x in POKAZ]
                otkl = [abs(a - c) / abs(c) for a, c in zip(z, celi[s])]
                for x, o in zip(POKAZ, otkl):
                    if abs(float(r[f"otkl_{x}"]) - o) > 5e-6:
                        raise Net(f"{fajl.name}: круг {r['krug']} № {r['nomer']} {s}: otkl_{x} {r[f'otkl_{x}']} ≠ {o:.6f}")
                if abs(float(r["mera_strategii"]) - max(otkl)) > 5e-6:
                    raise Net(f"{fajl.name}: круг {r['krug']} № {r['nomer']} {s}: mera_strategii {r['mera_strategii']} ≠ {max(otkl):.6f}")
                if (r["sharpe_vyshe_nulya"] == "да") != (z[0] > 0):
                    raise Net(f"{fajl.name}: круг {r['krug']} № {r['nomer']} {s}: sharpe_vyshe_nulya не по знаку Шарпа")
                n += 1
    for r in K.chitat_reestr(k.reestr):
        _chestnyj_stroki(r)
        if not r.get("strategiya"):
            _mera_kruga0(r, celi)
            n += 1
            continue
        s = r["strategiya"]
        otkl = [abs(float(r[f"{s}_{x}"]) - c) / abs(c) for x, c in zip(POKAZ, celi[s])]
        m = float(r["mera"])
        if abs(m - max(otkl)) > 5e-6 or r["planka"] != planka_nezavisimo(m, float(r[f"{s}_{POKAZ[0]}"])):
            raise Net(f"реестр: круг {r['krug']} хэш {r['hash']}: мера {r['mera']} / планка {r['planka']} не по показателям и целям")
        n += 1
    return f"{n} строк (включая круг 0): отклонения, мера, планка пересчитаны независимо; «честный» выведен из описания строки"


def sh_klyuchi(k):
    tek, podtv = KL.tekushchie_klyuchi(k.kesh), KL.chitat_podtverzhdeniya(Path(k.kesh) / "pereschet_klyuchej.csv")
    plohie = [f"реестр круг {r['krug']} {r['hash']}" for r in K.chitat_reestr(k.reestr)
              if not KL.klyuch_dejstvuet("test", r["hash"], r.get("klyuch_vhodov") or "", tek, podtv)]
    stroki = VD.chitat_tablicu(Path(k.tabl) / "m_validaciya.csv")
    plohie += [f"валидация круг {r['krug']} № {r['nomer']} {r['hash']}" for r in stroki
               if r["rezhim"] != "validaciya" or not KL.klyuch_dejstvuet("validaciya", r["hash"], r["klyuch_vhodov"], tek, podtv)]
    if plohie:
        raise Net(f"ключ входов не действует (пуст, чужой или не подтверждён пересчётом): {len(plohie)} строк, например {plohie[:3]}")
    return f"ключи действуют: test {tek['test']}, validaciya {tek['validaciya']}"


def sh_daty(k):
    iskhod = re.compile(r"\b(20\d\d-\d\d-\d\d)\b|\b(\d\d)\.(\d\d)\.(20\d\d)\b")
    n = 0
    for fajl in sorted(Path(k.tabl).glob("m_*.csv")):
        if not re.fullmatch(r"m_(krug\d+_varianty|pary|luchshij_po_tikeram|luchshij_parametry|validaciya|vybor_po_validacii)\.csv", fajl.name):
            continue
        for m in iskhod.finditer(fajl.read_text(encoding="utf-8")):
            d = m.group(1) or f"{m.group(4)}-{m.group(3)}-{m.group(2)}"
            if d > KONEC_PECHATI and d != "2026-01-01":
                raise Net(f"{fajl.name}: дата {d} позже {KONEC_PECHATI}")
            n += 1
    return f"дат просмотрено {n}, позже {KONEC_PECHATI} нет (2026-01-01 — дата переотбора, не данные)"


def sh_otchet(k):
    p = ROOT / "scripts/diap/m_otchet.py"
    if not p.exists():
        return "сборщика отчёта нет — шаг не применим"
    r = subprocess.run([sys.executable, str(p), "--check"], cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    if r.returncode:
        raise Net(f"m_otchet.py --check → код {r.returncode}: {(r.stdout + r.stderr).strip()[-300:]}")
    return "отчёт = пересборка"


def _pytest(*argumenty):
    r = subprocess.run([sys.executable, "-m", "pytest", "tests/diap", "-q", *argumenty, "-p", "no:cacheprovider"], cwd=ROOT,
                       capture_output=True, text=True, encoding="utf-8", env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    if r.returncode:
        raise Net(f"pytest → код {r.returncode}: {(r.stdout + r.stderr).strip()[-400:]}")
    return r.stdout.strip().splitlines()[-1]


def sh_pytest(k):
    """Быстрый прогон: тесты test_m_ без интеграционных (мутации в копии кода идут отдельным шагом)."""
    return _pytest("-k", "test_m_ and not integr")


def sh_pytest_integr(k):
    """Интеграционные тесты (маркер integr): мутации в копии кода, 25 запусков pytest, около двух минут."""
    return _pytest("-m", "integr")


SHAGI = [("сверка E1", sh_e1), ("реестр: только дополнение", sh_reestr), ("таблицы кругов: прежние байты", sh_prezhnie_tablicy),
         ("карточки против реестра", D2.sh_kartochki), ("реестр из частей", sh_iz_chastej),
         ("таблицы пересобираются побайтно", sh_tablicy), ("мера и планка", sh_mera), ("ключи входов", sh_klyuchi),
         ("подтверждения ключей", D2.sh_podtverzhdeniya), ("подтверждения ключей: выборочный пересчёт (долгий)", D2.sh_podtv_vyborochno),
         ("даты после 30.12.2025", sh_daty),
         ("круг 0: пять строк (долгий)", D2.sh_krug0), ("M1: таблицы (долгий)", M1.sh_m1_bystrye), ("M1: пересчёт (долгий)", M1.sh_m1_dolgie),
         ("устойчивость M7", D2.sh_ustojchivost), ("отчёт --check", sh_otchet), ("pytest -k test_m_ (быстрые)", sh_pytest),
         ("pytest integr (мутации)", sh_pytest_integr)]


def _alarm(signum, frame):
    raise TimeoutError("превышено время")


def vypolnit(imya, f, k, limit):
    """(ok, подробность): исключение шага — «НЕ OK» с текстом; лимит времени — SIGALRM (шаги идут в этом процессе)."""
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(int(limit))
    try:
        return True, f(k)
    except TimeoutError:
        return False, f"превышено время: больше {limit} с"
    except Exception as e:  # noqa: BLE001  причина шага печатается, не глотается
        return False, f"{type(e).__name__}: {e}"
    finally:
        signal.alarm(0)


def zapustit(shagi, k, limit=LIMIT_S):
    plohie = []
    for imya, f in shagi:
        t0 = time.time()
        ok, detal = vypolnit(imya, f, k, limit)
        print(f"{'OK' if ok else 'НЕ OK'}: {imya} ({detal}; {time.time() - t0:.0f} с)", flush=True)
        if not ok:
            plohie.append(imya)
    print("OK" if not plohie else f"НЕ OK: {', '.join(plohie)}")
    return 0 if not plohie else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--limit", type=int, default=LIMIT_S, help="секунд на один шаг")
    ap.add_argument("--tabl", default=str(T.TABL))
    ap.add_argument("--reestr", default=str(M.F_REESTR))
    ap.add_argument("--kesh", default=str(M.KESH_PO_UMOLCHANIYU))
    ap.add_argument("--shagi", default=None, help="только шаги, в названии которых есть одна из подстрок (через запятую)")
    ap.add_argument("--bez-pytest", action="store_true", help="без шага pytest (его гонит a_proverka.py отдельным шагом)")
    ap.add_argument("--bez-otcheta", action="store_true", help="без шага «отчёт --check» (отчёт собирает и сверяет свой лист)")
    ap.add_argument("--bez-dolgih", action="store_true", help="без шагов «долгий» (круг 0, M1) и «устойчивость» (быстрая цепочка a_proverka.py)")
    ap.add_argument("--processy", type=int, default=D2.PROCESSY, help="процессов пересчёта круга 0 и M1")
    a = ap.parse_args()
    sys.dont_write_bytecode = True
    ubrat = ("pytest",) * a.bez_pytest + ("отчёт",) * a.bez_otcheta + ("долгий", "устойчивость") * a.bez_dolgih
    shagi = [x for x in SHAGI if (not a.shagi or any(p in x[0] for p in a.shagi.split(","))) and not any(u in x[0] for u in ubrat)]
    raise SystemExit(zapustit(shagi, SimpleNamespace(tabl=a.tabl, reestr=a.reestr, kesh=a.kesh, processy=a.processy,
                                                     bystraya=a.bez_dolgih), a.limit))


if __name__ == "__main__":
    main()
