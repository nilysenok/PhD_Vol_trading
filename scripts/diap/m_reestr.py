"""M6a: реестр попыток (только дополнение): столбцы, хэш описания, запись строки, перенос заголовка. Вынесено из m_otbor.py
без изменения поведения; m_otbor.py реэкспортирует имена (M.zapisat_reestr, M.hash_opisaniya, M.KOLONKI_REESTRA, ...).
Запись в реестр в режиме «годы до теста» запрещена на уровне функции записи: режим выводится из кэша (m_krug.rezhim_kesha),
а не из параметра, который никто не передаёт (замечание аналитика кода круга 2, п. 7)."""
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
F_REESTR = ROOT / "docs/plany/diap/reestr_popytok.csv"
POKAZ = ["sharpe_ew", "dohodnost_pct", "ekspoziciya_pct", "sdelok_vhodov_v_god", "prosadka_pct",
         "dolya_pribylnyh_dnej_pct"]
KOLONKI_REESTRA = (["data_vremya", "hash", "opisanie"] + [f"{s}_{k}" for s in ("S5", "S6") for k in POKAZ]
                   + [f"otkl_{s}_{k}" for s in ("S5", "S6") for k in POKAZ] + ["mera", "planka", "chestnyj", "krug"]
                   + ["strategiya", "klyuch_vhodov"])  # столбцы кругов 1 и 2 — только справа от прежних


def hash_opisaniya(v):
    return hashlib.sha256(json.dumps(v, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def chitat_reestr(put=F_REESTR):
    """Строки реестра (список словарей по заголовку файла) — единственная функция чтения реестра в коде движка и проверок."""
    with open(put, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _znacheniya_reestra(v, znach, otkl):
    """Шесть показателей и шесть отклонений на каждую стратегию; стратегия вне варианта — пустые поля."""
    sl = [v["strategiya"]] if v.get("strategiya") else ["S5", "S6"]
    z, o = [], []
    for s in ("S5", "S6"):
        i = sl.index(s) if s in sl else None
        z += [round(x, 6) for x in znach[s]] if i is not None else [""] * 6
        o += [round(x, 6) for x in otkl[6 * i:6 * i + 6]] if i is not None else [""] * 6
    return z + o


def rezhim_kesha(kesh):
    """«test» — кэш не обрезан; «validaciya» — кэш обрезан по 31.12.2021 (m_rezhim.kesh_validacii: Kesh.konec задан)."""
    return "test" if getattr(kesh, "konec", None) is None else "validaciya"


class PovtorKhesha(Exception):
    """Вариант уже стоит в реестре при другом ключе входов: вторая строка с тем же хэшем описания запрещена."""


class ZapisVRezhimeValidacii(Exception):
    """В режиме «годы до теста» запись в реестр попыток запрещена: валидация — не попытка на тестовом периоде."""


def razreshit_zapis(rezhim, put=F_REESTR):
    """Отказ ZapisVRezhimeValidacii, если режим не «test»; вызывается и до расчёта (m_krug.ocenit_i_zapisat, m_otbor.schitat), и в
    самой записи — запрет не зависит от того, кто вызвал."""
    if rezhim != "test":
        raise ZapisVRezhimeValidacii(f"режим {rezhim!r}: запись в {Path(put).name} запрещена")


def zapisat_reestr(v, znach, otkl, m, planka, krug, put=F_REESTR, klyuch="", rezhim="test", nomer=""):
    """Дополнение реестра попыток; строка с тем же хэшем описания уже есть — не дублирует (тот же ключ входов — (False, n); другой
    ключ — отказ PovtorKhesha: вторая строка с тем же хэшем делает шаг «реестр» красным навсегда, M9a, замечание 2). Возвращает
    (записано, число строк).
    Вариант одной стратегии (strategiya): показатели и отклонения другой пусты, мера и планка — стратегии.
    rezhim != "test" — отказ ZapisVRezhimeValidacii (до открытия файла). После строки дописывается печать реестра
    (m_pechat.py; nomer — номер варианта в карточке): расходящаяся печать — отказ до записи."""
    razreshit_zapis(rezhim, put)
    h = hash_opisaniya(v)
    put = Path(put)
    est = put.exists() and put.stat().st_size > 0
    stroki = chitat_reestr(put) if est else []
    if any(r["hash"] == h and (r.get("klyuch_vhodov") or "") == klyuch for r in stroki):
        return False, len(stroki)
    if any(r["hash"] == h for r in stroki):
        raise PovtorKhesha(f"{put.name}: вариант {h} уже в реестре при другом ключе входов; второй строки с тем же хэшем не бывает "
                           "(подтверждение ключа — m_pereschet.py --zapisat)")
    import m_pechat as PE  # печать прежних строк сверяется до записи новой: испорченный реестр дополнять нельзя
    plohie = PE.nesovpadeniya(stroki, PE.chitat(PE.put_pechati(put))) if stroki else []
    if plohie:
        raise PE.PechatNeSoshlas(f"{put.name}: реестр расходится с печатью, запись отказана: {'; '.join(plohie[:3])}")
    with open(put, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if not est:
            w.writerow(KOLONKI_REESTRA)
        w.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"), h, json.dumps(v, sort_keys=True, ensure_ascii=False)]
                   + _znacheniya_reestra(v, znach, otkl)
                   + [round(m, 6), planka, "да" if v.get("chestnyj", True) else "нет", krug, v.get("strategiya", ""), klyuch])
    PE.dopisat(put, str(nomer))
    return True, len(stroki) + 1
