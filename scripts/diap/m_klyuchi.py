"""M6a: ключи входов строк реестра и таблицы валидации против ТЕКУЩИХ входов; подтверждения пересчётом.
Строка реестра (режим test) и строка m_validaciya.csv (режим validaciya) посчитаны при входах, ключ которых записан в строке.
Ключ строки действует, если он равен текущему ключу своего режима, ЛИБО строка пересчитана текущим кодом во временный каталог и
совпала (m_pereschet.py, допуск 1e-6, позиции побайтно) — тогда в vyhod/m/pereschet_klyuchej.csv лежит подтверждение
«старый ключ → текущий». Подстановка столбцов _2018_2021 в таблицу круга разрешена, только если действуют ключи обеих строк
(оба расчёта на одних и тех же текущих входах); иначе отказ OtkazVhodov с именами ключей. Файл вне ключа входов."""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import m_otbor as M  # noqa: E402
import m_vhody as V  # noqa: E402

PUT = M.KESH_PO_UMOLCHANIYU / "pereschet_klyuchej.csv"
KOLONKI = ["rezhim", "krug", "nomer", "strategiya", "hash", "staryj_klyuch", "tekushchij_klyuch", "maks_raznost",
           "pozicii_sovpali", "data"]
DOPUSK = 1e-6


def chitat_podtverzhdeniya(put=PUT):
    if not Path(put).exists():
        return []
    with open(put, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def zapisat_podtverzhdeniya(stroki, put=PUT):
    """Перезапись файла подтверждений (производный файл: строки накапливаются прогонами m_pereschet.py)."""
    with open(put, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, KOLONKI)
        w.writeheader()
        w.writerows(stroki)


def tekushchie_klyuchi(papka_kesha=None, stavka=None):
    """{test: ключ, validaciya: ключ} при текущих входах (ставка, цели, манифест, код, режим)."""
    return {r: V.klyuch(V.vhody(papka_kesha, stavka, rezhim=r)) for r in ("test", "validaciya")}


def podtverzhden(podtv, rezhim, h, staryj, tekushchij):
    """Есть подтверждение пересчётом: «старый ключ → текущий» для варианта h в режиме rezhim, показатели совпали (≤ 1e-6)."""
    return any(r["rezhim"] == rezhim and r["hash"] == h and r["staryj_klyuch"] == staryj and r["tekushchij_klyuch"] == tekushchij
               and r["pozicii_sovpali"] == "да" and float(r["maks_raznost"]) <= DOPUSK for r in podtv)


def klyuch_dejstvuet(rezhim, h, klyuch, tek, podtv):
    """Ключ строки равен текущему ключу режима или подтверждён пересчётом текущим кодом (пустой ключ — не действует)."""
    return bool(klyuch) and (klyuch == tek[rezhim] or podtverzhden(podtv, rezhim, h, klyuch, tek[rezhim]))


def proverit_podstanovku(h, klyuch_reestra, klyuch_validacii, tek, podtv, imya=""):
    """Отказ OtkazVhodov, если ключ строки реестра или строки валидации не действует при текущих входах."""
    plohie = [f"{r}: {k or 'пусто'}" for r, k in (("реестр (test)", klyuch_reestra), ("валидация", klyuch_validacii))
              if not klyuch_dejstvuet("test" if r.startswith("реестр") else "validaciya", h, k, tek, podtv)]
    if plohie:
        raise V.OtkazVhodov(f"{imya or h}: подстановка столбцов 2018–2021 отказана, ключ входов не действует при текущих входах "
                            f"(test {tek['test']}, validaciya {tek['validaciya']}): {'; '.join(plohie)}")
