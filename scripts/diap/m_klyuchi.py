"""M6a/M8a: ключи входов строк реестра и таблицы валидации против ТЕКУЩИХ входов; подтверждения пересчётом.
Строка реестра (режим test) и строка m_validaciya.csv (режим validaciya) посчитаны при входах, ключ которых записан в строке.
Ключ строки действует, если он равен текущему ключу своего режима, ЛИБО строка пересчитана текущим кодом во временный каталог и
совпала (m_pereschet.py, допуск 1e-6, позиции побайтно) — тогда в vyhod/m/pereschet_klyuchej.csv лежит подтверждение
«старый ключ → текущий». Это единственное определение «ключ действует»: им пользуются повтор круга (m_krug.py), режим валидации
(m_validaciya.py), подстановка столбцов 2018–2021 и проверка цепочки (m_proverka.py). Подтверждение несёт хэш показателей строки
и хэш позиций частей на момент пересчёта (M8a, замечание 5): строка, дописанная руками, проверкой отвергается.
Подстановка столбцов _2018_2021 в таблицу круга разрешена, только если действуют ключи обеих строк; иначе отказ OtkazVhodov.
Файл вне ключа входов."""
import csv
import hashlib
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import m_otbor as M  # noqa: E402
import m_vhody as V  # noqa: E402

PUT = M.KESH_PO_UMOLCHANIYU / "pereschet_klyuchej.csv"
KOLONKI = ["rezhim", "krug", "nomer", "strategiya", "hash", "staryj_klyuch", "tekushchij_klyuch", "maks_raznost",
           "pozicii_sovpali", "data", "hash_pokazatelej", "hash_pozicij"]
DOPUSK = 1e-6
NE_HRANYATSYA = "не хранятся"  # позиции круга 0 не лежат на диске: сверяются только показатели


def put_podtverzhdenij(pk):
    """Файл подтверждений рядом с папкой круга: …/krugN → …/pereschet_klyuchej.csv, …/validaciya/krugN → то же в корне кэша."""
    p = Path(pk).parent
    return (p.parent if p.name == "validaciya" else p) / "pereschet_klyuchej.csv"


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


def hash_pokazatelej(znach):
    """Хэш показателей строки (реестра, валидации, круга 0): числа — по шесть знаков, как в файлах; пустое поле остаётся пустым."""
    return hashlib.sha256("|".join("" if str(x) == "" else f"{float(x):.6f}" for x in znach).encode()).hexdigest()[:16]


def hash_pozicij(pk, h, tikery):
    """Хэш позиций частей варианта (бумага, первый бар, позиции) по файлам на диске — без поля ключа и без байтов zip."""
    import m_krug as K  # формат файла части читает одна функция (K.chitat_chast)
    sha = hashlib.sha256()
    for t in tikery:
        c = K.chitat_chast(pk, h, t)
        sha.update(f"{t}|{c['i0']}|".encode() + np.asarray(c["pos"], dtype=np.int8).tobytes())
    return sha.hexdigest()[:16]


def tekushchie_klyuchi(papka_kesha=None, stavka=None):
    """{test: ключ, validaciya: ключ} при текущих входах (ставка, цели, манифест, код, режим)."""
    return {r: V.klyuch(V.vhody(papka_kesha, stavka, rezhim=r)) for r in ("test", "validaciya")}


def podtverzhden(podtv, rezhim, h, staryj, tekushchij):
    """Есть подтверждение пересчётом: «старый ключ → текущий» для варианта h в режиме rezhim, показатели совпали (≤ 1e-6)."""
    return any(r["rezhim"] == rezhim and r["hash"] == h and r["staryj_klyuch"] == staryj and r["tekushchij_klyuch"] == tekushchij
               and (r["pozicii_sovpali"] == "да" or (r["krug"] == "0" and r["pozicii_sovpali"] == NE_HRANYATSYA))
               and float(r["maks_raznost"]) <= DOPUSK for r in podtv)


def klyuch_dejstvuet(rezhim, h, klyuch, tek, podtv):
    """Ключ строки равен текущему ключу режима или подтверждён пересчётом текущим кодом (пустой ключ — не действует)."""
    return bool(klyuch) and (klyuch == tek[rezhim] or podtverzhden(podtv, rezhim, h, klyuch, tek[rezhim]))


def gotov_po_klyuchu(rezhim, h, klyuchi_strok, tek, podtv):
    """Вариант h готов к повтору без счёта и без отказа: среди ключей его строк есть действующий (общий вход m_krug.py,
    m_validaciya.py и m_proverka.py — одно определение)."""
    return any(klyuch_dejstvuet(rezhim, h, k, tek, podtv) for k in klyuchi_strok)


def proverit_podstanovku(h, klyuch_reestra, klyuch_validacii, tek, podtv, imya=""):
    """Отказ OtkazVhodov, если ключ строки реестра или строки валидации не действует при текущих входах."""
    plohie = [f"{r}: {k or 'пусто'}" for r, k in (("реестр (test)", klyuch_reestra), ("валидация", klyuch_validacii))
              if not klyuch_dejstvuet("test" if r.startswith("реестр") else "validaciya", h, k, tek, podtv)]
    if plohie:
        raise V.OtkazVhodov(f"{imya or h}: подстановка столбцов 2018–2021 отказана, ключ входов не действует при текущих входах "
                            f"(test {tek['test']}, validaciya {tek['validaciya']}): {'; '.join(plohie)}")
