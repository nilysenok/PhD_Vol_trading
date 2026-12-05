"""M3: ключ входов варианта (правило Д5 `dannye.md`): SHA-256 ставки, целей, манифеста кэша и файлов кода движка.
Готовность варианта — по хэшу описания И ключу входов. Смена входа при уже посчитанном варианте — отказ OtkazVhodov с
названием изменившегося входа; пересчёт — только явным ключом (`--pereschitat`), старая строка реестра остаётся."""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import m_otbor as M  # noqa: E402

# Файлы кода, от которых зависят числа: отбор, ядро, чтение кэша, новые рычаги, режим 2018–2021, прогон и оценка (позиции →
# показатели). Построители таблиц (m_krug_tablicy, m_tablicy2, m_vybor, m_validaciya) чисел реестра не меняют и в ключ не входят.
KOD_DVIZHKA = ("m_otbor.py", "m_yadro.py", "m_chtenie.py", "m_blok.py", "m_rezhim.py", "m_vhody.py", "m_krug.py",
               "l7_ocenka.py", "a_obshchee.py", "l2_yadro.py", "l2_vesa.py")
PAPKA_KODA = Path(__file__).resolve().parent


class OtkazVhodov(Exception):
    """Вход изменился при уже посчитанном варианте: расчёт отказан."""


def sha(put):
    return hashlib.sha256(Path(put).read_bytes()).hexdigest() if put and Path(put).exists() else "нет файла"


def fajly_stavki(fajl=None):
    """Файлы, из которых M.stavka_klyuchevaya строит ряд: --stavka / ряд ветки; иначе ряд владельца и шаги после 27.10.2025."""
    if fajl or M.F_STAVKA_VETKI.exists():
        return [Path(fajl or M.F_STAVKA_VETKI)]
    return [Path(M.Y.RATE_VLADELEC), M.F_STAVKA_KR]


def vhody(papka_kesha=None, stavka=None, celi=M.F_CELI, kod=KOD_DVIZHKA):
    """{имя входа: sha256}: stavka (по файлам), celi, manifest (манифест кэша хранит хэши рядов, позиций и кода сборки кэша),
    kod/<файл> — файлы кода движка (нет файла — «нет файла»)."""
    st = [sha(f) for f in fajly_stavki(stavka)]
    d = {"stavka": st[0] if len(st) == 1 else hashlib.sha256("".join(st).encode()).hexdigest(), "celi": sha(celi),
         "manifest": sha(Path(papka_kesha) / "manifest.json") if papka_kesha else "кэш в памяти"}
    d.update({f"kod/{f}": sha(PAPKA_KODA / f) for f in kod})
    return d


def klyuch(vh):
    return hashlib.sha256(json.dumps(vh, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def izmenilos(staroe, novoe):
    """Имена входов, чьи хэши различаются (вход, которого нет с одной из сторон, тоже считается изменившимся)."""
    return sorted(k for k in set(staroe) | set(novoe) if staroe.get(k) != novoe.get(k))


def proverit(staroe, novoe, imya):
    """Отказ, если входы варианта `imya` изменились; staroe — {имя: sha} при расчёте, novoe — текущие."""
    razn = izmenilos(staroe, novoe)
    if razn:
        raise OtkazVhodov(f"{imya}: изменились входы: {', '.join(razn)}; пересчёт — только явным ключом --pereschitat "
                          "(в реестр пишется новая строка с новым ключом входов, старая остаётся)")
