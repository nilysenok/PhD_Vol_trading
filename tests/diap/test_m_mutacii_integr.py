"""M6a: мутации в КОПИИ кода (замечания аналитика кода круга 2 и новые поля движка): копия scripts/diap и tests/diap во временном
каталоге, остальное (docs, data) — ссылками; в копии подкладывается ошибка в настоящий код, названные тесты обязаны упасть, а без
ошибки — пройти. Исходные файлы не меняются. Интеграционный (долгий): отбирается и ключом -k test_m_, и -k integr."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
Z, D, P = "tests/diap/test_m_krug3_zamechaniya.py", "tests/diap/test_m_krug3_dvizhok.py", "tests/diap/test_m_krug3_pereschet.py"
S = "scripts/diap/"
# (имя, замечание, файл, было, стало, [замена всех вхождений], тесты)
MUTACII = [
    ("А1 ключ статистик без комиссии", "А1", "m_otbor.py", "k = (s, t, a, b, comm)", "k = (s, t, a, b)", False, Z),
    ("А1 ключ статистик без стратегии", "А1", "m_otbor.py", "k = (s, t, a, b, comm)", "k = (t, a, b, comm)", False, Z),
    ("А3 из ключа убран m_kesh.py", "А3", "m_vhody.py", '"m_krug.py", "m_kesh.py", "l7_ocenka.py"', '"m_krug.py", "l7_ocenka.py"', False, Z),
    ("А3 из ключа убран исходный код стратегий и сетки", "А3", "m_vhody.py", 'sorted((PAPKA_KODA / PAPKA_LEGACY).glob("*.py"))',
     "[]", False, Z),
    ("А3 из ключа убраны файлы манифеста кэша", "А3", "m_vhody.py", "kod_kesha(papka_kesha).items()", "{}.items()", False, Z),
    ("А3 файлы манифеста — хэши манифеста, а не текущие", "А3", "m_vhody.py", "{p: sha(M.ROOT / p) for p in sorted(kod)}",
     "{p: kod[p] for p in sorted(kod)}", False, Z),
    ("А4 режим не входит в ключ", "А4", "m_vhody.py", '"rezhim": rezhim}', '"rezhim": "test"}', False, Z),
    ("А4 запись в реестр в режиме валидации разрешена", "А4", "m_reestr.py", '    if rezhim != "test":\n        raise',
     '    if rezhim == "nikogda":\n        raise', False, Z),
    ("А4 режим записи не выводится из кэша", "А4", "m_krug.py", "RE.rezhim_kesha(kesh)", '"test"', True, Z),
    ("А4 подстановка столбцов 2018–2021 без сверки ключей", "А4", "m_tablicy2.py", "KL.proverit_podstanovku(h, _stroka_reestra",
     "(lambda *a, **k: None)(h, _stroka_reestra", False, Z),
    ("А5 рабочий пула берёт даты теста в режиме валидации", "А5", "m_krug.py", "R.REZHIMY[rezhim], pereschitat)\n    return s, t",
     "None, pereschitat)\n    return s, t", False, Z),
    ("А5 рабочий пула не обрезает кэш по 31.12.2021", "А5", "m_krug.py",
     'return R.kesh_validacii(papka) if rezhim == "validaciya" else Kesh(papka)', "return Kesh(papka)", False, Z),
    ("А5 нижняя граница просадки 1e-9 вместо 1e-3", "А5", "m_yadro.py", "np.maximum(st[:, 3], 1e-3)", "np.maximum(st[:, 3], 1e-9)", False, Z),
    ("А5 год с 59 барами считается", "А5", "m_yadro.py", "if ycnt[k] >= 60.0:", "if ycnt[k] >= 59.0:", False, Z),
    ("А5 год с 60 барами не считается", "А5", "m_yadro.py", "if ycnt[k] >= 60.0:", "if ycnt[k] > 60.0:", False, Z),
    ("А5 столбец отклонений таблицы — чужой показатель", "А5", "m_tablicy2.py", 'float(r[f"otkl_{s}_{k}"]) for k in M.POKAZ',
     'float(r[f"otkl_{s}_sharpe_ew"]) for k in M.POKAZ', False, Z),
    ("А6 короткие позиции не считаются на последнем баре", "А6", "m_krug_tablicy.py", "pos[i - i0] != 0)", "pos[i - i0] > 0)", False, Z),
    ("А6 последний бар — первый после периода", "А6", "m_krug_tablicy.py", 'side="right")) - 1  #', 'side="right"))  #', False, Z),
    ("А7 строки «до Д-010» по правилу Д-010", "А7", "m_krug_tablicy.py", "    lu = luchshij_staroe(df)\n",
     "    lu = luchshij_po_strategii(df)\n", False, Z),
    ("В blok_obshchij: argmin вместо argmax", "В", "m_obshchij.py", "np.argmax(np.mean([_sredn(x, m3, (0, 1))",
     "np.argmin(np.mean([_sredn(x, m3, (0, 1))", False, D),
    ("В blok_obshchij: короткие окна входят в среднее", "В", "m_obshchij.py", "min_barov=30):", "min_barov=1):", False, D),
    ("В min_dolya_let: граница не включена", "В", "m_otbor.py", '>= v["min_dolya_let"])', '> v["min_dolya_let"])', False, D),
    ("А2 ключ заполняется без сверки", "А2", "m_pereschet.py", 'return stroka["pozicii_sovpali"] == "да" and float(stroka["maks_raznost"]) <= KL.DOPUSK',
     "return True", False, P),
    ("А2 позиции частей не сверяются", "А2", "m_pereschet.py", "    return all(a[t][0] == b[t][0] and np.array_equal(a[t][1], b[t][1]) for t in tikery)",
     "    return True", False, P),
    ("А2 показатели не сверяются", "А2", "m_pereschet.py", "r = max(r, abs(float(a) - float(b)) if a != \"\" else 0.0)",
     "r = max(r, 0.0)", False, P),
]


BAZA = {}


def _prochitat(p):
    return p.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def kopiya(tmp_path_factory):
    """Копия кода и тестов; docs, data и прочее — ссылками на исходные (читаются, не пишутся: тесты пишут в tmp_path)."""
    kor = tmp_path_factory.mktemp("mutacii")
    ignor = shutil.ignore_patterns("__pycache__", "*.pyc")
    for papka in ("scripts/diap", "tests/diap"):
        shutil.copytree(ROOT / papka, kor / papka, ignore=ignor)
    for x in ROOT.iterdir():
        if x.name not in ("scripts", "tests", ".git", ".claude", ".pytest_cache") and not (kor / x.name).exists():
            os.symlink(x, kor / x.name)
    return kor


def zapustit(kor, *testy):
    env = {**os.environ, "PYTHONPATH": ""}
    return subprocess.run([sys.executable, "-m", "pytest", *testy, "-x", "-q", "-p", "no:cacheprovider"], cwd=kor, env=env,
                          capture_output=True, text=True, timeout=900)


@pytest.mark.parametrize("imya,zam,fajl,bylo,stalo,vse,testy", MUTACII, ids=[m[0] for m in MUTACII])
def test_m_mutacii_integr_oshibka_lovitsya_tolko_na_mutacii(kopiya, imya, zam, fajl, bylo, stalo, vse, testy):
    cel = kopiya / S / fajl
    tekst = _prochitat(cel)
    n = tekst.count(bylo)
    assert n >= 1 and (vse or n == 1), f"{imya}: место ошибки в {fajl} найдено не однозначно ({n} вхождений)"
    if testy not in BAZA:  # без подложенной ошибки названные тесты проходят (один раз на файл тестов)
        BAZA[testy] = zapustit(kopiya, testy)
    assert BAZA[testy].returncode == 0, f"{imya}: без подложенной ошибки тест падает:\n{BAZA[testy].stdout[-800:]}"
    cel.write_text(tekst.replace(bylo, stalo), encoding="utf-8")
    try:
        r = zapustit(kopiya, testy)
    finally:
        cel.write_text(tekst, encoding="utf-8")
    assert r.returncode != 0, f"{imya}: ошибка в {fajl} не поймана тестами {testy}"
