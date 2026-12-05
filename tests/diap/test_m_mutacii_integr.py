"""M6a: мутации в КОПИИ кода (замечания аналитика кода круга 2 и новые поля движка): копия scripts/diap и tests/diap во временном
каталоге, остальное (docs, data) — ссылками; в копии подкладывается ошибка в настоящий код, названные тесты обязаны упасть, а без
ошибки — пройти. Исходные файлы не меняются. Интеграционный (долгий): отбирается и ключом -k test_m_, и -k integr."""
import os
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

import pytest

warnings.filterwarnings("ignore", category=pytest.PytestUnknownMarkWarning)  # маркер без conftest.py (хук запрещает правку конфига тестов)
pytestmark = pytest.mark.integr  # M8a: маркер; `m_proverka.py` гоняет его отдельным шагом (-m integr); имя файла тоже содержит «integr»
ROOT = Path(__file__).resolve().parents[2]
Z, D, P = "tests/diap/test_m_krug3_zamechaniya.py", "tests/diap/test_m_krug3_dvizhok.py", "tests/diap/test_m_krug3_pereschet.py"
Q1, Q2, Q3 = ("tests/diap/test_m_krug4_povtor.py", "tests/diap/test_m_krug4_proverka.py", "tests/diap/test_m_krug4_krug0.py")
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
    ("А2 ключ заполняется без сверки", "А2", "m_pereschet.py", "        and float(stroka[\"maks_raznost\"]) <= KL.DOPUSK", "        or True", False, P),
    ("А2 позиции частей не сверяются", "А2", "m_pereschet.py", "    return all(a[t][0] == b[t][0] and np.array_equal(a[t][1], b[t][1]) for t in tikery)",
     "    return True", False, P),
    ("А2 показатели не сверяются", "А2", "m_pereschet.py", "r = max(r, abs(float(a) - float(b)) if a != \"\" else 0.0)",
     "r = max(r, 0.0)", False, P),
    # M8a: замечания 1–8 аналитика кода круга 3 (тесты — файлы test_m_krug4_*.py)
    ("М8а-1 в файл части попадает время запуска", "1", "m_krug.py", "**pole)\n    tmp.replace",
     "**pole, t=np.array(__import__('time').time()))\n    tmp.replace", False, Q1),  # M9a: поле ключа — в словаре pole
    ("М8а-1 повтор не читает подтверждения пересчётом", "1", "m_klyuchi.py", "return bool(klyuch) and (klyuch == tek[rezhim] or podtverzhden(podtv, rezhim, h, klyuch, tek[rezhim]))",
     "return bool(klyuch) and klyuch == tek[rezhim]", False, Q1),
    ("М8а-1 пустой ключ считается действующим", "1", "m_klyuchi.py", "return bool(klyuch) and (klyuch ==", "return (klyuch ==", False, Q1),
    ("М8а-1 восстановление без сверки со строкой", "1", "m_vosstanov.py", "        if plohie:\n            raise VosstanovlenieRashoditsya",
     "        if False:\n            raise VosstanovlenieRashoditsya", False, Q1),
    ("М8а-1 восстановленная часть — с текущим ключом", "1", "m_vosstanov.py", "kl_chasti = klyuch_chastej(pk, h, kesh.tikery, row)",
     "kl_chasti = kl", False, Q1),
    ("М8а-2 печать: изменённый столбец не замечается", "2", "m_pechat.py", 'elif sha != p["sha_stroki"]:', "elif False:", False, Q2),
    ("М8а-2 печать: цепочка не сверяется", "2", "m_pechat.py", 'elif cepochka(pred, p["sha_stroki"], p["krug"], p["nomer"]) != p["cepochka"] or p["nomer_stroki"] != str(i):',
     "elif False:", False, Q2),
    ("М8а-2 запись в реестр при испорченной печати", "2", "m_reestr.py", "    if plohie:\n        raise PE.PechatNeSoshlas",
     "    if False:\n        raise PE.PechatNeSoshlas", False, Q2),
    ("М8а-2 дописывание печати без сверки прежних строк", "2", "m_pechat.py", "    if plohie:\n        raise PechatNeSoshlas(f\"{Path(put_reestr).name}: реестр расходится",
     "    if False:\n        raise PechatNeSoshlas(f\"{Path(put_reestr).name}: реестр расходится", False, Q2),
    ("М8а-2 m_proverka не сверяет реестр с печатью", "2", "m_proverka.py", "    plohie = PE.nesovpadeniya(tek, pechat)\n    if plohie:",
     "    plohie = []\n    if plohie:", False, Q2),
    ("М8а-2 построение печати без сверки с HEAD", "2", "m_pechat.py", "if i >= len(stroki) or any(", "if False and any(", False, Q2),
    ("М8а-3 карточка: обмен номеров не замечается", "3", "m_proverka_dop.py", 'if p is not None and p["nomer"] != nom:', "if False:", False, Q2),
    ("М8а-3 карточка: изменённое описание не замечается", "3", "m_proverka_dop.py", "            if h not in v_reestre:", "            if False:", False, Q2),
    ("М8а-3 карточка: круги не сверяются", "3", "m_proverka_dop.py", "    if not (kart == reestr == tabl):", "    if False:", False, Q2),
    ("М8а-3 карточка: хэш в таблице круга не сверяется", "3", "m_proverka_dop.py", 'if po_celomu.get((int(t["nomer"]), t["strategiya"])) != t["hash"]:',
     "if False:", False, Q2),
    ("М8а-4 E1 не сверяется", "4", "m_proverka.py", '        K.sverka_e1("K1", 1, k.reestr)', "        pass", False, Q2),
    ("М8а-4 реестр из частей: показатели не сверяются", "4", "m_proverka.py", "            if round(float(row[kol]), 6) != float(r[f\"{s}_{kol}\"]):",
     "            if False:", False, Q2),
    ("М8а-4 пересборка таблиц не сравнивается", "4", "m_proverka.py", "    plohie = PS.raskhozhdeniya(tekst, k.tabl)\n    if plohie:",
     "    plohie = []\n    if plohie:", False, Q2),
    ("М8а-4 допуск меры 5e-6 → 5e-1", "4", "m_proverka.py", 'if abs(float(r["mera_strategii"]) - max(otkl)) > 5e-6:',
     'if abs(float(r["mera_strategii"]) - max(otkl)) > 5e-1:', False, Q2),
    ("М8а-5 подтверждение: хэш показателей не сверяется", "5", "m_proverka_dop.py", 'if p["hash_pokazatelej"] != KL.hash_pokazatelej(znach):',
     "if False:", False, Q2),
    ("М8а-5 подтверждение: хэш позиций не сверяется", "5", "m_proverka_dop.py", "            if hp != p[\"hash_pozicij\"]:", "            if False:", False, Q2),
    ("М8а-5 подтверждение: «совпало» не проверяется", "5", "m_proverka_dop.py", "        if not P.sovpalo(p) or p[\"tekushchij_klyuch\"] != tek[rezhim]:",
     "        if False:", False, Q2),
    ("М8а-5 подтверждение: нет строки реестра — не ошибка", "5", "m_proverka_dop.py", "        r = _istochnik(k, rezhim, p)",
     "        r = _istochnik(k, rezhim, p) if False else None\n        continue", False, Q2),
    ("М8а-6 круг 0: разность не проверяется", "6", "m_proverka_dop.py", "    plohie = [(h, imya, r) for h, imya, r in itog if not r <= KL.DOPUSK]",
     "    plohie = []", False, Q3),
    ("М8а-6 круг 0: число строк не проверяется", "6", "m_proverka_dop.py", "    if len(itog) != ozhidalos:", "    if False:", False, Q3),
    ("М8а-6 таблицы M1: допуск 1e-6 → 1", "6", "m_proverka_m1.py", "if not raznost <= DOPUSK or", "if not raznost <= 1.0 or", False, Q3),
    ("М8а-6 таблицы M1: текстовые столбцы не сверяются", "6", "m_proverka_m1.py", "        elif not (a[c].astype(str).values == b[c].astype(str).values).all():",
     "        elif False:", False, Q3),
    ("М8а-7 устойчивость: пара вариантов не сверяется", "7", "m_proverka_dop.py", "        if est != ozhidaemye:", "        if False:", False, Q3),
    ("М8а-7 устойчивость: --check не запускается", "7", "m_proverka_dop.py", "    if r.returncode:\n        raise Net(f\"m_ustojch.py --check",
     "    if False:\n        raise Net(f\"m_ustojch.py --check", False, Q3),
    ("М8а-7 устойчивость: m_pary не сверяется с таблицами", "7", "m_proverka_dop.py", "        if int(vse_pary[f\"nomer_{s}\"]) != int(lu[s][\"nomer\"]):",
     "        if False:", False, Q3),
    ("М8а-Б Шарп при обратных волатильности — равные веса", "Б", "m_obratnye_vol.py", '["sharpe_pechat"])', '["sharpe_ew"])', False, Q3),
    ("М8а-Б в 2018–2021 берётся Шарп равных весов", "Б", "m_obratnye_vol.py", "return float(Y.metrics(portfel_pechat(s, d, rf, god))[\"sharpe\"])",
     'return float(R.pokazateli_validacii(tabl, rf)["sharpe_ew"])', False, Q3),
    ("М8а-Б у S6 считается Шарп", "Б", "m_obratnye_vol.py", 'if s != "S5":', 'if s == "nikogda":', True, Q3),
    ("М8а-К4 пара круга без S5 не берёт прошлые круги", "К4", "m_krug_tablicy.py", 'if otsutstvuet and krug != "все" else None', "if False else None", False, Q3),
    ("М8а-К4 пара круга берёт и будущие круги", "К4", "m_krug_tablicy.py", 'return vse[vse["krug"].astype(int) < int(krug)]',
     'return vse[vse["krug"].astype(int) != int(krug)]', False, Q3),
    ("М8а-8 маркер integr убран", "8", "../../tests/diap/test_m_mutacii_integr.py", "\npytestmark = pytest.mark.integr", "\npass", False, Q3),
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
