"""M9a: мутации в КОПИИ кода к замечаниям 1–5, 7 и 8 аналитика кода круга 4 (`krugi/ch4_kod.md`). Тот же приём, что в
test_m_mutacii_integr.py (копия scripts/diap и tests/diap, подложенная ошибка в настоящий код, названные тесты обязаны упасть, а без
ошибки — пройти), список — свой: часть А (замечания 1–5, 7: тесты test_m_krug5_kod.py и тесты прежних кругов) и часть В (24 мутации,
выжившие в кругах 2–3: test_m_krug5_vyzhivshie.py; отчётные — test_m_krug5_vyzhivshie_otchet.py). Эквивалентные мутации — внизу:
для них тест подтверждает, что результат кода при мутации не меняется (объяснение в M9a_OTCHET.md). Интеграционный (долгий)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_m_mutacii_integr import BAZA, _prochitat, kopiya, zapustit  # noqa: E402,F401  (kopiya — фикстура модуля)

pytestmark = pytest.mark.integr
T = "tests/diap/"
K5, VZ, OTCH = T + "test_m_krug5_kod.py", T + "test_m_krug5_vyzhivshie.py", T + "test_m_krug5_vyzhivshie_otchet.py"
OB, PV, ZM = T + "test_m_krug2_oblochka.py", T + "test_m_krug4_povtor.py", T + "test_m_krug3_zamechaniya.py"
AP = T + "test_a_proverka.py"
# (имя, замечание, файл, было, стало, [замена всех вхождений], тесты — путь или кортеж путей)
MUTACII = [
    # --- А1: восстановленная часть побайтно равна удалённой ---
    ("А1 восстановление всегда пишет поле ключа", "А1", "m_vosstanov.py", "    return None if forma_soseda(pk) is None else (row.get(\"klyuch_vhodov\") or \"\")",
     "    return row.get(\"klyuch_vhodov\") or \"\"", False, K5),
    ("А1 форма уцелевших частей варианта не берётся", "А1", "m_vosstanov.py", "    if len(set(kl)) == 1:\n        return kl[0]\n", "    if False:\n        return kl[0]\n", False, K5),
    ("А1 часть без поля ключа получает поле", "А1", "m_krug.py", 'pole = {} if klyuch is None else {"klyuch": np.array(klyuch)}',
     'pole = {"klyuch": np.array(klyuch or "")}', False, K5),
    ("А1 формат части читается мимо chitat_chast (нет поля — пустая строка)", "А1", "m_krug.py",
     '"klyuch": str(z["klyuch"]) if "klyuch" in z.files else None}', '"klyuch": str(z["klyuch"]) if "klyuch" in z.files else ""}', False, K5),
    # --- А2: --pereschitat не дописывает вторую строку ---
    ("А2 реестр: второй хэш с другим ключом пишется", "А2", "m_reestr.py", "    if any(r[\"hash\"] == h for r in stroki):\n        raise PovtorKhesha",
     "    if False:\n        raise PovtorKhesha", False, K5),
    ("А2 круг: --pereschitat не отказывает", "А2", "m_krug.py", "        elif pereschitat:\n            raise V.OtkazVhodov(f\"вариант {n} {s} ({h}, круг",
     "        elif False:\n            raise V.OtkazVhodov(f\"вариант {n} {s} ({h}, круг", False, OB),
    ("А2 валидация: --pereschitat не отказывает", "А2", "m_validaciya.py", "        elif pereschitat:  # M9a", "        elif False:  # M9a", False, K5),
    # --- А3: быстрая проверка честна, полная пересчитывает выборку ---
    ("А3 быстрая проверка молчит о непроверенном", "А3", "m_proverka_dop.py", 'if getattr(k, "bystraya", False) else ""', 'if False else ""', False, K5),
    ("А3 выборка — первые строки, а не случайные", "А3", "m_proverka_dop.py", "return random.Random(zerno).sample(kandidaty, min(chislo, len(kandidaty)))",
     "return kandidaty[:chislo]", False, K5),
    ("А3 в выборке две строки вместо трёх", "А3", "m_proverka_dop.py", "CHISLO_VYBORKI = 3", "CHISLO_VYBORKI = 2", False, K5),
    ("А3 зерно — не дата запуска", "А3", "m_proverka_dop.py", 'return getattr(k, "zerno", None) or int(date.today().strftime("%Y%m%d"))',
     'return getattr(k, "zerno", None) or 1', False, K5),
    ("А3 выборочный пересчёт не сверяет хэши", "А3", "m_proverka_dop.py",
     'if not P.sovpalo(n) or (n["hash_pokazatelej"], n["hash_pozicij"]) != (z["hash_pokazatelej"], z["hash_pozicij"]):', "if False:", False, K5),
    ("А3 a_proverka без m_otchet --check", "А3", "a_proverka.py", '            ("m_otchet --check", [py, f"{s}/m_otchet.py", "--check"]),\n', "", False, AP),
    ("А3 a_proverka без m_ustojch --check", "А3", "a_proverka.py", '            ("m_ustojch --check", [py, f"{s}/m_ustojch.py", "--check"]),\n', "", False, AP),
    # --- А4: мера круга 0 и «честный» независимо ---
    ("А4 «честный» из столбца, а не из описания", "А4", "m_proverka.py", '    if r["chestnyj"] != vyveden:', "    if False:", False, K5),
    ("А4 «честный» выводится: потолок считается честным", "А4", "m_proverka.py", 'return not ("potolok" in v or "konfiguracii" in v or v.get("nechestnoe_okno"))',
     'return not (v.get("nechestnoe_okno"))', False, K5),
    ("А4 круг 0: отклонения не сверяются", "А4", "m_proverka.py", "    if any(abs(a - b) > 5e-6 for a, b in zip(zapisano, otkl)):", "    if False:", False, K5),
    ("А4 круг 0: планка не сверяется", "А4", "m_proverka.py", ' or r["planka"] != planka_nezavisimo(max(otkl), sharpe):', ":", False, K5),
    ("А4 круг 0: мера не сверяется", "А4", "m_proverka.py", '    if abs(float(r["mera"]) - max(otkl)) > 5e-6', "    if False", False, K5),
    # --- А5: печать закреплена вне себя ---
    ("А5 печать на HEAD не сверяется", "А5", "m_proverka.py", "    if plohie:\n        raise Net(f\"печать расходится с коммитом HEAD", "    if False:\n        raise Net(f\"печать расходится с коммитом HEAD", False, K5),
    ("А5 строки печати HEAD, удалённые из нынешней, не замечаются", "А5", "m_pechat.py", "    if len(head) > len(pechat):", "    if False:", False, K5),
    ("А5 строка печати HEAD сверяется не по всем столбцам", "А5", "m_pechat.py", "              for k, v in h.items() if i <= len(pechat) and pechat[i - 1].get(k) != v][:5]",
     "              for k, v in h.items() if False][:5]", False, K5),
    ("А5 круг с карточкой K<N>.md без круга не красный", "А5", "m_proverka_dop.py", "    if objavleny - (kart & reestr & tabl):", "    if False:", False, K5),
    ("А5 печать: перечень столбцов не из строки печати", "А5", "m_pechat.py", "sha_stroki(r, stolbcy_stroki(p))", "sha_stroki(r)", False, K5),
    ("А5 строки без перечня считаются по нынешним столбцам", "А5", "m_pechat.py", "else list(STOLBCY_M8A)\n\n\ndef sha_stroki", "else tekushchie_stolbcy()\n\n\ndef sha_stroki", False, K5),
    # --- В: 24 выживших (test_m_krug5_vyzhivshie.py) ---
    ("В1 кэш режима не проверяется на обрезку", "В", "m_rezhim.py", "    if kesh.konec is None or kesh.konec > DATA_OTSECHKI.to_datetime64():", "    if False:", False, VZ),
    ("В2 блок: ничья — последняя точка", "В", "m_blok.py", "int(np.argmax(srednee))", "int(len(srednee) - 1 - np.argmax(srednee[::-1]))", False, VZ),
    ("В3 блок: сумма вместо среднего", "В", "m_blok.py", "summa / np.maximum(chislo, 1)", "summa", False, VZ),
    ("В4 блок: среднее Шарпа без маски", "В", "m_blok.py", "return float(sh[maska].mean())", "return float(sh.mean())", False, VZ),
    ("В5 состав: медиана по бумагам задачи", "В", "m_otbor.py", "vse = kesh.tikery if (po_srednemu or obshchij) else tikery", "vse = tikery", False, VZ),
    ("В6 разные ряды: короткие окна участвуют", "В", "m_otbor.py", "tik = [t for t, (a, b) in okna.items() if b - a >= MIN_BAROV_OKNA]\n    pi = {t: kesh.poz(s, t) for t in tik}",
     "tik = [t for t, (a, b) in okna.items()]\n    pi = {t: kesh.poz(s, t) for t in tik}", False, VZ),
    ("В7 прошлые круги включают свой", "В", "m_tablicy2.py", 'vse[vse["krug"] < krug]', 'vse[vse["krug"] <= krug]', False, VZ),
    ("В8 параметры: хвост 2026 печатается", "В", "m_tablicy2.py", "        if pd.Timestamp(data) > O.P1_END:\n            continue\n", "", False, VZ),
    ("В9 подтверждение без режима", "В", "m_klyuchi.py", 'r["rezhim"] == rezhim and r["hash"] == h', 'r["hash"] == h', False, VZ),
    ("В10 подтверждение без старого ключа", "В", "m_klyuchi.py", 'and r["staryj_klyuch"] == staryj and', "and", False, VZ),
    ("В11 карточка: строка реестра без описания", "В", "m_proverka_dop.py", 'if (r["hash"], r["strategiya"]) not in {(h, s) for _, s, _, h in spisok}:', "if False:", False, VZ),
    ("В12 восстановление: входы валидации не сверяются", "В", "m_vosstanov.py", '    if rezhim != "test" and vhodov != int(row["vhodov_vsego"]):', "    if False:", False, VZ),
    ("В13 восстановление: допуск 1e-2", "В", "m_vosstanov.py", "if round(float(znach[k]), 6) != round(float(hranitsya[k]), 6)]",
     "if abs(float(znach[k]) - float(hranitsya[k])) > 1e-2]", False, VZ),
    ("В14 сделки: доход всего ≥ 0", "В", "m_ustojch_sdelki.py", "    if vsego > 0:\n", "    if vsego >= 0:\n", False, VZ),
    ("В15 сделки: прибыльная при нулевом доходе", "В", "m_ustojch_sdelki.py", '(tr["rezultat"] > 0).mean()', '(tr["rezultat"] >= 0).mean()', False, VZ),
    ("В16 сделки: две сделки не дают «без двух»", "В", "m_ustojch_sdelki.py", "    if len(tr) >= 2:\n", "    if len(tr) > 2:\n", False, VZ),
    ("В17 сделки: обнуление без последнего бара", "В", "m_ustojch_sdelki.py", '(d2["date"] <= pd.Timestamp(r.posl_den))', '(d2["date"] < pd.Timestamp(r.posl_den))', False, VZ),
    ("В24 валидация обратных объёмов без среза по 31.12.2021", "В", "m_obratnye_vol.py", 'd = tabl[tabl["date"] <= R.KONEC_OCENKI]', "d = tabl", False, VZ),
    # --- В, отчётные ---
    ("В18 отчёт: мера не равна наибольшему отклонению", "В", "m_otchet_chtenie.py", 'if abs(max(v["otkl"].values()) - v["mera"]) > Decimal("0.00001"):', "if False:", False, OTCH),
    ("В19 отчёт: база не круга 1 (правило)", "В", "m_otchet_pravilo.py", 'b["krug"] == 1 and b["nomer"] == 1', 'b["nomer"] == 1', False, OTCH),
    ("В20 отчёт: база не круга 1 (главное)", "В", "m_otchet_glavnoe.py", 'b["krug"] == 1 and b["nomer"] == 1', 'b["nomer"] == 1', False, OTCH),
    ("В21 отчёт: «формально» при ровно десятой части цели", "В", "m_itog_fakty.py", "    if e < c * DOLYA_CELI_EKSPOZICII:", "    if e <= c * DOLYA_CELI_EKSPOZICII:", False, OTCH),
    ("В22 отчёт: «мера ниже 100 %» при ровно 100 %", "В", "m_itog_fakty.py", 'lambda v: v["mera"] < 1)', 'lambda v: v["mera"] <= 1)', False, OTCH),
    ("В23 отчёт: из хэша журнала убрана цитата решения", "В", "m_otchet_prilozhenie.py", ' + [Z.tsitata_resheniya(ctx) or ""]', "", False, OTCH),
]
# Эквивалентные мутации: тест (тот же файл) проходит и на мутации — результат кода не меняется (обоснование — в отчёте).
EKVIVALENTNYE = [
    ("Э1 карточка: номер реестра против карточки сверяется ещё раз", "В", "m_proverka_dop.py",
     'if p is not None and p["nomer"] and po_nomeru.get((p["nomer"], r["strategiya"])) != r["hash"]:', "if False:", False, VZ),
]


def _zapustit(kor, testy):
    return zapustit(kor, *([testy] if isinstance(testy, str) else list(testy)))


@pytest.mark.parametrize("imya,zam,fajl,bylo,stalo,vse,testy", MUTACII, ids=[m[0] for m in MUTACII])
def test_m_mutacii_krug5_integr_oshibka_lovitsya_tolko_na_mutacii(kopiya, imya, zam, fajl, bylo, stalo, vse, testy):
    cel = kopiya / "scripts/diap" / fajl
    tekst = _prochitat(cel)
    n = tekst.count(bylo)
    assert n >= 1 and (vse or n == 1), f"{imya}: место ошибки в {fajl} найдено не однозначно ({n} вхождений)"
    if testy not in BAZA:  # без подложенной ошибки названные тесты проходят (один раз на файл тестов)
        BAZA[testy] = _zapustit(kopiya, testy)
    assert BAZA[testy].returncode == 0, f"{imya}: без подложенной ошибки тест падает:\n{BAZA[testy].stdout[-800:]}"
    cel.write_text(tekst.replace(bylo, stalo), encoding="utf-8")
    try:
        r = _zapustit(kopiya, testy)
    finally:
        cel.write_text(tekst, encoding="utf-8")
    assert r.returncode != 0, f"{imya}: ошибка в {fajl} не поймана тестами {testy}"


@pytest.mark.parametrize("imya,zam,fajl,bylo,stalo,vse,testy", EKVIVALENTNYE, ids=[m[0] for m in EKVIVALENTNYE])
def test_m_mutacii_krug5_integr_ekvivalentnaya_mutaciya_ne_menyaet_rezultat(kopiya, imya, zam, fajl, bylo, stalo, vse, testy):
    cel = kopiya / "scripts/diap" / fajl
    tekst = _prochitat(cel)
    assert tekst.count(bylo) == 1, imya
    cel.write_text(tekst.replace(bylo, stalo), encoding="utf-8")
    try:
        r = _zapustit(kopiya, testy)
    finally:
        cel.write_text(tekst, encoding="utf-8")
    assert r.returncode == 0, f"{imya}: мутация не эквивалентна — тесты падают:\n{r.stdout[-800:]}"
