"""Сборка правленой копии описания моделей главы 2 (CH2_MODELI_R12.md) и таблицы «было -> стало».

python3 build.py          — записать выходы в GL2/
python3 build.py --check  — собрать в памяти и сверить с диском; ничего не писать
"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib  # noqa: E402
from lib import G, GL2, HS, MODELS, Reg, jload, manifest, m17dev, pick, rcsv, text  # noqa: E402

MNAME = {"HAR-J": "HAR-J", "XGBoost": "XGBoost", "LightGBM": "LightGBM"}
DIM = {"FEAT": "сокращение набора признаков", "DAILY": "исключение дневного члена",
       "TREES": "сокращение числа деревьев", "LEAVES": "ограничение числа листьев"}
CELLS = [("HAR-J", 1, "UPR11/decisions_HJ1.json"), ("HAR-J", 5, "UPR11/decisions_HJ5.json"),
         ("HAR-J", 22, "UPR8/decisions_HJ22.json"), ("XGBoost", 1, "UPR8/decisions_XG1.json"),
         ("XGBoost", 5, "UPR8/decisions_XG5.json"), ("XGBoost", 22, "UPR8/decisions_XG22.json"),
         ("LightGBM", 5, "UPR8/decisions_LG5.json"), ("LightGBM", 1, "UPR10/decisions_LG1.json"),
         ("LightGBM", 22, "UPR10/decisions_LG22.json")]
# HAR-J h1, h5 (R14): простая и рекомендованная версия серии UPR11 (решение клетки в файле — победитель до (141); S1 выбрана на dev по (141), ворота full — UPR11/S1_FULL.md);
# EXTRA — отдельная строка «минимальная, коэффициенты фиксированы» (C1 при h = 5).
CHOSEN = {("HAR-J", 1): "UPR11.HJ1.R9", ("HAR-J", 5): "UPR11.HJ5.S1"}
EXTRA = [("HAR-J", 5, "UPR11/decisions_HJ5.json", "UPR11.HJ5.C1")]
UPR11_TXT = {"UPR11.HJ1.R9": "коэффициенты фиксированы, оценены один раз на старте", "UPR11.HJ5.C1": "минимальная, коэффициенты фиксированы"}   # S1 — по частоте переоценки (cfg.k)
FREQ_ONCE, FREQ_N = 9, "переоценка раз в %s года"                                                                                   # cfg.k = 9 в решениях UPR11 — «один раз на старте»
FORMULA = {
    "T1-FULL-FINAL": "ln RV(t+h) = α_i + β_d·x^d + β_w·x^w + β_m·x^m + блок скачков (ln J и его лаги на день, неделю и месяц); общие наклоны, свой свободный член у каждой бумаги; МНК; прогноз exp(·) с калибровкой КЛ",
    "T1S5.h1.Z.K1E1": "ln RV(t+h) = α + β_d·x^d + β_wm·(x^w + x^m) + γ·ln J + ½σ̂²; общий свободный член, один общий коэффициент у недельного и месячного логарифмов; поправка на дисперсию внутри модели, слоя КЛ нет",
    "T1c10.E1": "ln RV(t+h) = α_i + β_d·x^d + β_wm·(x^w + x^m) + γ·ln J; свой свободный член у бумаги; калибровка КЛ",
    "T1S7.h5.Z.E2P6": "ln RV(t+h) = α_g(i) + β·(x^d + x^w + x^m) + γ·ln J; один общий коэффициент у суммы трёх логарифмов, свободный член по группам бумаг; калибровка КЛ",
    "UPR11.HJ1.R9": "ln RV(t+h) = α + β_d·x^d + β_wm·(x^w + x^m) + γ·ln J + ½σ̂²; общий свободный член, один общий коэффициент у недельного и месячного логарифмов; оценка один раз на старте (якорь 2017), дальше коэффициенты не обновляются; слоя КЛ нет",
    "UPR11.HJ5.C1": "ln RV(t+h) = α + β·(x^d + x^w + x^m) + γ·ln J; один общий свободный член, один общий коэффициент у суммы трёх логарифмов; оценка один раз на старте, дальше коэффициенты не обновляются; слоя КЛ нет",
    "UPR11.HJ5.S1": "ln RV(t+h) = α + β_d·x^d + β_wm·(x^w + x^m) + γ·ln J + ½σ̂²; общий свободный член, один общий коэффициент у недельного и месячного логарифмов; коэффициенты переоцениваются по расписанию (частота — в разд. 2.5), между переоценками фиксированы; слоя КЛ нет",
    "UPR8.HJ22.N1":"ln RV(t+h) = α_i + β_w·x^w + β_m·x^m + γ·(доля скачка в RV за месяц); без дневного члена; свой свободный член у бумаги; без калибровки",
}
GBM_TXT = {
    "XGBoost": "градиентный бустинг над деревьями (XGBoost) по цели ln RV(t+h); калибровка КЛ там, где она принята; гиперпараметры точных версий в таблицах выпуска R12 не приведены (полная таблица гиперпараметров — нет источника)",
    "LightGBM": "градиентный бустинг над деревьями (LightGBM) по цели ln RV(t+h); калибровка КЛ там, где она принята; гиперпараметры точных версий в таблицах выпуска R12 не приведены (полная таблица гиперпараметров — нет источника)",
}
GBM_ROLE = {"точная": "версия с наименьшей М17 dev, полный набор входов", "простая": "сокращённая версия (параметр сокращения — в разд. 2.5)"}
ABL_LABEL = {
    ("1", "T0"): "деревья выключены", ("1", "L0"): "без входа ℓ5", ("1", "G4"): "без группы признаков рычага",
    ("1", "G5"): "без группы признаков объёма", ("1", "G2"): "без группы признаков состава дня",
    ("1", "A_B"): "опора HH½ заменена слоем B0", ("1", "A_N"): "опора заменена поправкой LIN",
    ("1", "A_L"): "опора ½ ln L + ½ ln LIN (слои D1 сняты)", ("1", "A_J"): "опора заменена HAR-J с калибровкой",
    ("1", "JOINT"): "совместное исключение кандидатов",
    ("5", "X_HH"): "канал HH½ выключен", ("5", "X_F0"): "ядро F⁰ выключено", ("5", "X_L"): "компонента L выключена",
    ("5", "KL_F0"): "без калибровки у F⁰", ("5", "KL_L"): "без калибровки у L",
    ("5", "HH_B"): "канал HH½ заменён слоем B0", ("5", "HH_N"): "канал HH½ заменён поправкой LIN",
    ("5", "HH_D"): "канал HH½ заменён ½ ln L + ½ ln LIN", ("5", "HH_J"): "канал HH½ заменён HAR-J",
    ("22", "X_P5"): "канал P5½s выключен", ("22", "X_X"): "компонента X выключена", ("22", "X_L"): "компонента L22 выключена",
    ("22", "P_F0"): "канал P5½s сведён к F⁰", ("22", "P_L"): "канал P5½s сведён к L",
    ("22", "KL_F0"): "без калибровки у F⁰ в канале", ("22", "KL_L"): "без калибровки у L в канале",
}
HYB_TXT = {
    1: "ln HH½ + деревья LightGBM над признаками рычага, объёма, состава дня и входом ℓ5 = ln P5½ − ln HH½; здесь HH½ = ½ ln B0 + ½ ln LIN, B0 — LightGBM со слоем D1, LIN — поправка над HAR-J с калибровкой по каналам L и X, P5½ = ½ ln F⁰ + ½ ln L",
    5: "⅔ (½ ln F⁰ + ½ ln L) + ⅓ ln HH½, где F⁰ — HAR-C с калибровкой, L — LightGBM с калибровкой, HH½ — прогноз гибрида горизонта h = 1",
    22: "⅔ M22 + ⅓ P5½s, где M22 = ½ ln X + ½ ln L (XGBoost и LightGBM горизонта h = 22), P5½s — канал горизонта h = 5",
}
CLS_ORDER = ["необходима", "кандидат на исключение", "не принято: устойчивость", "не принято: значимость"]


def pct(raw):
    return float(raw)


S1_FILE, U11_FILE = "UPR11/VERIFY_S1.md", "UPR11/VERIFY_UPR11.md"


def jump_numbers():
    """Вклад скачков в М17 из двух проверок (числа берутся из текста источников; не найдено — отказ): (full: переоценка без скачков, full: зануление коэффициента) из VERIFY_S1; (h1 dev, h1 full, h5 dev, h5 full) из VERIFY_UPR11."""
    s1, u11 = text(S1_FILE), text(U11_FILE)
    m1 = re.search(r"Переоценка без J:[^()]*\(full \+(\d+,\d+) %\)", s1)
    m2 = re.search(r"Зануление коэффициента с прежним свободным членом:[^()]*\(full \+(\d+,\d+) %", s1)
    m3 = re.search(r"М17 меняется на [−-](\d+\.\d+) % \(h1 dev\), \+(\d+\.\d+) % \(h1 full\), \+(\d+\.\d+) % \(h5 dev\), \+(\d+\.\d+) % \(h5 full\)", u11)
    if not (m1 and m2 and m3):
        raise SystemExit("вклад скачков: числа не найдены в %s / %s" % (S1_FILE, U11_FILE))
    return m1.group(1), m2.group(1), m3.groups()


def jump_paragraph(R):
    """Абзац о вкладе скачков: каждое число — строка реестра со ссылкой на источник."""
    re_est, zero, (h1d, h1f, h5d, h5f) = jump_numbers()
    a = R.n("скачки, кандидат h5 S1: переоценка без скачков, М17 full", re_est, 2, S1_FILE, "п. 3, «Переоценка без J … (full +…)»")
    b = R.n("скачки, кандидат h5 S1: зануление коэффициента, М17 full", zero, 2, S1_FILE, "п. 3, «Зануление коэффициента с прежним свободным членом … (full +…)»")
    c = R.n("скачки, R9 h1: изменение М17 dev", h1d, 2, U11_FILE, "разд. 3, «(h1 dev)»")
    d = R.n("скачки, R9 h1: изменение М17 full", h1f, 2, U11_FILE, "разд. 3, «(h1 full)»")
    e = R.n("скачки, C1 h5: изменение М17 dev", h5d, 2, U11_FILE, "разд. 3, «(h5 dev)»")
    f = R.n("скачки, C1 h5: изменение М17 full", h5f, 2, U11_FILE, "разд. 3, «(h5 full)»")
    mx = R.n("скачки: наибольшее по модулю изменение М17 в проверке R9 и C1", max(float(x.replace(",", ".")) for x in (h1d, h1f, h5d, h5f)), 2, U11_FILE, "разд. 3, максимум из четырёх чисел", derived=True)
    return ("**Вклад компоненты скачков.** Скачок ln J остаётся в модели (это HAR-J, а не HAR-RV), но вклад в точность мал; ступени, где скачок убирался, остаются контролями. "
            "(а) Кандидат h = 5 `UPR11.HJ5.S1` (источник — `UPR11/VERIFY_S1.md`, независимая проверка, пункт «Скачок ln J»): переоценка без скачков меняет М17 на полном периоде на +%s %%; зануление коэффициента при ln J с прежним свободным членом — на +%s %%. "
            "(б) Версии `UPR11.HJ1.R9` (простая, h = 1) и `UPR11.HJ5.C1` (минимальная, коэффициенты фиксированы, h = 5) (источник — `UPR11/VERIFY_UPR11.md`, раздел «Компонента скачков»): контроль без скачка в том же ходе меняет М17 на −%s %% (h = 1, dev), +%s %% (h = 1, full), +%s %% (h = 5, dev), +%s %% (h = 5, full) — знак как в источнике; наибольшее по модулю — %s %%. "
            "Вывод источников: вклад скачков в М17 пренебрежимо мал, включение скачков в модель — по построению, а не по эффекту.\n") % (a, b, c, d, e, f, mx)


def build():
    R = Reg()
    out = []
    A = out.append
    # --- versions and was/now ---------------------------------------------------------------
    ver = {}      # (model, h, role) -> (v12, v11 or None)
    for m in MODELS:
        for h in HS:
            for role in ("exact", "simple"):
                a = pick(h, m, role)
                b = pick(h, m, role, r11=True)
                ver[(m, h, role)] = (a[0] if a else None, b[0] if b else None)
    facts = []

    def table_versions(model):
        rows = ["| Горизонт | Версия | Рекомендована | Описание | Входов | М17 dev | Было (выпуск R11): входов / М17 dev |",
                "|---|---|---|---|---|---|---|"]
        for h in HS:
            e, s = ver[(model, h, "exact")], ver[(model, h, "simple")]
            for role, (v, v11) in (("точная", e), ("простая", s)):
                if v is None:
                    why = ("совпадает с точной (простой версии отдельно нет)" if role == "простая" and e[0] and e[0].get("recommended") and model == "HAR-J"
                           else "отдельной версии нет, упрощение не принято")
                    rows.append("| h = %d | %s | — | %s | — | — | — |" % (h, role, why))
                    continue
                f = "manifest FIX_h%d" % h
                fg = "FIX/FIX_h%d.json" % h
                loc = "versions[series_id=%s]" % v["series_id"]
                nin = R.n("%s h%d %s: входов" % (model, h, role), v["n_inputs"], 0, fg, loc + ".n_inputs",
                          was=(v11 or {}).get("n_inputs"), was_src=("FIX/arhiv/FIX_h%d_93f1170d.json" % h) if v11 else "")
                mm = m17dev(v)
                if mm is None:
                    m_txt, w_txt = "нет источника", "—"
                else:
                    m_txt = R.n("%s h%d %s: М17 dev" % (model, h, role), mm, 4, fg, loc + ".numbers.m17_dev",
                                was=m17dev(v11) if v11 and m17dev(v11) is not None else None,
                                was_src=("FIX/arhiv/FIX_h%d_93f1170d.json" % h) if v11 else "")
                    w_txt = "—"
                if v11:
                    w_txt = "%s / %s" % (R.n("%s h%d %s: было, входов" % (model, h, role), v11["n_inputs"], 0, "FIX/arhiv/FIX_h%d_93f1170d.json" % h, "versions[%s].n_inputs" % v11["series_id"]),
                                         R.n("%s h%d %s: было, М17 dev" % (model, h, role), m17dev(v11), 4, "FIX/arhiv/FIX_h%d_93f1170d.json" % h, "versions[%s].numbers.m17_dev" % v11["series_id"]) if m17dev(v11) is not None else "нет источника")
                    if v11["series_id"] != v["series_id"]:
                        facts.append((f"{model} h{h} {role}: состав версии", "версия другая (R11)", v11["series_id"], "версия другая (R12)", v["series_id"], fg, loc + ".series_id"))
                else:
                    w_txt = "нет источника (роли в R11 не было)"
                desc = FORMULA.get(v["series_id"]) if model == "HAR-J" else GBM_ROLE[role]
                if desc is None:
                    desc = "нет источника (формула в выпуске не приведена)"
                rows.append("| h = %d | %s | %s | %s | %s | %s | %s |" % (h, role, "да" if v.get("recommended") else "нет", desc, nin, m_txt, w_txt))
        return rows

    A("# Глава 2. Описание моделей — правка под выпуск R12\n")
    A("Статус: правленая копия для владельца (текст диссертации — решение владельца); числа взяты из таблиц выпуска, каждое — со строкой в `CH2_BYLO_STALO.csv`. Окно выбора — 2017–2021 (метрика М17 dev, шкала О); окно 2022–2025 в отбор не входит. Прежний текст главы в репозитории отсутствует (см. `REPORT.md`, отступление Т1).\n")
    A("## 2.1. Версии моделей и правило отбора\n")
    A("Для каждой модели и каждого горизонта выпуск содержит три роли. **Точная** версия — принятая версия с наименьшей М17 dev. **Простая** — версия с меньшей сложностью, принятая по правилу: потеря точности относительно базы и верхняя односторонняя доверительная граница потери не превышают порогов, а сложность сокращена по одной из мер при отсутствии роста других. **Рекомендованная** — версия, выпускаемая для использования; она совпадает с простой, если запас точности допускает упрощение.\n")
    A("Одно определение на метрику: QLIKE по строкам, М17 — среднее по бумагам и годам окна. Все значения М17 ниже — «потолок» на разработочном окне, не результат для диссертации без воспроизведения.\n")
    A("## 2.2. HAR-J\n")
    A("Модель HAR-J — линейная регрессия логарифма RV на логарифмы RV за день (x^d), неделю (x^w), месяц (x^m) и на логарифм скачковой компоненты. Калибровка КЛ умножает прогноз на коэффициент, снимающий смещение от перехода из логарифмов в уровень.\n")
    out.extend(table_versions("HAR-J"))
    A("")
    A(jump_paragraph(R))
    A("## 2.3. XGBoost\n")
    A(GBM_TXT["XGBoost"] + ".\n")
    out.extend(table_versions("XGBoost"))
    A("")
    A("## 2.4. LightGBM\n")
    A(GBM_TXT["LightGBM"] + ".\n")
    out.extend(table_versions("LightGBM"))
    A("")
    # --- UPR ------------------------------------------------------------------------------------
    A("## 2.5. Упрощение самостоятельных моделей\n")
    A("Упрощение проверяется ступенями: сокращается один параметр сложности, ступень принимается, если выполнены условия правила отбора. Ниже — итог по каждой паре «модель — горизонт»: принятая ступень (если есть), сложность до и после, потеря точности и её верхняя односторонняя доверительная граница относительно базы упрощения.\n")
    rows = ["| Модель | Горизонт | Что упрощено | Признаков до → после | Деревьев до → после | Листьев до → после | Параметров до → после | Потеря, % | Верхняя граница, % | Статус в выпуске R12 |", "|---|---|---|---|---|---|---|---|---|---|"]
    ids12 = {h: {v["series_id"] for v in manifest(h)["versions"]} for h in HS}
    verd = {r["объект"]: r["вердикт"] for r in rcsv("VERIFY_STATUS_ITOG.csv")}                       # последняя строка объекта главнее

    def upr11_row(model, h, p, w):
        """Строка 2.5 для HAR-J серии UPR11: версия `w` (простая и рекомендованная — S1, R9; минимальная — C1), сложность до → после, потеря и граница против базы упрощения."""
        d = jload(p)
        s = [x for x in d["steps"] if x["id"] == w][0]
        bc, cx, loc = d["base"]["cx"], s["cx"], "steps[id=%s]" % w
        if w in UPR11_TXT:
            what = UPR11_TXT[w]
        elif s["cfg"]["k"] == FREQ_ONCE:
            what = "коэффициенты фиксированы, оценены один раз на старте"
        else:
            what = FREQ_N % R.n("%s h%d: %s, переоценка раз в N лет" % (model, h, w), s["cfg"]["k"], 0, p, loc + ".cfg.k")
        pr = "%s → %s" % (R.n("%s h%d: %s, параметров до" % (model, h, w), bc["params"], 0, p, "base.cx.params"), R.n("%s h%d: %s, параметров после" % (model, h, w), cx["params"], 0, p, loc + ".cx.params"))
        loss = R.n("%s h%d: %s, потеря" % (model, h, w), s["vs_base"]["loss_pct"], 2, p, loc + ".vs_base.loss_pct")
        up = R.n("%s h%d: %s, граница" % (model, h, w), s["vs_base"]["upper90_pct"], 2, p, loc + ".vs_base.upper90_pct")
        status = "выпущена" if w in ids12[h] else "принята по правилу упрощения, проверка: %s; в манифест выпуска не заморожена" % verd.get(w, "нет вердикта")
        return "| %s | h = %d | `%s`: %s | — | — | — | %s | %s | %s | %s |" % (model, h, w, what, pr, loss, up, status)

    for model, h, p in CELLS:
        if (model, h) in CHOSEN:
            rows.append(upr11_row(model, h, p, CHOSEN[(model, h)]))
            for m2, h2, p2, w2 in EXTRA:
                if (m2, h2) == (model, h):
                    rows.append(upr11_row(m2, h2, p2, w2))
            continue
        d = jload(p)
        w = d["winner"]
        bc = d["base_cx"]
        if not w:
            st = ("база упрощения — действующая простая версия, она сохранена" if model == "HAR-J" else "точная версия сохранена")
            rows.append("| %s | h = %d | дальнейшее упрощение не принято | — | — | — | — | — | — | %s |" % (model, h, st))
            continue
        s = [x for x in d["steps"] if x["id"] == w][0]
        cx = s["cx"]
        loc = "steps[id=%s]" % w

        def pair(key, nd=0):
            if key not in bc or key not in cx:
                return "—"
            return "%s → %s" % (R.n("%s h%d: %s до" % (model, h, key), bc[key], nd, p, "base_cx." + key),
                                R.n("%s h%d: %s после" % (model, h, key), cx[key], nd, p, loc + ".cx." + key))
        loss = R.n("%s h%d: потеря" % (model, h), s["vs_base"]["loss_pct"], 2, p, loc + ".vs_base.loss_pct")
        up = R.n("%s h%d: граница" % (model, h), s["vs_base"]["upper90_pct"], 2, p, loc + ".vs_base.upper90_pct")
        status = "выпущена" if w in ids12[h] else "принята на dev, в выпуск R12 не входит (ждёт независимого воспроизведения)"
        rows.append("| %s | h = %d | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            model, h, DIM[s["dim"]], pair("features"), pair("trees"), pair("leaves"), pair("params"), loss, up, status))
    out.extend(rows)
    A("")
    # --- hybrid ---------------------------------------------------------------------------------
    A("## 2.6. Гибрид\n")
    A("Гибрид строится по горизонтам цепочкой: канал горизонта h = 1 входит в h = 5, канал h = 5 — в h = 22. Структура версий, опорных для абляции:\n")
    for h in HS:
        A("- h = %d: %s." % (h, HYB_TXT[h]))
    A("")
    rows = ["| Горизонт | Точная версия: М17 dev | Простая версия (кандидат абляции): М17 dev | Было (R11), точная | Было (R11), простая |", "|---|---|---|---|---|"]
    for h in HS:
        hy, hy11 = manifest(h)["hybrid"], manifest(h, True).get("hybrid", {})
        fg = "FIX/FIX_h%d.json" % h
        a = R.n("гибрид h%d точная: М17 dev" % h, hy["numbers"]["m17_dev"], 4, fg, "hybrid.numbers.m17_dev",
                was=(hy11.get("numbers") or {}).get("m17_dev"), was_src="FIX/arhiv/FIX_h%d_93f1170d.json" % h)
        b = R.n("гибрид h%d простая: М17 dev" % h, hy["simple"]["numbers"]["m17_dev"], 4, fg, "hybrid.simple.numbers.m17_dev",
                was=((hy11.get("simple") or {}).get("numbers") or {}).get("m17_dev"), was_src="FIX/arhiv/FIX_h%d_93f1170d.json" % h)
        w1 = R.n("гибрид h%d точная: было" % h, hy11["numbers"]["m17_dev"], 4, "FIX/arhiv/FIX_h%d_93f1170d.json" % h, "hybrid.numbers.m17_dev") if (hy11.get("numbers") or {}).get("m17_dev") else "нет источника"
        s11 = (hy11.get("simple") or {}).get("numbers", {}).get("m17_dev")
        w2 = R.n("гибрид h%d простая: было" % h, s11, 4, "FIX/arhiv/FIX_h%d_93f1170d.json" % h, "hybrid.simple.numbers.m17_dev") if s11 else "нет источника (простой версии в R11 не было)"
        rows.append("| h = %d | %s | %s | %s | %s |" % (h, a, b, w1, w2))
    out.extend(rows)
    A("")
    A("### 2.6.1. Абляция гибрида\n")
    A("**Оговорка об опоре.** Абляция проведена по релизу R11 (версии HGT, F5s, HS22ss), а не по точным версиям выпуска R12 (HGT, F5c, HS22): на разработочном окне они различаются незначительно, но это разные версии. Каждая компонента выключается поодиночке; совместное исключение проверено только на горизонте h = 1 и не принято. Решения «кандидат на исключение» — упрощённые версии для рекомендации, а не замена точной.\n")
    tab = rcsv("T4/ABL/ABL_TABLE.csv")
    for h in HS:
        rs = [r for r in tab if r["h"] == str(h)]
        base = [r for r in rs if r["id"] == "BASE"][0]
        def bv(col, nd, what):
            if base[col] == "":
                return "нет источника (в таблице пусто)"
            return R.n("абляция h%d: %s опоры" % (h, what), base[col], nd, "T4/ABL/ABL_TABLE.csv", "h=%d, id=BASE, %s" % (h, col))
        at, lv, inp, mb = bv("atoms", 0, "атомов"), bv("leaves", 0, "листьев"), bv("inputs", 0, "входов деревьев"), bv("m17_dev", 4, "М17 dev")
        A("**Горизонт h = %d.** Опора: самостоятельных моделей и корректирующих слоёв — %s, входов деревьев — %s, листьев — %s, М17 dev — %s.\n" % (h, at, inp, lv, mb))
        cnt = {}
        for r in rs:
            if r["id"] != "BASE":
                cnt.setdefault(r["final"], []).append(r["id"])
        parts = []
        for c in CLS_ORDER:
            if c in cnt:
                n = R.n("абляция h%d: число вариантов класса «%s»" % (h, c), len(cnt[c]), 0, "T4/ABL/ABL_TABLE.csv", "h=%d, число строк final=%s" % (h, c), derived=True)
                parts.append("%s — %s" % (c, n))
        A("Классы вариантов: " + "; ".join(parts) + ".\n")
        rows = ["| Выключено | Класс | М17 dev | Потеря, % | Верхняя граница, % |", "|---|---|---|---|---|"]
        for r in rs:
            if r["id"] == "BASE":
                continue
            lab = ABL_LABEL.get((str(h), r["id"])) or ("без признака " + r["id"][2:])
            loc = "h=%d, id=%s" % (h, r["id"])
            m = R.n("абляция h%d %s: М17 dev" % (h, r["id"]), r["m17_dev"], 4, "T4/ABL/ABL_TABLE.csv", loc + ", m17_dev")
            lo = R.n("абляция h%d %s: потеря" % (h, r["id"]), r["loss_pct"], 2, "T4/ABL/ABL_TABLE.csv", loc + ", loss_pct") if r["loss_pct"] != "" else "—"
            up = R.n("абляция h%d %s: граница" % (h, r["id"]), r["upper90"], 2, "T4/ABL/ABL_TABLE.csv", loc + ", upper90") if r["upper90"] != "" else "—"
            rows.append("| %s | %s | %s | %s | %s |" % (lab, r["final"], m, lo, up))
        out.extend(rows)
        A("")
    ver_row = [r for r in rcsv("VERIFY_STATUS_ITOG.csv") if r["объект"].startswith("ABL.md")][0]
    A("Независимая проверка абляции: %s (реестр вердиктов выпуска)." % ver_row["вердикт"])
    A("")
    # --- K1 -------------------------------------------------------------------------------------
    A("## 2.7. Механический компонент цели (K1)\n")
    A("Дивидендная отсечка механически снижает цену в день гэпа и поэтому входит в реализованную волатильность по нескорректированным ценам. Механический компонент K1 учитывает этот эффект: в день гэпа с известной выплатой D и ценой закрытия накануне P он добавляет к прогнозу квадрат известного гэпа g = ln(1 − D/P): ln F = ln(F⁰ + g²). Это **известная заранее механическая составляющая цели**, а не улучшение прогноза волатильности. K1 не включается в самостоятельные модели и не входит в выпускаемый гибрид; он показывается отдельным подразделом и отдельными строками. Основная М17 считается по всем датам, дивидендные даты не исключаются.\n")
    days = R.n("K1s: запас дней до реестра", 10, 0, "T4/K1/K1S_CARD.md", "разд. 1: d ≥ record_date − 10 дней")
    A("**Строгая версия K1s.** Первая версия K1 строилась по дате рекомендации совета директоров и нарушала историческую доступность информации (заменена). В K1s выплата входит в слой дня d, только если к d она утверждена собранием; даты собрания в данных нет, поэтому берётся верхняя граница по закону: d не раньше даты реестра минус %s дней и дата объявления не позже d.\n" % days)
    k1 = {r["h"]: r for r in rcsv("T4/K1/K1S_R1.csv")}
    rows = ["| Горизонт | Строк с гэпом на dev | Эффект K1s на dev, % | Ступень исполняется |", "|---|---|---|---|"]
    for h in HS:
        r = k1[str(h)]
        n = R.n("K1s h%d: строк с гэпом" % h, r["n_rows_gap"], 0, "T4/K1/K1S_R1.csv", "h=%d, n_rows_gap" % h)
        e = R.n("K1s h%d: эффект dev" % h, r["adv_pct"], 2, "T4/K1/K1S_R1.csv", "h=%d, adv_pct" % h) if r["executed"] == "True" else "не исполняется (мало гэпов)"
        rows.append("| h = %d | %s | %s | %s |" % (h, n, e, "да" if r["executed"] == "True" else "нет"))
    out.extend(rows)
    A("")
    fam = [r for r in rcsv("T4/K1/K1S_FULL.csv") if r["family"] == "B" and r["window"] == "full" and r["h"] == "1"][0]
    d_ = R.n("K1s h1: семейство B full, Δ", fam["delta_pct"], 2, "T4/K1/K1S_FULL.csv", "family=B, h=1, window=full, delta_pct")
    p_ = R.n("K1s h1: семейство B full, p Холма", fam["p_holm"], 3, "T4/K1/K1S_FULL.csv", "family=B, h=1, window=full, p_holm")
    A("Контрольная строка «гибрид + K1 против модели + K1s» (семейство B) на полном периоде просмотра, h = 1: разность М17 %s %%, p Холма %s, статус — %s. Контрольная строка обязательна, если K1 входит в гибрид; пока K1 в гибрид не входит, она справочная. Строка «гибрид + K1s против модели без K1» смешивает эффект K1 и гибрида и не цитируется как превосходство.\n" % (d_, p_, fam["status"]))
    po = {(r["h"], r["base"], r["window"], r["variant"]): r for r in rcsv("T4/K1/K1_POTOLOK.csv") if r["table"] == "potolok"}
    rows = ["| Горизонт | База | Потолок идеального знания (все события), % | K1s, % |", "|---|---|---|---|"]
    for h, base in ((5, "гибрид F5c"), (22, "гибрид HS22")):
        r = po[(str(h), base, "dev", "ORA")]
        rs_ = po[(str(h), base, "dev", "K1s")]
        o = R.n("потолок h%d: ORA dev" % h, r["delta_pct"], 2, "T4/K1/K1_POTOLOK.csv", "h=%d, base=%s, dev, ORA" % (h, base))
        k = R.n("потолок h%d: K1s dev" % h, rs_["delta_pct"], 2, "T4/K1/K1_POTOLOK.csv", "h=%d, base=%s, dev, K1s" % (h, base))
        rows.append("| h = %d | гибрид (точная версия) | %s | %s |" % (h, o, k if rs_["delta_pct"] != "0" else k + " (слой не включается: событий нет)"))
    out.extend(rows)
    A("")
    A("## 2.8. Ограничения\n")
    A("Потолок идеального знания — верхняя граница эффекта при заранее известных фактических гэпах всех событий; это не результат прогноза и в выпуск не входит. Все значения М17 разработочного окна — потолок до воспроизведения финальным конвейером. Окно 2022–2025 в отбор не входит и используется только для справки. Ряды, не вошедшие в выпуск R12, в описании не используются.\n")
    return "\n".join(out) + "\n", R, facts


def orig_text():
    """Выписка из доступных источников «оригинала» (до пересчёта), с источником у каждого абзаца."""
    out = ["# Выписка прежнего описания моделей (до пересчёта R12)\n",
           "Статус: выписка из черновиков и исходных таблиц; текста главы 2 в репозитории нет, docx правок не открывался. У каждого абзаца — источник.\n"]
    for rel_ in ("docs/tekst_chernoviki/2_2_5_struktura_gibrida.md", "docs/tekst_chernoviki/2_2_1_popravka.md", "docs/tekst_chernoviki/2_1_5_okno.md"):
        with open(lib.COPY + "/" + rel_, encoding="utf-8") as f:
            paras = [p.strip() for p in f.read().split("\n\n") if p.strip()]
        sh = lib.sha(rel_)[:16]
        for i, p in enumerate(paras, 1):
            out.append(p + "\n\n— источник: `%s`, абзац %d, sha %s\n" % (rel_, i, sh))
    rows = [r for r in rcsv("DISS/ISHODNYE.csv") if re.match(r"Таблица 2\.[5-8]\b", r["таблица"])]
    sh = lib.sha("docs/otchety/gl3v/DISS/ISHODNYE.csv")[:16]
    out.append("## Таблицы 2.5–2.8 прежнего текста (выписка из ISHODNYE.csv)\n")
    out.append("| Таблица | Строка | Столбец | Значение | Источник |\n|---|---|---|---|---|")
    for r in rows:
        out.append("| %s | %s | %s | %s | `DISS/ISHODNYE.csv`, %s, sha %s |" % (r["таблица"], r["строка"], r["столбец"], r["значение"], r["позиция"], sh))
    return "\n".join(out) + "\n"


def write(path, txt):
    with open(path, "w", encoding="utf-8") as f:
        f.write(txt)


def sources_csv(R, facts):
    import csv
    import io
    files = {}
    for r in R.rows:
        files[r["источник_файл"]] = r["sha256_16"]
    for p, s in lib.PIN.items():
        files.setdefault(p, s)
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["файл", "sha256_16", "sha256_16_пин_начала_работы", "совпал"])
    for p in sorted(files):
        cur = lib.sha(p)[:16]
        pin = lib.PIN.get(p, "")
        w.writerow([p, cur, pin, "да" if (not pin or pin == cur) else "НЕТ"])
    return buf.getvalue()


def bylo_csv(R, facts):
    import csv
    import io
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=R.FIELDS, lineterminator="\n")
    w.writeheader()
    w.writerows(R.rows)
    for i, (k, was, was_src, now, now_src, f, place) in enumerate(facts, 1):
        w.writerow({"id": "F%03d" % i, "величина": k, "было": was, "источник_было": was_src, "стало": now, "значение_исходное": now_src,
                    "источник_файл": lib.rel(f), "источник_место": place, "sha256_16": lib.sha(lib.rel(f))[:16], "вывод": "нет", "статус": "изменилось"})
    return buf.getvalue()


def main():
    txt, R, facts = build()
    outs = {GL2 + "CH2_MODELI_R12.md": txt, GL2 + "CH2_MODELI_ORIG.md": orig_text(),
            GL2 + "CH2_BYLO_STALO.csv": bylo_csv(R, facts), GL2 + "CH2_SOURCES.csv": sources_csv(R, facts)}
    if "--check" in sys.argv:
        bad = [p for p, t in outs.items() if not os.path.exists(p) or open(p, encoding="utf-8").read() != t]
        print("build --check: файлов %d, расходится %d%s" % (len(outs), len(bad), (": " + ", ".join(os.path.basename(b) for b in bad)) if bad else ""))
        sys.exit(1 if bad else 0)
    for p, t in outs.items():
        write(p, t)
    print("build: записано %d файлов; чисел в реестре %d; фактов состава %d" % (len(outs), len(R.rows), len(facts)))


if __name__ == "__main__":
    main()
