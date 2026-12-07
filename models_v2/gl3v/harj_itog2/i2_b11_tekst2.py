"""HARJ-ITOG2, блок 11: `ITOG.md`, часть 2 — словарь, сравнение базовой с K11.Jl15, второй клеткой, формулой 2.6 и точной версией (шесть чисел или D), имя точной версии в пакете и в выпуске R14, тест Дибольда — Мариано против K11.Jl15,
ряды, оговорки, круги и просмотры, проверяющие. Числа — из таблиц сборки, рядов и файлов `CENTR/` (руками не вписываются); таблицы не шире 60 знаков."""
from __future__ import annotations

import json
import re

import pandas as pd

from models_v2.gl3v.harj_itog import it_spec as IS

from . import i2_b11_tekst3 as T3, i2_md as MD, i2_spec as S, i2_tekst5 as T5, i2_vers_info as VI, i2_versiya as VR

md, H = MD.md, S.HORIZONS
BASE, OLD, SECOND = VI.BASE, VI.OLD_BASE, VI.SECOND
R14 = S.ROOT / "docs/otchety/gl3v/OTCHET_R14.md"
SHORT = {BASE: "K14.W62 (база)", OLD: "K11.Jl15", SECOND: "K15 (2-я)", "K3.S1": "ф. 2.6"}


def slovar() -> str:
    return ("## Словарь\n\n- **М17** — среднее по 17 бумагам среднего QLIKE бумаги по строкам периода; QLIKE = r − ln r − 1, r = rv / f. **D** — наибольшее по модулю из шести отклонений от целей, % (три full и три теста 2019). "
            "**Планки блока 8:** 0 — D ≤ 2 %, 1 — ≤ 1,5 %, 2 — ≤ 1 %.\n- **full** — даты прогноза 2017–2025 (год по дате прогноза); **тест 2019** — отдельный прогон (обучение 2014–2017). "
            f"**K14.W62** — краткое имя базовой `{BASE}`; **K11.Jl15** (`{VI.BASE_CELL}` в нумерации кругов центрирования) — прежняя базовая до 06.12.2026; **вторая клетка** — `{SECOND}`; **ф. 2.6** — формула 2.6 диссертации (K3.S1); **HLN** — поправка Харви — Леборна — Ньюболда.\n"
            f"- {T5.PERIODS_NOTE}\n")


def short(i: str) -> str:
    return "точные" if str(i).startswith("по горизонтам") else SHORT.get(i, i)


def sravn_view(tabs: dict) -> str:
    d = tabs["PERIOD_SRAVNENIE.csv"]
    lab = [short(i) for i in d["id"]]
    nn = lambda x, f: "—" if pd.isna(x) else f.format(x)  # noqa: E731
    out = []
    for tag, per in (("до_2025", "до 2025"), ("до_03.02.2026", "до 03.02.2026")):
        f = pd.DataFrame({"версия": lab, **{f"F{h}": [nn(x, "{:.6f}") for x in d[f"F{h}_{tag}"]] for h in H}, "D, %": [nn(x, "{:.4f}") for x in d[f"D_{tag}_%"]], "планка": d[f"планка_{tag}"].astype(str), "основа D": d["основа_D"]})
        out.append(f"М17 full и D, период {per} (D — по шести числам; у точных версий и у строк без теста 2019 — по трём full; «—» — ряда 2026 нет):\n\n{md(f, 6)}")
    t = pd.DataFrame({"версия": lab, **{f"T{h}": [nn(x, "{:.6f}") for x in d[f"T{h}"]] for h in H}})
    return "\n\n".join(out) + f"\n\nТест 2019 (отдельный прогон; у точных версий — строка 2019 общего ряда не приводится, «—»):\n\n{md(t, 6)}"


def ustojch_view(tabs: dict) -> str:
    u = tabs["USTOJCH_SRAVNENIE.csv"]
    u = u[u["фильтр"] != S.FILTERS[1]]  # строка «с фильтром» (у рядов без f_nof — «ряд как есть»)
    k = lambda r, p, n: f"{int(r[f'{p}_D_не_выше_{n}%'])} из {int(r[f'{p}_всего'])}"  # noqa: E731
    v = pd.DataFrame({"версия": [short(i) for i in u["id"]], "D, %": [f"{x:.4f}" for x in u["D_%"]], "бум. ≤2": [k(r, "бумага", 2) for _, r in u.iterrows()], "бум. ≤3": [k(r, "бумага", 3) for _, r in u.iterrows()],
                      "год ≤5": [k(r, "год", 5) for _, r in u.iterrows()], "буст ≤2 %": [f"{x:.4f}" for x in u["буст_доля_D_не_выше_2%"]], "буст ≤3 %": [f"{x:.4f}" for x in u["буст_доля_D_не_выше_3%"]]})
    return md(v, 4)


def r14_names() -> dict:
    """{h: ячейка столбца «Лучшая версия» таблицы HAR-J выпуска R14 (`OTCHET_R14.md`)}: имя версии, М17 full, слой калибровки."""
    out = {}
    for ln in R14.read_text(encoding="utf-8").splitlines():
        c = [x.strip() for x in ln.split("|")]
        if len(c) > 6 and c[1] == "HAR-J" and c[2] in ("1", "5", "22") and re.match(r"^[\w.\-+]+: \d,\d{4} \(KL", c[5]) and int(c[2]) not in out:
            out[int(c[2])] = c[5]
    return out


def exact_names() -> str:
    r = r14_names()
    if len(r) != len(H):
        return f"Имя точной версии в выпуске R14 не найдено в `{R14.relative_to(S.ROOT)}`."
    pk = " / ".join(f"`{IS.EXACT_ID[h]}`" for h in H)
    rr = "; ".join(f"h{h} — {r[h]}" for h in H)
    return (f"**Точная версия.** Имя в пакете (`harj_itog.it_spec.EXACT_ID`, по горизонтам): {pk}. В выпуске R14 (`{R14.relative_to(S.ROOT)}`, раздел «(а)», таблица HAR-J, столбец «Лучшая версия») те же ряды названы без «+КЛ1»: {rr}; "
            "слой калибровки КЛ1 в R14 стоит в скобках (KL1 / KL0), а не в имени. М17 full в пакете (`it_spec.EXACT_M17`): " + " / ".join(f"{IS.EXACT_M17[h]:.4f}" for h in H) + ".")


def sravn_part(tabs: dict, V: dict) -> str:
    dm = tabs["DM_S_K11.csv"] if "DM_S_K11.csv" in tabs else tabs["DM_S_BAZOVOJ.csv"]
    return ("Версии на своих рядах тем же методом (`USTOJCH_SRAVNENIE.csv`, `PERIOD_SRAVNENIE.csv`). K11.Jl15 и вторая клетка посчитаны движком круга (`CENTR/`, `POD/K11`), формула 2.6 (K3.S1) и точные версии — готовые ряды проекта "
            "(`docs/plany/harj/ITOG/`); у формулы 2.6 и точных версий рядов 2026 нет, период до 03.02.2026 для них не считался.\n\n"
            f"{sravn_view(tabs)}\n\n{exact_names()}\n\nУстойчивость строк сравнения (строка «с фильтром»; «бум. ≤2 / ≤3» — сколько исключений бумаги из 17 оставляют D не выше 2 / 3 %; «год ≤5» — без года из 9, D ≤ 5 %; «буст» — доли реплик D ≤ 2 / 3 %):\n\n{ustojch_view(tabs)}\n\n"
            f"**Тест Дибольда — Мариано: K14.W62 против K11.Jl15** (`DM_S_K11.csv`; d_t = потеря K11.Jl15 − потеря K14.W62; «+» — базовая лучше; поправка HLN, p двусторонний, без поправки на множественность):\n\n{VR.dm_view(dm)}\n")


def part2(tabs: dict, Z: dict, V: dict, Z26: dict) -> str:
    c, n = VI.counters(), json.loads((VI.CENTR / "SCHET.json").read_text(encoding="utf-8"))["nachalo"]
    rounds = (f"Кругов {c['rounds']}: {S.KRUG} прежних + круги отбора {VI.SELECTION_ROUNDS[0]}–{VI.SELECTION_ROUNDS[-1]} ({c['cells_selection']} клеток) + круги «соседи, без выбора» {VI.NEIGHBOUR_ROUNDS[0]}–{VI.NEIGHBOUR_ROUNDS[-1]}. "
              f"Просмотров full нарастающим итогом — {c['full']} (к моменту выбора K11.Jl15 было {n['full']}); актов теста 2019 — {c['t2019']} (было {n['t2019']}; без новой информации по хэшам рядов — {c['t2019_no_info']}). "
              f"После круга 14 просмотров full было {c['full_14']}. Новых кругов нет (решение владельца 06.12.2026): счётчики 4650 / 4527 не меняются. Правило выбора и карточки кругов — `docs/plany/harj/CENTR/K12…K16/KARTOCHKA.md` (до счёта).") if c else "Сведений о кругах нет (`CENTR/SCHET.json`)."
    return (f"## 7. Сравнение с K11.Jl15 и другими версиями\n\n{sravn_part(tabs, V)}\n## 8. Ряды\n\n{T3.ryady_text()}\n## 9. Оговорки и что не проверено\n\n{T3.items(tabs, Z, V, Z26)}\n"
            f"## 10. Круги, просмотры, проверяющие\n\n{rounds}\n\nНезависимые проверки: круги 12–13 — `docs/plany/harj/CENTR/PROVERKA_K12_K13.md`; круги 14–15 — `PROVERKA_K14_K15.md`; круг 16 и правки после проверки кругов 14–15 — отдельный проверяющий "
            "(`PROVERKA_K16.md`, раздел П3 задания блока 11). Соседи — `CENTR/SOSEDI_{BAZOVAYA,KANDIDAT,KANDIDAT2}.md`; период до 03.02.2026 и сводка — `CENTR/PERIOD_B.md`, `ITOG_CENTR.md`.\n")
