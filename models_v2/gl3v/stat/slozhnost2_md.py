"""Р5-SLOZH: текст `STAT/SLOZHNOST.md` из строк таблицы V2 и снимка входов."""
from __future__ import annotations

from .slozhnost2_par import front


def g(x, fmt: str = ".4g") -> str:
    return "—" if x is None else format(x, fmt)


def table(rows: list) -> list:
    out = ["| Модель | Горизонт | Версия | Роль | QLIKE (М17 dev) | Признаков | Параметров | Компонентов | Время обучения, с | Время прогноза, мс | Статус | Парето (модель / все) |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        fit = g(r["fit_s"]) if r["fit_s"] is not None else "не измерено"
        pr = g(r["pred_ms"]) if r["pred_ms"] is not None else "не измерено"
        ver = r["version"] + (f" + {r['kl']}" if r["kl"] else "")
        out.append(f"| {r['model']} | {r['h']} | {ver} | {r['kinds'] or '—'} | {g(r['m17_dev'], '.4f')} | {g(r['features'])} | {g(r['params'], 'd') if r['params'] is not None else '—'} | "
                   f"{r['components']} | {fit} | {pr} | {r['status']} | {r['pareto_model']} / {r['pareto_all']} |")
    return out


def fronts(rows: list, h: int) -> list:
    out = [f"**h = {h}.** Общая граница (параметры разных моделей не сопоставимы строго — см. п. 4): "
           + "; ".join(f"{r['version']} ({r['model']}: {r['m17_dev']:.4f}; {r['params']})" for r in sorted(front([x for x in rows if x["h"] == h]), key=lambda r: r["params"]))]
    for m in sorted({r["model"] for r in rows if r["h"] == h}):
        f = sorted(front([r for r in rows if r["h"] == h and r["model"] == m]), key=lambda r: r["params"])
        out.append(f"- {m}: " + ("; ".join(f"{r['version']} ({r['m17_dev']:.4f}; {r['params']})" for r in f) if f else "нет точек с числом параметров"))
    return out


def not_measured(rows: list) -> list:
    reasons: dict = {}
    for r in rows:
        if r["fit_s"] is None or r["pred_ms"] is None:
            reasons.setdefault(r["time_note"] or "причина не записана", []).append(f"{r['model']} h{r['h']} {r['version']}")
    return [f"- {k} — {len(v)} строк: " + ", ".join(v[:6]) + (" …" if len(v) > 6 else "") for k, v in sorted(reasons.items())]


def md_text(rows: list, snap: dict) -> str:
    rec = [r for r in rows if r["why"]]
    L = ["# Таблица сложности V2 и граница Парето «точность — сложность»", "",
         "Статус: **разработка (dev 2017–2021, М17 dev), full не используется**; «после аудита». Блок Ж-316 п. 5, 7; толкования (43), (88), (91), (92). Генератор: `python3 -m models_v2.gl3v.stat.slozhnost2 --write | --check`; "
         "входы — снимок `STAT/SLOZH2_INPUTS.json` (sha файлов-источников внутри). Прежняя `SLOZHNOST.csv` и её `--check` не менялись.", "",
         "## 1. Таблица (7 моделей × 3 горизонта; версии: точная, простая, рекомендованная; S2 — «ждёт проверки»)", ""]
    L += table(rows)
    L += ["", "## 2. Граница Парето по паре (М17 dev, параметры)", ""]
    for h in (1, 5, 22):
        L += fronts(rows, h) + ["", f"![PARETO_h{h}](PARETO_h{h}.png)", ""]
    L += ["## 3. Почему не проще / не сложнее (рекомендованные версии и кандидаты S2)", ""]
    L += [f"- **{r['model']} h{r['h']} {r['version']}** ({r['status']}): {r['why']}" for r in rec]
    L += ["", "## 4. Определения и что не измерено", "",
          "- **QLIKE** — М17 dev версии (одно определение метрики, Д7); версия — с её калибровкой (КЛ) по манифесту FIX.",
          "- **Параметры** — линейные: число входов манифеста (МНК); деревья: число листьев всех деревьев (XGBoost — на модель, среднее; LightGBM — модель шага 2021); "
          "сети — число весов (аналитически); GJR — нижняя оценка 4. Слой калибровки в параметры не входит, он считается в «Компонентах». Единицы разных моделей не равны, общая граница — справочная.",
          "- **Компонентов** — число взаимодействующих частей: модель + слой калибровки (если КЛ ≠ КЛ0); гибрид — каналы и ступень.",
          "- **Время** — измерено автором модели (источники в `time_note` CSV) или в этом листе (HAR-J h22, `SLOZH2_TIME.json`, SBER, threads = 1); определения времени у семейств различны (CSV, `time_note`) — между семействами не сравнивать.",
          "- **Не измерено** (причина — в CSV, графа `time_note`):", *not_measured(rows),
          "", "↺ Отступление от листа: переобучение моделей без измерителя (HAR-C, XGBoost h1, LightGBM h1 и h22, LSTM/GRU прогноз) в этом листе не запускалось: нужны чужие модули и регистрация; в таблице — «не измерено» с причиной, оценки не подставлены. Откат: измерители в следующем листе.",
          "", "Входы (sha256): " + "; ".join(f"`{k}` {v[:10]}" for k, v in sorted(snap["files"].items())), ""]
    return "\n".join(L)
