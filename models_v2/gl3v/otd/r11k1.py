"""Р9-OTD: разделы (и1), (и1б) отчёта владельцу — K1s (строгий PIT) вне выпуска; прежний K1 — только строкой «до исправления PIT» (толкование (133), `T4/K1/K1_ZAMENA.md`).

Основная строка — K1s (`K1S_DEV.md`, `K1S_FULL.md`). Основное для утверждения о превосходстве гибрида при K1s — семейство «гибрид + K1s против самостоятельной + K1s»;
смешанное сравнение (K1s-гибрид против модели без K1) — справочно, «не цитировать». Числа — из файлов-источников; статус проверки K1s — из реестра вердиктов
(`r11.k1s_status`), а совпадение рядов K1s h1 с проверенным K1 h1 печатается, только если генератор сам сверил ряды (`series_h1`), иначе — «ждёт проверки».
"""
from __future__ import annotations

import hashlib
import re

from .r11 import col, k1s_status, md_rows, ru, status_line, study_status
from .r11chk import OUT
from .render import Section
from .src import DASH, P, OtdError, Src, num

K1S_DEV, K1S_FULL, K1_DEV, K1_ZAMENA = P + "T4/K1/K1S_DEV.md", P + "T4/K1/K1S_FULL.md", P + "T4/K1/K1_DEV.md", P + "T4/K1/K1_ZAMENA.md"
TOLK = "docs/resheniya/tolkovaniya.md"
SER = "data/regen/gl3v/T4/"
SER_PAIRS = (("dev", "T4K1H1.K1.dev_h1.parquet", "T4K1SH1.K1.dev_h1.parquet"), ("full", "T4K1H1.K1.full_h1.parquet", "T4K1SH1.K1.full_h1.parquet"))
OLD_LABEL = "K1 до исправления PIT (не цитировать)"
NEW_LABEL = "K1s — строгий PIT (основная)"
ROLE_MAIN = "основное — для утверждения о превосходстве гибрида при K1s"
ROLE_NOCITE = "справочно — не цитировать"
Q3 = ("подключить ли первичное раскрытие рекомендованных сумм дивидендов (новый внешний источник; без него K1 на h5 и h22 по строгому PIT невозможен) — умолчание: не подключать. "
      "Источник вопроса — поручение листу Р9-OTD; в `docs/resheniya/tolkovaniya.md` (133) он не записан")
D_COLS = ["Версия", "h", "База гибрида", "Строк t⁺ = гэп", "М17 dev базы", "М17 dev слоя", "Δ dev, % (плюс — слой лучше)", "MDE(0,5) dev, %", "Лет лучше из 5", "Бумаг лучше из 17", "p DM (dev)",
          "Исполняется", "R1 принято", "Статус и причина", "Источник"]
F_COLS = ["Семейство", "Что сравнивается", "Роль", "h", "М17 full нового", "М17 full базы", "Δ full, % (плюс — новое лучше)", "p Холма full", "p бут. Холма full", "Статус full", "Δ 2022–2025, %", "p Холма 2022–2025",
          "p бут. Холма 2022–2025", "MDE(0,5) окна, %", "Статус 2022–2025", "Независимая проверка K1s (реестр)", "Источник"]


def _line(lines: list, prefix: str, what: str) -> str:
    got = next((ln.replace("**", "").strip() for ln in lines if ln.startswith(prefix)), None)
    if got is None:
        raise OtdError(f"{what}: нет строки «{prefix}…»")
    return got


def zamena(src: Src) -> tuple:
    """(причина замены, абзац «Что заменено», пункты «Что цитировать», оговорка подачи) — слова `K1_ZAMENA.md`."""
    lines = src.lines(K1_ZAMENA)
    reason = next((m.group(1) for m in (re.match(r"^\*\*(K1 \(по дате рекомендации.*?)\*\*$", ln) for ln in lines) if m), None)
    i = next((k for k, ln in enumerate(lines) if ln.startswith("## Что цитировать")), None)
    if reason is None or i is None:
        raise OtdError("K1_ZAMENA.md: нет причины замены или раздела «Что цитировать»")
    bullets = []
    for ln in lines[i + 1:]:
        if ln.startswith("## "):
            break
        if ln.startswith("- "):
            bullets.append(ln[2:].replace("**", "").strip())
    mech = next((b for b in bullets if b.startswith("Оговорка подачи")), None)
    why = next((ln.replace("**", "").strip() for ln in lines if ln.startswith("**Что заменено.**")), None)
    if mech is None or len(bullets) < 2 or why is None:
        raise OtdError("K1_ZAMENA.md: нет оговорки подачи в «Что цитировать» или абзаца «Что заменено»")
    return reason, why, [b for b in bullets if b is not mech], mech


def class_a(src: Src) -> list:
    """Вопросы класса A по (133): (1) и (2) — из `tolkovaniya.md` (блок (133)), (3) — поручение листу."""
    def pick(t: str) -> str:
        ls = t.split("\n")
        i = next((k for k, ln in enumerate(ls) if ln.startswith("- **(133)")), None)
        if i is None:
            raise OtdError("tolkovaniya.md: нет блока (133)")
        j = next((k for k in range(i + 1, len(ls)) if ls[k].startswith("- **(")), len(ls))
        return "\n".join(ls[i:j])
    block = src.text_part(TOLK, pick, "(133)")
    q = {m.group(1): m.group(2).rstrip(";. ") for m in (re.match(r"^\s+- \((\d)\) (.+)$", ln) for ln in block.split("\n")) if m}
    if not {"1", "2"} <= set(q):
        raise OtdError("tolkovaniya.md (133): нет вопросов класса A (1) и (2)")
    return [f"({n}) {q[n]}" for n in ("1", "2")] + [f"(3) {Q3}"]


def series_h1(src: Src, rows: list) -> str | None:
    """Побитное совпадение рядов K1s h1 с рядом K1 h1 (dev и full), если ряд K1 h1 проверен (последняя строка реестра «воспроизведено», sha файла из реестра = sha файла). Нет файлов — None (ждёт проверки)."""
    import numpy as np
    import pandas as pd
    parts = []
    for win, old, new in SER_PAIRS:
        so, sn = src.raw_sha(SER + old), src.raw_sha(SER + new)
        if so is None or sn is None:
            return None
        reg = [r for r in rows if (r.get("объект") or "").strip() == old]
        if not reg or (reg[-1].get("вердикт") or "").strip() != "воспроизведено" or (reg[-1].get("sha256") or "").strip() != so:
            return None
        a, b = pd.read_parquet(src.root / (SER + old)), pd.read_parquet(src.root / (SER + new))
        if list(a.columns) != list(b.columns) or len(a) != len(b):
            return None
        h = hashlib.sha256()
        for c in a.columns:
            if a[c].dtype.kind == "f":
                x, y = a[c].to_numpy(dtype="float64"), b[c].to_numpy(dtype="float64")
                if not np.array_equal(x.view("int64"), y.view("int64")):
                    return None
                h.update(x.tobytes())
            else:
                if not (a[c].astype(str).to_numpy() == b[c].astype(str).to_numpy()).all():
                    return None
                h.update("\0".join(a[c].astype(str)).encode("utf-8"))
        parts.append(f"{win}: {len(a)} строк, sha ряда {h.hexdigest()[:12]}")
    return "K1s h1: ряды побитно совпадают с проверенным K1 h1 (" + "; ".join(parts) + ")"


def _role(label: str) -> str:
    if "не цитировать" in label:
        return ROLE_NOCITE
    if "(основное)" in label:
        return ROLE_MAIN
    return "справочно" if "справочно" in label else "контекст (эффект и база)"


def _rank(role: str) -> int:
    return 0 if role == ROLE_MAIN else 3 if role == ROLE_NOCITE else 2 if role == "справочно" else 1


def dev_rows(src: Src, old_reason: str) -> list:
    lines = src.lines(K1S_DEV)
    head, body = md_rows(lines, r"^## 1\. R1", "K1S_DEV.md")
    want = ["h", "база", "строк t⁺ = гэп", "М17 база", "М17 K1s", "Δ, %", "лет лучше из 5", "бумаг лучше из 17", "p DM", "исполняется", "принято"]
    ix = [col(head, w, "K1S_DEV.md") for w in want]
    h3, b3 = md_rows(lines, r"^## 3\.", "K1S_DEV.md")
    mde = {r[col(h3, "h", "K1S_DEV.md")]: r[col(h3, "MDE(0,5)", "K1S_DEV.md")] for r in b3}
    m = re.search(r"Порог «строк t⁺ = гэп ≥ (\d+)»", "\n".join(lines))
    if m is None:
        raise OtdError("K1S_DEV.md: нет порога «строк t⁺ = гэп ≥ N»")
    thr = m.group(1)
    out = []
    for r in body:
        h, base, n, mb, mn, d, yrs, tick, p, ex, acc = (ru(r[i].replace("**", "")) for i in ix)
        if ex == "да":
            st = f"исполняется ({n} строк ≥ {thr}); принято: {acc}"
        elif num(n) == 0:
            st = "событий нет при строгом PIT (слой нигде не включается, ряд = база)"
        elif num(n) is not None and num(n) < num(thr):
            st = f"не исполняется ({n} строк < {thr} по карточке)"
        else:
            st = "не исполняется (причина — K1S_DEV.md, разд. 1)"
        out.append([NEW_LABEL, h, base, n, mb, mn, d, ru(mde.get(h, DASH)), yrs, tick, p, ex, acc, st, K1S_DEV])
    head0, body0 = md_rows(src.lines(K1_DEV), r"^## 1\. R1", "K1_DEV.md")
    want0 = ["h", "база", "строк t⁺ = гэп", "М17 база", "М17 K1", "Δ, %", "лет лучше из 5", "бумаг лучше из 17", "p DM", "принято"]
    ix0 = [col(head0, w, "K1_DEV.md") for w in want0]
    for r in body0:
        h, base, n, mb, mn, d, yrs, tick, p, acc = (ru(r[i].replace("**", "")) for i in ix0)
        out.append([OLD_LABEL, h, base, n, mb, mn, d, DASH, yrs, tick, p, DASH, f"{acc} (по дефектному PIT)", f"{old_reason} Толкование (133), `T4/K1/K1_ZAMENA.md`.", K1_DEV])
    return out


def full_rows(src: Src, st_k1s: str, bit: str | None) -> list:
    lines = src.lines(K1S_FULL)
    fam = {m.group(1): m.group(2).strip() for m in (re.match(r"^## Семейство (\w): (.+)$", ln) for ln in lines) if m}
    if not fam:
        raise OtdError("K1S_FULL.md: нет семейств")
    out = []
    for fid, label in fam.items():
        h2, b2 = md_rows(lines, rf"^## Семейство {fid}:", "K1S_FULL.md")
        c = {n: col(h2, n, "K1S_FULL.md") for n in ("h", "окно", "М17 новый", "М17 база", "Δ, %", "p Холма", "p бут. Холма", "MDE(0,5)", "статус")}
        by = {(r[c["h"]], r[c["окно"]]): r for r in b2}
        for h in sorted({k[0] for k in by}, key=int):
            f, o = by.get((h, "full")), by.get((h, "2022-2025"))
            if f is None or o is None:
                raise OtdError(f"K1S_FULL.md семейство {fid} h={h}: нет окна full или 2022-2025")
            ver = f"{st_k1s}; ряд h1 побитно = проверенному K1 h1 (dev и full)" if (bit and h == "1") else st_k1s
            out.append([fid, label, _role(label), h] + [ru(f[c[n]]) for n in ("М17 новый", "М17 база", "Δ, %", "p Холма", "p бут. Холма")] + [f[c["статус"]]]
                       + [ru(o[c[n]]) for n in ("Δ, %", "p Холма", "p бут. Холма", "MDE(0,5)")] + [o[c["статус"]], ver, K1S_FULL])
    return sorted(out, key=lambda r: _rank(r[2]))


def k1(src: Src, rel: int, rows: list) -> list:
    reason, why, cite, mech = zamena(src)
    st_old, st_new = study_status(rows, "K1"), k1s_status(rows)
    bit = series_h1(src, rows)
    ver_h1 = bit or "ряды K1s h1 с проверенным K1 h1 генератор не сверил: ждёт проверки"
    d_lines = src.lines(K1S_DEV)
    sec_d = Section(f"(и1) K1s — слой дивидендного гэпа при строгом PIT, dev ({OUT} R{rel}; исследование волны 8; {st_new}; прежний K1: {st_old})", D_COLS, dev_rows(src, reason), key=2, tag="(и1)",
                    note=(f"{status_line(src, K1S_DEV)} K1s в выпуск FIX R{rel} не входит; основная строка — K1s, прежний K1 (по дате рекомендации) печатается только строкой «до исправления PIT» и не цитируется: {reason} {why} "
                          f"{_line(d_lines, 'Причины непринятия:', 'K1S_DEV.md')} {_line(d_lines, 'Раскрытие (114):', 'K1S_DEV.md')} {ver_h1}. Проценты, не bps. "
                          "Самостоятельная модель с K1s не заменяет модель без K1s в манифесте; «модель + K1s» — справочная строка (`T4/K1/K1S_DEV.md`, разд. 4)."))
    f_lines = src.lines(K1S_FULL)
    qs = "\n".join(f"- {q}" for q in class_a(src))
    sec_f = Section(f"(и1б) K1s — full и 2022–2025, значимость по семействам ({OUT} R{rel}; исследование волны 8; {st_new})", F_COLS, full_rows(src, st_new, bit), key=4, tag="(и1б)",
                    note=(f"{status_line(src, K1S_FULL)} Холм — внутри семейства и окна (m = число горизонтов). Основное для утверждения о превосходстве гибрида при K1s — семейство «гибрид + K1s против самостоятельной + K1s»; "
                          f"смешанное сравнение (K1s-гибрид против модели без K1) — справочно, не цитировать. {_line(f_lines, 'Раскрытие (114):', 'K1S_FULL.md')}  \n"
                          f"Что цитировать (`K1_ZAMENA.md`): {' '.join(cite)}  \n{mech}  \n"
                          f"Вопросы класса A по (133), ждут решения владельца (пакет 18:00; умолчания действуют до ответа):\n\n{qs}"))
    return [sec_d, sec_f]
