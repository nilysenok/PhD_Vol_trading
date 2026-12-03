"""П3-K1U: регистрация пар устойчивости K1s в реестре ДО счёта (`common/reestr.py`). Единица N — пара (id, h); перечень — `spec` (h1 — 18, h5 — 18, всего 36), id `T4K1U{h}.<id>`.

  python3 -W ignore -m models_v2.gl3v.t4k1u.reg --dry-run   печать пар и sha, все проверки, без записи
  python3 -W ignore -m models_v2.gl3v.t4k1u.reg --write     регистрация; все отказы — до первой записи
  python3 -W ignore -m models_v2.gl3v.t4k1u.reg --check     только чтение: пары на месте, sha совпали, чужих строк нет

Отказ до записи (№ 174): пара не заявлена в `spec`; дубли; пара уже зарегистрирована; в реестре уже есть результаты `T4K1U*`; sha рядов базы не сошлись с PIN; нет карточки, `VERIFY_K1S.md` или манифестов FIX;
константа `TOP5` не равна списку из `VERIFY_K1S.md`; неизвестный флаг. N цикла — по своим строкам `T4K1U*` (`n_own`, № 178, 215), не по живому концу реестра."""
from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

import pandas as pd

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4k1 import inp
from models_v2.gl3v.t4k1s import reg as R1
from models_v2.gl3v.t4k1u import spec as S

PKG = Path(__file__).parent
ROOT = reestr.ROOT
CALC = ("spec", "calc", "data")
EXTERNAL = tuple(R1.EXTERNAL) + ("models_v2/gl3v/t4k1s/events.py", "models_v2/gl3v/t4k1s/calc.py", "models_v2/gl3v/stat/final_rows.py")
FIX_REL = "9010324d"                                                          # коммит заморозки R13, манифесты на момент регистрации 01.12 (класс № 178/215: закрытый этап не читает живой FIX)
FIXES = tuple(f"docs/otchety/gl3v/FIX/arhiv/FIX_h{h}_{FIX_REL}.json" for h in S.HS)
FIX_NAMES = {f: f"FIX_h{h}.json" for f, h in zip(FIXES, S.HS)}               # имя в хэше — как при регистрации
FLAGS = {"--write", "--dry-run", "--check"}


class Refusal(Exception):
    """Отказ регистрации до записи."""


def code_files() -> list:
    return [PKG / f"{m}.py" for m in CALC] + [ROOT / p for p in EXTERNAL]


def code_sha() -> str:
    h = hashlib.sha256()
    for p in code_files():
        h.update(f"{p.relative_to(ROOT)}:{p.read_bytes().hex()}".encode())
    return h.hexdigest()


def card_at_registration(b: bytes) -> bytes:
    """Карточка в виде, хэшированном при регистрации (01.12): без разд. 3а «Отступление от предрегистрации 1» (Ж-331, дописано 02.12 до счёта, коммит 50257d27).
    Раздел 3а отдельно закреплён коммитом; без этого `params_sha` регистрации краснел бы от законной записи отступления."""
    t = b.decode("utf-8")
    i = t.find("## 3а. ")
    j = t.find("## 4. ", i + 1)
    return (t[:i] + t[j:]).encode("utf-8") if i >= 0 and j > i else b


def input_files() -> list:
    return [ROOT / S.CARD, ROOT / S.VERIFY] + [ROOT / p for p in FIXES]


def params_sha() -> str:
    fl = input_files()
    miss = [p.name for p in fl if not p.exists()]
    if miss:
        raise Refusal(f"нет карточки, VERIFY_K1S или манифеста FIX: регистрация невозможна ({miss[:3]})")
    m = hashlib.sha256()
    for p in fl:
        b = p.read_bytes()
        if p.name == Path(S.CARD).name:
            b = card_at_registration(b)
        name = FIX_NAMES.get(str(p.relative_to(ROOT)), p.name)
        m.update(f"{name}:{hashlib.sha256(b).hexdigest()}".encode())
    for name, v in sorted(inp.PIN.items()):
        m.update(f"{name}:{v}".encode())
    m.update(repr((S.TOP5, S.SHIFTS, S.R_PERM, S.SEED, S.MODELS)).encode())
    return m.hexdigest()


def top5_recorded(path: Path | None = None) -> tuple:
    """Пять d-дат семейства B на full из `VERIFY_K1S.md` (разд. 5, строки «- ГГГГ-ММ-ДД … — N,N %»), в записанном порядке."""
    txt = (ROOT / S.VERIFY if path is None else Path(path)).read_text(encoding="utf-8")
    ds = re.findall(r"^\s*-\s+(\d{4}-\d{2}-\d{2})\b[^\n]*—\s*[\d,]+\s*%", txt, flags=re.M)
    if len(ds) != 5:
        raise Refusal(f"в VERIFY_K1S.md найдено {len(ds)} дат вместо пяти")
    return tuple(pd.Timestamp(x) for x in ds)


def own_pairs(path: Path = reestr.REESTR) -> set:
    return {(r["id"], r["h"]) for r in reestr.read(path) if r["kind"] == "reg" and r["id"].startswith(S.PREFIX)}


def n_own(path: Path = reestr.REESTR) -> int:
    """N цикла K1U — пары `T4K1U*` по своим строкам (№ 178)."""
    return len(own_pairs(path))


def note_of(h: int, i: str) -> str:
    v = int(i.rsplit(".v", 1)[1])
    side = "A: гибрид + K1s против гибрида" if i.startswith("A.") else f"B: гибрид + K1s против {i.split('.')[1]} + K1s"
    return (f"П3 устойчивость K1s h{h} ({'основной' if h == 1 else 'справочный, решений нет'}), вариант {v} «{S.VAR_TEXT[v]}», {side}; решения по dev, full — просмотр; значение пары: {S.VALUE_OF[v]}; "
            f"правила записаны до счёта (K1S_UST_CARD.md, Ж-326, Ж-328, Ж-330 п. 3); толкования Т1–Т5 в spec.py; первая цифра — потолок")


def _check(pairs: list, path: Path) -> None:
    declared = {(a, str(b)) for a, b in S.all_registered()}
    bad = [(i, h) for i, h in pairs if (i, str(h)) not in declared]
    if bad:
        raise Refusal(f"не заявлено в spec K1U: {bad[:3]}")
    if len(set(pairs)) != len(pairs):
        raise Refusal("дубли пар в списке регистрации")
    if any(r["kind"] == "res" and r["id"].startswith(S.PREFIX) for r in reestr.read(path)):
        raise Refusal("в реестре уже есть результаты T4K1U*: регистрация после счёта не допускается")
    if any((i, str(h)) in own_pairs(path) for i, h in pairs):
        raise reestr.RegistryError("часть пар K1U уже зарегистрирована: регистрация не повторяется")
    if top5_recorded() != S.TOP5:
        raise Refusal("константа TOP5 не равна списку из VERIFY_K1S.md")


def register(path: Path = reestr.REESTR, dry: bool = True, pairs: list | None = None) -> list:
    pairs = S.all_registered() if pairs is None else list(pairs)
    _check(pairs, path)
    try:
        inp.pin_check()
    except (inp.NotFrozen, FileNotFoundError) as e:
        raise Refusal(f"входы K1U не сходятся с PIN: регистрация невозможна ({e})") from e
    sp, sc = params_sha(), code_sha()                                        # все отказы — до первой записи
    if dry:
        return pairs
    for i, h in pairs:
        reestr.register(i, "T4", "K1U", "dev", sc, sp, note_of(h, i[len(f"{S.PREFIX}{h}."):]), path, h=h)
    return pairs


def check(path: Path = reestr.REESTR) -> list:
    """Только чтение, по своим строкам `T4K1U*`: все пары на месте, чужих нет, sha совпали. Пустой список — сверка ок."""
    rows = [r for r in reestr.read(path) if r["id"].startswith(S.PREFIX)]
    reg = {(r["id"], r["h"]): r for r in rows if r["kind"] == "reg"}
    want = {(i, str(h)) for i, h in S.all_registered()}
    bad = []
    if set(reg) != want:
        bad.append(f"пары: нет {sorted(want - set(reg))[:3]}, лишнее {sorted(set(reg) - want)[:3]}")
    try:
        sc, sp = code_sha(), params_sha()
        if any(r["code_sha"] != sc or r["params_sha"] != sp for r in reg.values()):
            bad.append("code_sha или params_sha строк не совпали с текущими")
    except Refusal as e:
        bad.append(str(e))
    return bad


def main(a: list) -> list:
    flags = [x for x in a if x.startswith("-") and x != "-"]
    if set(flags) - FLAGS or len(set(flags)) != len(flags) or len(flags) != 1 or len(a) != 1:
        raise SystemExit(f"нужен ровно один из {sorted(FLAGS)}; иное — отказ без записи")
    if flags == ["--check"]:
        bad = check()
        print("ОТКАЗ: " + "; ".join(bad) if bad else "сверка ок")
        raise SystemExit(1 if bad else 0)
    return register(dry="--write" not in a)


if __name__ == "__main__":
    out = main(sys.argv[1:])
    for i, h in out:
        print(i, h)
    print("пар:", len(out), {h: sum(1 for _, x in out if x == h) for h in S.HS}, "N цикла K1U:", S.n_pairs(), "code_sha", code_sha()[:12], "params_sha", params_sha()[:12])
