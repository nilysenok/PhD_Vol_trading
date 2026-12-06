"""HARJ-CENTR: собственный реестр кругов центрирования (`docs/plany/harj/CENTR/REESTR.csv`, только дополняется) и счётчики (`CENTR/SCHET.json`). Строки: `reg` — пара (id, h) или (id.T2019, h) зарегистрирована ДО счёта (sha карточки, кода, параметров);
`res` — результат пары: scope dev (М17 dev), full (М17 full, чтение А), test2019 (М17 теста), значение, sha ряда, признак новой информации теста. Счётчик — просмотры full (число full пары = один просмотр) и акты теста 2019;
`SCHET.json` целиком выводится из реестра и начала (`POD/SCHET.json`: full 330, тест 2019 207 актов, 204 уникальные пары), поэтому повторная запись той же пары его не меняет. Печати числа без записи в реестр нет: `ct_shagi.view`."""
from __future__ import annotations

import csv
import fcntl
import json
import math
from datetime import datetime

from . import ct_spec as S

HEADER = ["kind", "id", "h", "krug", "scope", "code_sha", "params_sha", "card_sha", "value", "series_sha", "new_info", "time"]
SCOPES = ("dev", "full", "test2019")


def path():
    return S.DOCS / "REESTR.csv"


def read() -> list:
    if not path().exists():
        return []
    with open(path(), newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _append(rows: list, check) -> list:
    """Под блокировкой самого файла: проверка `check(существующие строки)` (False — не писать) и дописывание `rows` одним действием."""
    path().parent.mkdir(parents=True, exist_ok=True)
    with open(path(), "a+", newline="", encoding="utf-8") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        have = list(csv.DictReader(f))
        if check(have) is False:
            return []
        f.seek(0, 2)
        w = csv.writer(f)
        if not have and f.tell() == 0:
            w.writerow(HEADER)
        for r in rows:
            w.writerow([r.get(c, "") for c in HEADER])
    return rows


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def has_reg(cid: str, h: int, rows=None) -> bool:
    return any(r["kind"] == "reg" and r["id"] == cid and r["h"] == str(h) for r in (read() if rows is None else rows))


def result(cid: str, h: int, scope: str, rows=None):
    return next((r for r in (read() if rows is None else rows) if r["kind"] == "res" and r["id"] == cid and r["h"] == str(h) and r["scope"] == scope), None)


def register(n: int, cells, card_sha: str, code_sha: str) -> list:
    """Регистрация всех пар карточки ДО счёта одним действием. Какая-либо пара уже в реестре — отказ без записи (частичной регистрации нет)."""
    new = [{"kind": "reg", "id": i, "h": str(h), "krug": str(n), "scope": "pair", "code_sha": code_sha, "card_sha": card_sha, "time": now(),
            "params_sha": S.params_sha(next(c for c in cells if i in (c.id, c.t2019_id)), h, i.endswith(".T2019"))} for i, h in S.pairs(cells)]

    def check(have):
        done = [f"{r['id']}.h{r['h']}" for r in have if r["kind"] == "reg" and (r["id"], r["h"]) in {(x["id"], x["h"]) for x in new}]
        if done:
            S.die(f"уже зарегистрированы: {done[:5]}{'…' if len(done) > 5 else ''} (всего {len(done)})")

    _append(new, check)
    return [f"{r['id']}.h{r['h']}" for r in new]


def record(n: int, cid: str, h: int, scope: str, value: float, series_sha: str = "", new_info: int = 1) -> bool:
    """Результат пары. Пары нет в реестре — отказ; результат уже есть — не пишет, возвращает False (счётчик не растёт)."""
    if scope not in SCOPES:
        S.die(f"scope {scope!r}: допустимы {SCOPES}")
    row = {"kind": "res", "id": cid, "h": str(h), "krug": str(n), "scope": scope, "value": repr(float(value)), "series_sha": series_sha, "new_info": str(int(new_info)), "time": now()}

    def check(have):
        reg = next((r for r in have if r["kind"] == "reg" and r["id"] == cid and r["h"] == str(h)), None)
        if reg is None:
            S.die(f"пара ({cid}, h{h}) не зарегистрирована до счёта")
        if result(cid, h, scope, have) is not None:
            return False
        row.update({"code_sha": reg["code_sha"], "params_sha": reg["params_sha"], "card_sha": reg["card_sha"]})

    return bool(_append([row], check))


KIND_PEREKOD, SCOPE_PEREKOD = "perekod", "sovpalo_pobitno"


def perekod_codes(n: int, rows=None) -> set:
    """`code_sha`, принятые для круга n перерегистрацией (`--krug N --perekod`): строки `perekod` с признаком «совпало побитно»."""
    return {r["code_sha"] for r in (read() if rows is None else rows) if r["kind"] == KIND_PEREKOD and r["krug"] == str(n) and r["scope"] == SCOPE_PEREKOD}


def code_accepted(n: int, rows=None, probe: bool = False) -> bool:
    """Текущий `code_sha` принят для круга n перерегистрацией; `probe` — идёт сама перерегистрация (текущий код проверяется как кандидат, записи ещё нет)."""
    return probe or S.code_sha() in perekod_codes(n, rows)


def accept_code(reg: list, n: int, rows=None, probe: bool = False) -> list:
    """Строки регистрации круга, у которых `code_sha` равен текущему, если текущий код принят перерегистрацией; иначе — как записано при регистрации (чужой code_sha остаётся чужим)."""
    cur = S.code_sha() if code_accepted(n, rows, probe) else None
    return [dict(r, code_sha=cur) if cur else r for r in reg]


def last_code(n: int, rows=None) -> str:
    """Последний принятый `code_sha` круга: последняя перерегистрация, иначе записанный при регистрации."""
    rows = read() if rows is None else rows
    rs = [r for r in rows if r["krug"] == str(n) and (r["kind"] == "reg" or (r["kind"] == KIND_PEREKOD and r["scope"] == SCOPE_PEREKOD))]
    return rs[-1]["code_sha"] if rs else ""


def record_perekod(n: int, old: str, card_sha: str, kletok: int, ryadov: int, proof: str) -> bool:
    """Запись перерегистрации (только после полного побитного совпадения): `code_sha` — новый, `params_sha` — старый, `card_sha`, `value` — число клеток, `new_info` — число рядов, `series_sha` — sha256 всех sha рядов.
    Числа и счётчики не затрагивает (строка не `reg` и не `res`). Этот код уже принят — не пишет, возвращает False."""
    row = {"kind": KIND_PEREKOD, "id": f"K{n}", "krug": str(n), "scope": SCOPE_PEREKOD, "code_sha": S.code_sha(), "params_sha": old, "card_sha": card_sha, "value": str(kletok), "series_sha": proof, "new_info": str(ryadov), "time": now()}
    return bool(_append([row], lambda have: False if S.code_sha() in perekod_codes(n, have) else None))


def seen_test(rows=None) -> set:
    """{(h, sha ряда)} теста 2019 по записанным результатам (для признака «без новой информации»)."""
    return {(r["h"], r["series_sha"]) for r in (read() if rows is None else rows) if r["kind"] == "res" and r["scope"] == "test2019" and r["series_sha"]}


def schet(rows: list, start: dict) -> dict:
    """Счётчики из реестра: по кругам и нарастающим итогом от начала."""
    full, t, uniq, bez_n, seen, krugi = start["full"], start["t2019"], start["pary_t2019_unikalnyh"], 0, set(), {}
    for n in sorted({int(r["krug"]) for r in rows}):
        rs = [r for r in rows if int(r["krug"]) == n]
        res = [r for r in rs if r["kind"] == "res"]
        fv = sum(r["scope"] == "full" and math.isfinite(float(r["value"])) for r in res)
        tv = [r for r in res if r["scope"] == "test2019"]
        pairs = {(r["id"], r["h"]) for r in tv} - seen
        bez = sum(r["new_info"] == "0" for r in tv)
        full, t, uniq, bez_n, seen = full + fv, t + len(tv), uniq + len(pairs), bez_n + bez, seen | pairs
        krugi[str(n)] = {"pary_zaregistrirovano": sum(r["kind"] == "reg" for r in rs), "full_v_kruge": fv, "full_nakopl": full, "t2019_v_kruge": len(tv), "t2019_nakopl": t,
                         "t2019_bez_novoj_informacii_v_kruge": bez, "t2019_bez_novoj_informacii_nakopl": bez_n, "t2019_unikalnyh_par_nakopl": uniq}
    return {"nachalo": start, "krugi": krugi, "itogo": {"full": full, "t2019": t, "t2019_bez_novoj_informacii": bez_n, "t2019_unikalnyh_par": uniq}}


def schet_text(rows=None, start=None) -> str:
    return json.dumps(schet(read() if rows is None else rows, S.pod_start() if start is None else start), ensure_ascii=False, indent=1) + "\n"


def schet_file():
    return S.DOCS / "SCHET.json"


def write_schet() -> None:
    schet_file().write_text(schet_text(), encoding="utf-8")


def check_schet() -> list:
    f = schet_file()
    if not f.exists():
        return ["SCHET.json нет"]
    return [] if f.read_text(encoding="utf-8") == schet_text() else ["SCHET.json не равен выводу из реестра и POD/SCHET.json"]
