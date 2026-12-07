"""Ц18г: пакет «для лучшего варианта» — соседи и фразы описания с полем `portfel` (C_KONTRAKT_DOP6.md, раздел 6).

Сосед портфеля — сдвиг ВСЕГО портфеля на шаг: у каждого участника, имеющего параметр p, применён его j-й сдвиг. Доля, K и `razmer` не сдвигаются.
Прежний список сдвигов одного описания приходит параметром `sdvigi(op, bar) -> [(parametr, подпись, описание)]` (встречного импорта нет).
Данных не читает. Файл вне маски `c_*.py` (`sha_koda`)."""
from __future__ import annotations

import copy
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_portfel as CP  # noqa: E402
import luchshij_c_tekst as TX  # noqa: E402

PRISTAVKA = "portfel."


def _razlichiya(uchastnik: dict, baza: dict) -> dict:
    """Замена участника относительно базы: поле → значение целиком, выключенное — None (как канон раздела 1)."""
    return {p: uchastnik.get(p) for p in set(uchastnik) | set(baza) if uchastnik.get(p) != baza.get(p)}


def _normal(opisanie, variant):
    try:
        return variant.normalizovat(copy.deepcopy(opisanie))
    except ValueError:
        return None


def _gruppy(spiski: list) -> dict:
    """{p: {номер участника: [(подпись, описание), …]}} — порядок p по первой выдаче в каноне участников."""
    gr = {}
    for i, spisok in enumerate(spiski):
        for p, kuda, nov in spisok:
            gr.setdefault(p, {}).setdefault(i, []).append((kuda, nov))
    return gr


VREMYA = re.compile(r"\d\d:\d\d")


def _chislo(t):
    try:
        return float(t.replace(",", "."))
    except ValueError:
        return None


def _dvizhenie(a, b):
    """Сдвиг одного участника «a→b» одним числом (минуты для времени, разность для числа) или None, если подпись иного вида."""
    ta, tb = VREMYA.findall(a), VREMYA.findall(b)
    if ta and len(ta) == len(tb):
        d = {int(y[:2]) * 60 + int(y[3:]) - int(x[:2]) * 60 - int(x[3:]) for x, y in zip(ta, tb)}
        return ("min", d.pop()) if len(d) == 1 else None
    ca, cb = _chislo(a), _chislo(b)
    return None if ca is None or cb is None else ("chislo", round(cb - ca, 6))


def _podpis_soseda(kudy: list) -> str:
    """Подпись «было→стало» соседа портфеля по подписям всех участников с параметром: исходные одинаковы — как у первого; разные — сдвиг
    словами «все → …» (с «→» ради `opisat_soseda`; он сам ставит пробелы вокруг стрелки, свои не нужны); сдвиг не общий, но новое значение общее — оно; иначе — подписи через «; »."""
    pary = [k.split("→", 1) for k in kudy]
    if len({a for a, _ in pary}) == 1:
        return kudy[0]
    dv = {_dvizhenie(a, b) for a, b in pary}
    if len(dv) == 1 and None not in dv:
        rod, d = dv.pop()
        if rod == "min":
            return f"все→{abs(d)} мин {'раньше' if d < 0 else 'позже'}"
        return f"все→{'−' if d < 0 else '+'}{abs(d):g}".replace(".", ",")
    if len({b for _, b in pary}) == 1:
        return f"все→{pary[0][1]}"
    return "; ".join(dict.fromkeys(kudy))


def _sosed(op, uch, baza, sdvigi_bazy, po_uch, j, variant):
    """Описание соседа (p, j) или None: участник недопустим, совпали два участника или собранное описание отказано."""
    novye = []
    for i, u in enumerate(uch):
        novye.append(_normal(po_uch[i][j][1], variant) if i in po_uch else u)
    if any(n is None for n in novye):
        return None
    b = _normal(sdvigi_bazy[j], variant) if j < len(sdvigi_bazy) else None
    b = baza if b is None else b
    return _normal({**b, "portfel": [_razlichiya(n, b) for n in novye], "razmer": op["razmer"]}, variant)


def sosedi(op, variant, sdvigi):
    """Допустимые соседи портфеля `op` (канон): [{parametr, kuda, opisanie, hash}] без повторов и без самой базы.
    `parametr` = «portfel.» + имя; соседа по p нет, если у имеющих p участников число сдвигов разное."""
    bar = {"H1": 60, "M10": 10}[op["tf"]]
    uch = CP.uchastniki(op)
    baza = variant.normalizovat({k: v for k, v in op.items() if k not in ("portfel", "razmer")})
    sd_bazy = {}
    for p, _, nov in sdvigi(baza, bar):
        sd_bazy.setdefault(p, []).append(nov)
    hash_bazy, vidyeno, itog = variant.hash_opisaniya(op), set(), []
    for p, po_uch in _gruppy([sdvigi(u, bar) for u in uch]).items():
        chisla = {len(spisok) for spisok in po_uch.values()}
        if len(chisla) != 1:
            continue
        for j in range(chisla.pop()):
            kan = _sosed(op, uch, baza, sd_bazy.get(p, []), po_uch, j, variant)
            h = variant.hash_opisaniya(copy.deepcopy(kan)) if kan is not None else None
            if h is not None and h != hash_bazy and h not in vidyeno:
                vidyeno.add(h)
                itog.append({"parametr": PRISTAVKA + p, "kuda": _podpis_soseda([po_uch[i][j][0] for i in sorted(po_uch)]), "opisanie": kan, "hash": h})
    return itog


def _znachenie(x) -> str:
    if x is None:
        return "выключено"
    if isinstance(x, bool):
        return "да" if x else "нет"
    if isinstance(x, (int, float)):
        return TX._n(x)
    if isinstance(x, (list, tuple)):
        return ", ".join(_znachenie(e) for e in x)
    return str(x)


UMOLCHANIYA = {"otbor_bumag.min_mes": 6, "otbor_bumag.porog": 0.0, "otbor_bumag.okno_mes": None}  # умолчания внутри словаря — в текст не выносятся
SHAG_OTBORA = {"mesyac": "месяц", "kvartal": "квартал", "polgoda": "полгода"}


def _slovar_slovami(pole, d) -> str:
    """Словарное поле участника при выключенном у базы: «по прошлому результату» (отбор) и названные ключи не по умолчанию; неназванный — отказ."""
    chasti = ["по прошлому результату"] if pole == "otbor_bumag" else []
    for k in sorted(d):
        if f"{pole}.{k}" in UMOLCHANIYA and d[k] == UMOLCHANIYA[f"{pole}.{k}"]:
            continue
        nazv = TX.NAZVANIYA.get(f"{pole}.{k}")
        if nazv is None:
            raise TX.OtkazTeksta(f"у отличия участника портфеля {pole + '.' + k!r} нет русского названия")
        chasti.append(f"{nazv} {SHAG_OTBORA.get(d[k], _znachenie(d[k])) if k == 'shag' else _znachenie(d[k])}")
    return ", ".join(chasti)


def _chasti(pole, novoe, staroe) -> list:
    """[(имя из `NAZVANIYA`, значение словами)] для одной заменённой пары «поле → значение»; словарь при выключенном у базы — одной фразой,
    при словаре у базы — по ключам; `okno_vhoda` — начало и конец."""
    if pole == "okno_vhoda" and isinstance(novoe, list) and isinstance(staroe, list):
        return [(f"okno_vhoda[{i}]", _znachenie(novoe[i])) for i in (0, 1) if novoe[i] != staroe[i]]
    if pole == "vtoroe" and isinstance(novoe, dict) and isinstance(staroe, dict):  # второе правило: его поля и вес — с пометкой
        no, so = novoe.get("opisanie") or {}, staroe.get("opisanie") or {}
        r = [("vtoroe." + k, _znachenie(no.get(k))) for k in sorted(set(no) | set(so)) if no.get(k) != so.get(k)]
        return r + ([("ves_pervogo", _znachenie(novoe.get("ves_pervogo")))] if novoe.get("ves_pervogo") != staroe.get("ves_pervogo") else [])
    if isinstance(novoe, dict) and pole == "otbor_bumag" and not isinstance(staroe, dict):
        return [(pole, _slovar_slovami(pole, novoe))]
    if isinstance(novoe, dict):
        staroe = staroe if isinstance(staroe, dict) else {}
        return [(f"{pole}.{k}", _znachenie(novoe.get(k))) for k in sorted(set(novoe) | set(staroe))
                if novoe.get(k) != staroe.get(k) and not (f"{pole}.{k}" in UMOLCHANIYA and novoe.get(k) == UMOLCHANIYA[f"{pole}.{k}"])]
    if novoe is None and isinstance(staroe, dict):
        return [(pole, "без отбора" if pole == "otbor_bumag" else "выключено")]
    return [(pole, _znachenie(novoe))]


def _otlichiya(zamena: dict, baza: dict) -> str:
    if not zamena:
        return "как база"
    chasti = []
    for pole in sorted(zamena):
        for imya, x in _chasti(pole, zamena[pole], baza.get(pole)):
            vt = imya.startswith(TX.VTOROE)
            nazv = TX.NAZVANIYA.get(imya[len(TX.VTOROE):] if vt else imya)
            if nazv is None:
                raise TX.OtkazTeksta(f"у отличия участника портфеля {imya!r} нет русского названия")
            nazv += " (второе правило)" if vt else ""
            chasti.append(f"{nazv}: {x}")
    return "; ".join(chasti)


def slovami(op) -> list:
    """Абзацы о портфеле: число участников, доля 1/K, отличия каждого от базы, правила счёта (раздел 6 ДОП6)."""
    zameny, K = op["portfel"], len(op["portfel"])
    baza = {k: v for k, v in op.items() if k not in ("portfel", "razmer")}
    s = TX._abzac(f"Портфель правил: {K} участников, доля каждого 1/{K}; участник — правило выше с заменой полей (отличия от него), позиция "
                  f"бумаги — сумма долей позиций участников.")
    for i, z in enumerate(zameny, 1):
        s += TX._abzac(f"Участник {i}: {_otlichiya(z, baza)}.")
    return s + TX._abzac("Каждый участник считается отдельно полным правилом со своими местами «не больше N бумаг» и своим отбором бумаг; "
                         "комиссия — с изменения суммарной позиции бумаги; сделка для «без лучших сделок» — сделка участника с его долей.")


if __name__ == "__main__":
    import c_variant as V
    import luchshij_c_ustoj as US
    a = V.normalizovat({"strategiya": "S6", "tf": "M10", "rezhim": "proboj", "storony": "long", "otkl_atr": 0.5, "okno_vhoda": ["11:00", "17:00"],
                        "perenos": True, "derzhat_dnej": 1, "vremya_vyhoda": "10:00",
                        "portfel": [{"otkl_atr": 0.4}, {"otkl_atr": 0.6}]})
    ss = US.sosedi(a)
    assert any(s["parametr"] == "portfel.otkl_atr" for s in ss) and all(V.hash_opisaniya(s["opisanie"]) == s["hash"] for s in ss)
    assert "доля каждого 1/2" in "\n".join(slovami(a))
    print("luchshij_c_portfel: самопроверка пройдена", len(ss))
