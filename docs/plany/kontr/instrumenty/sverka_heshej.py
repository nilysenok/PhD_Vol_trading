"""Сверка хэшей VERIFY_<id>.md с текущими sha_koda, sha_dannyh, sha_varianta_json и последней строки-вердикта. Печатает VSE_OK, если всё совпало."""
import re
import sys
from pathlib import Path

from moex_volatility.kontr.pravila import dannye_tf, sborka_zagruzka

DOC = Path("docs/plany/kontr/pravila")
kod, dan = dannye_tf.sha_koda(), dannye_tf.sha_dannyh()
print("kod", kod[:12], "dannye", dan[:12])
vse = True
for id_ in sys.argv[1:]:
    txt = (DOC / f"VERIFY_{id_}.md").read_text(encoding="utf-8")
    h = dict(re.findall(r"^(sha_\w+): ([0-9a-f]{64})\s*$", txt, flags=re.M))
    js = sborka_zagruzka.hesh_json(DOC / "varianty" / f"{id_}.json")  # сборка: файл + файлы членов; обычный вариант: хэш файла
    ok = (h.get("sha_koda") == kod, h.get("sha_dannyh") == dan, h.get("sha_varianta_json") == js)
    posl = [x for x in txt.splitlines() if x.strip()][-1]
    verd = posl == "ВЕРДИКТ: подтверждено" or posl.startswith("ВЕРДИКТ: не подтверждено")
    print(id_, *ok, posl[:60])
    vse = vse and all(ok) and verd
print("VSE_OK" if vse else "NE_OK")
