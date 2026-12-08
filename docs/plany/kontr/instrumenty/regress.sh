#!/bin/sh
# Пересчёт кругов A..B в переданный каталог и побайтное сравнение с docs/plany/kontr/pravila/.
# Запуск: regress.sh A B каталог
# Печатает строку на каждое расхождение и последней строкой «sravneno fajlov: X; plohih priznak: Y».
# Запись — только в переданный каталог. Пустой запуск (X = 0) считается ошибкой: Y = 1.
if [ "$#" -ne 3 ]; then
  echo "usage: regress.sh A B katalog" >&2
  exit 2
fi
A=$1
B=$2
OUT=$3
ROOT=$(cd "$(dirname "$0")/../../../.." && pwd)
PRAVILA="$ROOT/docs/plany/kontr/pravila"
mkdir -p "$OUT" || exit 2
X=0
Y=0
N=$A
while [ "$N" -le "$B" ]; do
  if ! (cd "$ROOT" && python3 -m moex_volatility.kontr.pravila.krug --karta "$N" --out "$OUT" >/dev/null 2>"$OUT/.err_$N"); then
    echo "krug $N: oshibka zapuska"
    Y=$((Y + 1))
  fi
  for F in "$OUT"/KRUG_"$N" "$OUT"/KRUG_"$N"_* "$OUT"/KRUG_"$N".*; do
    [ -f "$F" ] || continue
    NAME=$(basename "$F")
    X=$((X + 1))
    if [ ! -f "$PRAVILA/$NAME" ]; then
      echo "net v pravila: $NAME"
      Y=$((Y + 1))
    elif ! cmp -s "$F" "$PRAVILA/$NAME"; then
      echo "raznye: $NAME"
      Y=$((Y + 1))
    fi
  done
  N=$((N + 1))
done
if [ "$X" -eq 0 ]; then
  Y=1
fi
echo "sravneno fajlov: $X; plohih priznak: $Y"
