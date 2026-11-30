#!/bin/zsh
# Общая проверка копии gl3-v (Ж-321): pytest tests/test_gl3v_*.py четырьмя параллельными частями
# и `--check` модулей из списка scripts/gl3v_check_moduli.txt. Только чтение рядов и отчётов.
# Использование: zsh scripts/gl3v_check.sh <каталог логов>   → RC=0, если всё зелёное.
set -u
ROOT="${0:A:h:h}"
LOG="${1:?каталог логов}"
mkdir -p "$LOG"
cd "$ROOT" || exit 2
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONWARNINGS=ignore
files=(tests/test_gl3v_*.py)
n=4
pids=()
for i in {1..$n}; do
  part=()
  for ((j = i; j <= ${#files}; j += n)); do part+=("${files[j]}"); done
  python3 -m pytest -q -p no:cacheprovider -o addopts="" "${part[@]}" < /dev/null > "$LOG/pytest_$i.log" 2>&1 &
  pids+=($!)
done
rc=0
for i in {1..$n}; do
  # код возврата каждой части: аварийное завершение (segfault, класс № 152) — красное
  wait ${pids[i]} || { rc=1; echo "pytest часть $i: rc ≠ 0" >> "$LOG/pytest_rc.txt"; }
  grep -qE "^(FAILED|ERROR) " "$LOG/pytest_$i.log" && rc=1
done
snap_before=$(git status --porcelain --untracked-files=no | shasum)
grep -hE "^(FAILED|ERROR) " "$LOG"/pytest_*.log | sort > "$LOG/red_tests.txt"
: > "$LOG/checks.log"
while read -r line; do
  [[ -z "$line" || "$line" == \#* ]] && continue
  if eval "python3 -W ignore -m $line" < /dev/null > "$LOG/chk_tmp.log" 2>&1; then
    w=$(grep -ciE "предупрежд|warning|!=" "$LOG/chk_tmp.log")
    echo "OK   $line${w:+  (строк с предупреждениями: $w)}" >> "$LOG/checks.log"
  else
    echo "RED  $line" >> "$LOG/checks.log"; tail -5 "$LOG/chk_tmp.log" | sed 's/^/     /' >> "$LOG/checks.log"; rc=1
  fi
done < scripts/gl3v_check_moduli.txt
rm -f "$LOG/chk_tmp.log"
# проверки только читают: отслеживаемые файлы не изменились
if [[ "$(git status --porcelain --untracked-files=no | shasum)" != "$snap_before" ]]; then
  # при параллельной работе листов изменения могут быть чужими: строка-предупреждение, разбор — вручную
  echo "ВНИМАНИЕ: за время проверки изменились отслеживаемые файлы (проверка или параллельный лист)" >> "$LOG/checks.log"
fi
echo "pytest:"; tail -qn1 "$LOG"/pytest_*.log
echo "красных тестов: $(wc -l < "$LOG/red_tests.txt")"
echo "--check красных: $(grep -c '^RED' "$LOG/checks.log")"
echo "RC=$rc"
exit $rc
