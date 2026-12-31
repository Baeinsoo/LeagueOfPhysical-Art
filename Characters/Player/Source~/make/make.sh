# make.sh : 처음부터 끝까지 다시 만든다. 결과는 game/out/ (자료)과 game/*.png (그림). README.md 참고.
cd "$(dirname "$0")" || exit 1; PY="${PYTHON:-python} -X utf8"; export BLENDER="${BLENDER:-/c/Program Files/Blender Foundation/Blender 5.2/blender.exe}"
set -eo pipefail; waitall(){ local r=0 p; for p in $(jobs -p); do wait "$p" || r=1; done; return $r; }
( cd body; $PY hairedge.py; for g in Boy Girl; do $PY fit.py $g; ( $PY bw3.py $g E > bw3_$g.txt ) & done; waitall )
( cd game; for g in Boy Girl; do "$BLENDER" -b --factory-startup -P dec.py -- $g 2>&1 | grep -E "RES|Error" & done; waitall )
bash body/chain.sh
( cd bald; $PY nine.py; $PY atlas.py )
