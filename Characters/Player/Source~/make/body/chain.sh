# chain.sh : 맞춘 몸에서 게임용 자료까지 (뼈 연결 → 옷이 덮는 살 고르기 → 줄이기 → 묶기 → 수치)
set -eo pipefail; waitall(){ local r=0 p; for p in $(jobs -p); do wait "$p" || r=1; done; return $r; }   # 한 단계라도 실패하면 멈춘다
cd "$(dirname "$0")"; rm -f vote_*.npz hid_*.npy; BL="${BLENDER:-/c/Program Files/Blender Foundation/Blender 5.2/blender.exe}"; PY="${PYTHON:-python} -X utf8"
$PY share.py | cut -c1-200
ALL=$($PY -c "
import sys;sys.argv=['x'];import bw3;print(','.join(list(bw3.P.POSES)))"); $PY oa3.py $ALL; [ -f allo.npz ] || $PY oao.py $ALL
for g in ${1:-Boy Girl}; do for k in 0 1 2 3; do "$BL" -b --factory-startup -P vote.py -- $g $k 2>&1 | grep -E "RES|Error" & done; done; waitall
$PY mask.py; cd ../game; $PY body.py 8200; $PY asm.py; $PY chk.py | cut -c1-220
