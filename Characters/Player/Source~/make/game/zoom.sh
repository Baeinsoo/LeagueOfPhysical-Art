# zoom.sh <Boy|Girl> "자세 각도 cx,cz,폭" ... 여섯 장 확대
cd "$(dirname "$0")"; B="$(cygpath -m "$PWD")"; g=$1; shift; i=0
for a in "$@"; do i=$((i+1)); set -- $a; "${BLENDER:-/c/Program Files/Blender Foundation/Blender 5.2/blender.exe}" -b --factory-startup -P gshot.py -- $g "$B/z$i.png" $1 $2 $3 $4 2>&1 | grep -E "Error|line " | grep -v HIP & [ $i = 3 ] && wait; done; wait
${PYTHON:-python} -c "
from PIL import Image
o=Image.new('RGB',(1500,1000))
for i in range($i):o.paste(Image.open(f'z{i+1}.png').convert('RGB').resize((500,500)),((i%3)*500,(i//3)*500))
o.save('zz.png')"
