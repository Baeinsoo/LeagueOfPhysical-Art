# 선수 몸·머리·표정 다시 만들기

`Source~/player_mesh.npz`, `player_weights.npz`와 `Textures`의 머리·표정 그림을 만드는 도구와 재료다.
설계는 `league-of-physical/docs/superpowers/specs/2026-12-31-player-base-body-design.md`.

## 돌리는 법
```bash
PYTHON=<numpy·scipy·Pillow가 있는 파이썬> BLENDER=<블렌더 5.2> bash make.sh
```
약 2분 걸린다. 결과는 `game/out/*.npz`와 `game/{Head,Face,FaceMask,HairMask}_*.png`이고, 같은 재료면 같은 값이 나온다.
결과를 `Source~`와 `Textures`에 복사한 다음 클라 저장소에서 FBX를 만들고 에디터 메뉴로 넣는다.

1. `blender -b --factory-startup -P Tools/Blender/player_rig.py -- <출력.fbx>`
2. 메뉴 `LOP/Chibi/Import Player Model` → `LOP/Chibi/Build Prefab`

## 순서
| 단계 | 파일 | 하는 일 |
|---|---|---|
| 1 | `body/hairedge.py` | 머리카락 가장자리를 새 머리에 맞춘다 |
| 2 | `body/fit.py` | 이어진 몸(`whole2.npz`)을 지금 게임 캐릭터의 살과 옷 안쪽에 맞춘다. 겨드랑이가 꺾이는 자리는 옷 속 깊이 둔다 |
| 3 | `body/bw3.py` | 뼈 연결 값을 푼다 |
| 4 | `game/dec.py` | 옷·머리카락·머리의 삼각형을 줄인다(블렌더) |
| 5 | `body/share.py` | 옷과 맞닿는 살에 옷과 같은 값을 준다. 겨드랑이와 다리 사이를 다듬는다 |
| 6 | `body/oa3.py` · `oao.py` · `vote.py` · `mask.py` | 옷이 늘 가리는 면을 광선 투표로 고른다 |
| 7 | `game/body.py` | 두 몸을 같은 순서로 줄인다. 점 구성이 같게 남는다 |
| 8 | `game/asm.py` | 한 파일로 묶는다 |
| 9 | `bald/nine.py` · `atlas.py` | 표정 아홉 칸과 민얼굴 바탕, 머리카락 표시 그림을 만든다. 눈은 칸 높이 0.271 위, 입은 아래에 둔다(셰이더가 거기서 가른다) |

확인용: `game/chk.py`(반대쪽 뼈, 옷 밖으로 나온 살), `game/zoom.sh`(자세를 정해 확대해서 그린다), `body/sec.py`(겨드랑이 단면).

## 재료
- `../../Archive~/2026-12-original` — 바꾸기 전 원본. 옷·머리카락·손 모양과 표정 그림이 여기서 나온다.
- `body/first/` — 몸의 첫 격자를 만들 때 쓴 옛 뼈대와 뼈 연결 풀이.
- `body/whole2.npz` — 팔·다리·몸통·목을 이은 첫 몸. `body/v_*E.npz`는 그때의 뼈 연결 값.
- `bald/p_*`(대머리와 귀) · `e_*`(떼어 낸 머리카락) · `h_*` · `o_*` · `c_*` · `tt_*` — 원래 머리에서 머리카락을 떼고 얼굴을 고르게 편 중간 결과.

## 새 옷을 넣을 때
몸(2·3번)은 고치지 않는다. 다만 **지금 도구는 처음 옷 한 벌만 안다** — 옷을 `Archive~`의 원본에서 읽고(`dec.py`·`share.py`·`oa3.py`·`asm.py`),
옷이 가리는 면도 원래 게임 캐릭터의 모습을 정답으로 삼아 고른다(`oao.py`·`vote.py`). `Source~`에 옷만 더하고 돌리면 새 옷이 빠진 채 끝난다.
첫 새 옷을 만들 때 옷을 읽는 곳을 옷마다 고를 수 있게 바꾸고, 가리는 면은 원래 모습과 비교하지 말고 새 옷과 몸만으로 고르게 한다.
