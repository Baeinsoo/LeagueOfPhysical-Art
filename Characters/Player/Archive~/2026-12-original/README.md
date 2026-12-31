# 선수 원본 (2026-12, 약 2.3등신)

비율을 바꾸기 전, 머리·손·신발이 큰 처음 선수 모델 한 벌이다. 새 비율(약 2.6등신)로 바꾸면서
`Characters/Player/`가 덮이더라도 이 폴더는 그대로 둔다. 폴더 이름 끝의 `~` 때문에 Unity가 읽지 않으므로
게임 용량에는 들어가지 않는다.

| 파일 | 내용 |
|---|---|
| `Concept.png` | 기준이 된 소년·소녀 그림 (클라 저장소 `Docs/Art/PlayerPair-Concept.png`와 같은 파일) |
| `Player.fbx` | 게임에 쓰던 모델 (뼈대, 소년·소녀 머리·옷·신발) |
| `Materials/`, `Textures/` | 재질과 그림 |
| `Source~/` | FBX를 만드는 재료 (메시, 뼈대, 가중치, 자세) |

같은 시점의 저장소 전체에는 `player-original-2026-12` 태그를 달았다.

- 아트: `230fcfb`
- 클라: `c7bc31b1` (모델을 만드는 `Tools/Blender`, 불러오는 `Assets/Characters/Chibi`, 동작 포함)

## 되돌리기

1. 이 폴더의 `Player.fbx`, `Materials/`, `Textures/`, `Source~/`를 `.meta`까지 `Characters/Player/`에 덮어쓴다.
2. 클라의 `Tools/Blender`와 `Assets/Characters/Chibi`를 `player-original-2026-12` 태그의 것으로 되돌린다.
   뼈대 길이와 동작, 물건 쥐는 자리가 이 모델에 맞춰져 있어 모델만 바꾸면 어긋난다.
3. Unity 메뉴 `LOP/Chibi/Import Player Model`, `LOP/Chibi/Build Prefab`을 차례로 누른다.
