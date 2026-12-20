# 런웨이 동작 분류: walking, pose, turn

패션쇼 런웨이 영상에서 MediaPipe로 3D 관절 좌표를 뽑아서, 1초(30프레임)마다 모델이 지금 무엇을 하고 있는지 분류해 봤다.

걷는 중(walking), 멈춰서 포즈 중(pose), 돌아서는 중(turn) 세 가지다.

<br>

<table>
<tr>
<td align="center"><img src="results/readme/demo.gif" height="400"><br>직접 찍은 테스트 영상에 예측 띄운 것</td>
<td align="center"><img src="results/readme/unity.gif" height="270"><br>같은 관절로 Unity 캐릭터를 움직인 것</td>
</tr>
</table>

<br>

| | 베이스라인 MLP (CE) | 최종 모델 (wce_yn) |
|---|:---:|:---:|
| val Macro F1 (2025 쇼) | 0.803 | 0.929 |
| test Macro F1 (직접 찍은 영상) | 0.474 | 0.791 |

최종 모델은 베이스라인이랑 같은 MLP에 두 가지만 더했다.

- 클래스 가중 CE
- 몸 방향 정규화

<br>

---

## 개요

### 클래스

![클래스 예시](results/readme/classes.jpg)

- walking: 일정한 속도로 걷는 구간. 멈추려고 속도 줄이는 마지막 걸음부터는 뺐다.
- pose: 발을 고정하고 정면을 보고 멈춰 선 구간.
- turn: 다리를 들어 돌기 직전부터 다시 걷는 첫 걸음까지. 동작 자체가 짧아서 1~1.6초 정도다.

<br>

### 데이터

| 항목 | 내용 |
|---|---|
| 학습·검증 데이터 | Victoria's Secret Fashion Show 2024, 2025, 2026 방송에서 직접 골라 자른 클립 36개 (클래스당 12개) |
| 분할 | 쇼 단위로 나눔. train = 2024, 2026 쇼 (클래스당 7클립), val = 2025 쇼 (클래스당 5클립) |
| 입력 | MediaPipe 3D 관절 33개 × (x, y, z) = 99차원, 30프레임 창, 창 간격 15프레임 |
| 창 개수 | train 86개 (pose 21, turn 9, walking 56), val 36개 (9, 7, 20) |
| 라벨 번호 | pose 0, turn 1, walking 2 |
| 모델 | MLP 2970 → 128 → 64 → 3 |
| 학습 조건 | Adam 0.001, 배치 16, 30에폭, 시드 42, 체크포인트는 val 정확도가 제일 높은 에폭 |

<br>

### 테스트 영상

학습에 전혀 안 쓴 영상을 직접 찍었다. 사람, 장소, 카메라가 다 다르다.

마지막 뒷모습 걷기는 학습 데이터에 아예 없는 각도라서, 처음 보는 장면에 얼마나 버티는지도 같이 볼 수 있다.

![테스트 영상 구간](results/readme/test_segments.jpg)

영상은 저작권이랑 용량 문제로 안 올렸다.

대신 키포인트(.npz), 데이터셋(.npy), 학습된 모델(.pth), 로그, 결과는 다 올려 뒀다. 영상 없이도 학습부터 테스트 평가까지 다시 돌려볼 수 있다.

<br>

---

## 1. 환경 설치

Python 3.10 기준이다. 명령어는 전부 이 README가 있는 폴더에서 실행하면 된다.

```bash
conda create -n runway python=3.10
conda activate runway
pip install -r requirements.txt
```

requirements.txt에는 실제로 쓴 버전을 그대로 적어 뒀다.

- torch 2.14.1
- mediapipe 0.10.21
- opencv-python 4.11.0.86
- pandas 2.3.3
- numpy 1.x
- viser 1.1.1 (3D 뷰어용, 선택)

<br>

---

## 2. 학습

### 전체 흐름

![파이프라인](results/readme/pipeline.png)

레포에는 영상이 없으니까 p2부터 돌리면 된다. 키포인트는 `data/raw_keypoints/`에 이미 들어 있다.

<br>

### 최종 모델 다시 돌리기

| 순서 | 스크립트 | 하는 일 | 나오는 파일 |
|:---:|---|---|---|
| 1 | `p2_create_dataset.py` | 키포인트를 30프레임 창으로 자르고 쇼 단위로 train, val 나누기 | `data/dataset/` |
| 2 | `p3_train_mlp.py` | 최종 모델 학습 | `checkpoints/best_mlp_wce_yn.pth` |
| 3 | `eval_baseline.py` | val 평가 | `logs/wce_yn_eval.txt` |
| 4 | `p4_predict.py` | 테스트 영상 프레임별 평가 | `results/test_wce_yn.txt` 등 |
| 5 | `save_confusion_matrix.py` | 혼동 행렬 그림 저장 | `results/confusion_matrix_*.png` |

```bash
python scripts/p2_create_dataset.py
python scripts/p3_train_mlp.py --loss wce --yaw-norm
python scripts/eval_baseline.py --loss wce --yaw-norm
python scripts/p4_predict.py --demo-model wce_yn
python scripts/save_confusion_matrix.py
```

다 돌리면 val 정확도 0.944, Macro F1 0.929, test Macro F1 0.791이 나온다.

다른 컴퓨터에서 영상 없이 키포인트만으로 처음부터 돌려서 같은 값이 나오는 것도 확인했다.

수업 템플릿에 있던 p1_2 ~ p1_4는 Unity 시각화용 후처리(바닥 높이, 루트 모션, 관절 보정)라서 분류에는 안 썼다. p1_2를 넣고도 돌려봤는데 val Macro F1이 0.929에서 0.823으로 떨어져서 뺐다.

<br>

### 실험 8개

실험마다 하나씩만 바꾸고 나머지 조건은 다 똑같이 뒀다.

| # | 이름 | 바꾼 것 | 옵션 |
|:---:|---|---|---|
| 1 | ce | 베이스라인 | `--loss ce` |
| 2 | wce | 클래스 가중 CE | `--loss wce` |
| 3 | focal | Focal loss, γ=2 | `--loss focal` |
| 4 | focal_alpha | Focal + 클래스 가중치 | `--loss focal_alpha` |
| 5 | wce_do | wce + Dropout 0.3 | `--loss wce --dropout 0.3` |
| 6 | wce_yn (최종) | wce + 몸 방향 정규화 | `--loss wce --yaw-norm` |
| 7 | wce_yn_za | wce_yn + z 축소 증강 | `--loss wce --yaw-norm --z-aug` |
| 8 | wce_yn_cnn | wce_yn + 1D CNN | `--loss wce --yaw-norm --model cnn` |

학습이랑 평가에 같은 옵션을 붙이면 된다. 예를 들어 3번은 이렇게 돌린다.

```bash
python scripts/p3_train_mlp.py --loss focal
python scripts/eval_baseline.py --loss focal
```

클래스 가중치는 train 창 개수에 반비례하게 줬다. (pose 0.81, turn 1.89, walking 0.30)

몸 방향 정규화는 창마다 처음 3프레임의 골반 방향이 같은 쪽을 보도록 창 전체를 세로축 기준으로 돌리는 것이다. 카메라 기준으로 어느 쪽을 보는지보다, 몸이 어떻게 움직이는지를 보게 하려고 넣었다.

결과 파일 이름은 실험 이름을 따라간다.

- `checkpoints/best_mlp_<이름>.pth`
- `logs/<이름>_train.txt`
- `logs/<이름>_eval.txt`

<br>

---

## 3. 데모 실행

```bash
python scripts/p4_predict.py --demo-model wce_yn
```

테스트 영상의 매 프레임마다, 그 프레임을 가운데 둔 30프레임 창으로 예측한다. 그리고 `data/test_keypoints/test_video_labels.csv`의 정답 구간이랑 비교한다.

구간 경계 프레임이랑 영상 앞뒤 15프레임은 평가에서 빼서, 373프레임으로 평가했다.

| 나오는 파일 | 내용 |
|---|---|
| `results/test_<모델>.txt` | 정확도, 클래스별 F1, 혼동 행렬 |
| `results/test_summary.csv` | 모델 8개 비교 |
| `results/test_segments.csv` | 정면 걷기, 포즈, 턴, 뒷모습 걷기 구간별 정확도 |
| `results/demo_wce_yn.mp4` | 예측 띄운 데모 영상 (테스트 영상이 있을 때만) |

레포에는 테스트 영상이 없어서, 그냥 돌리면 키포인트만으로 평가하고 데모 영상은 건너뛴다.

데모 영상까지 보려면 테스트 영상을 `data/test_videos/test_video.mp4`에 넣고 돌리면 된다. 프레임마다 예측, 정답, 맞았는지, 클래스별 확신도가 영상 위에 뜬다.

- 다른 영상으로 해보려면 `--video <영상> --labels <정답 구간 csv> --extract`로 키포인트를 새로 뽑아서 평가하면 된다.
- `--smooth 7`을 주면 앞뒤 7프레임 확률을 평균해서 예측한다. 해봤는데 별 차이가 없어서 최종 결과엔 안 썼다.

<br>

### 키포인트 3D 뷰어 (선택)

```bash
python scripts/view_keypoints.py
```

실행한 다음 같은 컴퓨터의 브라우저에서 http://localhost:8080 을 열면 클립 36개를 3D 스켈레톤으로 볼 수 있다. 내 컴퓨터에서 띄우는 주소라서, 레포를 받아서 직접 실행해야 열린다.

클립을 고르고 프레임을 넘기면, 그 프레임이 몇 번째 창인지, val에서 틀린 창인지도 같이 나온다. 데이터 고를 때 관절이 제대로 잡혔는지, 틀린 창에서 무슨 자세였는지 확인하려고 만들었다.

`data/raw_videos/<class>/<clip>.mp4`가 있으면 원본 영상 위에 2D 관절도 겹쳐서 보여 준다.

![키포인트 3D 뷰어](results/viser_viewer.png)

위 화면은 val에서 모든 모델이 틀린 2025_pose_05 클립이다.

날개 의상 때문에 손 관절이 날개 끝에 잡혀서 팔이 벌어져 있고, 오른쪽 패널에 틀린 창(pose를 walking으로)이 표시된다.

<br>

---

## 4. 결과

### 실험별 Macro F1

| # | 실험 | val (2025 쇼, 36창) | test (직접 찍은 영상, 373프레임) |
|:---:|---|:---:|:---:|
| 1 | ce (베이스라인) | 0.803 | 0.474 |
| 2 | wce | 0.874 | 0.627 |
| 3 | focal | 0.831 | 0.627 |
| 4 | focal_alpha | 0.846 | 0.625 |
| 5 | wce_do | 0.874 | 0.622 |
| 6 | wce_yn (최종) | 0.929 | 0.791 |
| 7 | wce_yn_za | 0.929 | 0.778 |
| 8 | wce_yn_cnn | 0.673 | 0.555 |

최종 모델은 val Macro F1이 제일 높은 걸로 골랐고, 같으면 더 단순한 쪽으로 했다. 6번이랑 7번이 같아서 6번을 골랐다.

![실험 8개의 Macro F1](results/experiment_macro_f1.png)

<br>

### 테스트 구간별 정확도

| 구간 | 베이스라인 ce | 최종 wce_yn |
|---|:---:|:---:|
| 정면 걷기 | 100% | 100% |
| 포즈 | 38% | 84% |
| 턴 | 100% | 100% |
| 뒷모습 걷기 | 0% | 44% |

테스트 영상 전체를 시간순으로 놓고 보면 아래와 같다. 맨 위가 정답, 아래 세 줄이 모델별 예측이다.

![테스트 영상 프레임별 예측](results/test_timeline.png)

베이스라인이랑 wce는 뒷모습 걷기를 전부 turn으로 봤다. 최종 모델은 walking이랑 pose를 왔다 갔다 한다.

<br>

### 틀린 장면

![최종 모델 예측 예시](results/readme/predictions.jpg)

포즈에서 틀린 15프레임은 전부 포즈 시작이랑 끝이다. 프레임을 가운데 둔 30프레임 창이 앞의 걷기나 뒤의 턴을 같이 담아서 그렇다.

뒷모습 걷기는 두 발이 모이는 순간마다 pose로 넘어간다. 학습 데이터에 없는 각도라서 그런 것으로 보인다.

<br>

### 혼동 행렬

행이 정답, 열이 예측이다. 각 그림에서 왼쪽이 val, 오른쪽이 테스트 영상이다.

<table>
<tr>
<td align="center">최종 모델 wce_yn<br><img src="results/confusion_matrix_wce_yn.png" width="420"></td>
<td align="center">베이스라인 ce<br><img src="results/confusion_matrix_ce.png" width="420"></td>
</tr>
</table>

eval_baseline이랑 p4 결과 파일에서 혼동 행렬을 읽어서 그린 것이다.

다른 실험도 그리려면 `python scripts/save_confusion_matrix.py --names wce focal`처럼 이름만 바꾸면 된다.

<br>

### 정리

- 제일 효과가 컸던 건 몸 방향 정규화였다. 베이스라인이랑 wce는 테스트의 뒷모습 걷기 126프레임을 전부 turn으로 봤는데, 정규화를 넣고 나서 이 오류가 없어졌다. test 턴 F1도 0.30에서 0.90으로 올랐다.

- 클래스 불균형은 가중 CE로 충분했다. Focal loss나 Dropout은 이것보다 나아지지 않았다.

- 1D CNN은 포즈를 잘 못 잡았다. (test 포즈 29%) 시간축으로 평균을 내면서 어떤 자세로 서 있는지가 뭉개졌다.

- val이랑 test 차이는 대부분 뒷모습 걷기에서 나왔다. 이 구간을 빼면 test 정확도가 0.94로 val이랑 비슷하다.

<br>

### 한계

- 시드 하나로만 학습했고, val이 36창밖에 안 돼서 한두 창 차이로도 점수가 꽤 움직인다.
- 테스트 영상은 한 사람이 찍은 한 편뿐이다.
- 날개 의상처럼 팔이 가려진 클립은 관절이 흔들려서 틀리기도 하는데, 관절을 따로 보정하지는 않았다.

자세한 진단이랑 해석은 보고서에 정리했다.

<br>

---

## 폴더 구조

```
data/
  raw_keypoints/<class>/<년도>_<class>_<번호>.npz   학습·검증 클립 36개 키포인트
  dataset/                       p2 결과 (X_train, y_train, X_val, y_val, labels.json, counts.json)
  test_keypoints/                테스트 영상 키포인트, 정답 구간 csv

checkpoints/best_mlp_<이름>.pth  실험 8개 학습된 모델
logs/<이름>_train.txt, <이름>_eval.txt   학습 로그, val 평가

results/                         테스트 결과, README 그림(results/readme), Unity 입력 관절과 예측 CSV(results/unity)

scripts/
  p1_1_create_raw_keypoints.py   클립 영상에서 키포인트 뽑기 (영상 있어야 실행 가능)
  p2_create_dataset.py           30프레임 창 만들기, 쇼 단위 분할
  p3_train_mlp.py                학습 (손실, Dropout, 방향 정규화, z 증강, 모델 구조 옵션)
  eval_baseline.py               val 평가
  p4_predict.py                  테스트 영상 평가, 데모 영상
  save_confusion_matrix.py       혼동 행렬 이미지 저장
  view_keypoints.py              키포인트 3D 뷰어
  find_segments.py, cut_clips.py, selected_36.csv   쇼 영상에서 클립 고르고 자를 때 쓴 도구랑 목록
  p1_2 ~ p1_4, *_for_unity.py    Unity 시각화용 후처리 (분류에는 안 씀)
```
