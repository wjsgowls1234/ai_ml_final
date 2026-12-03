# ai_ml_final

## 1. Training
- `AI_ML_Python_Final` 폴더에서 실행.
- 원본 영상은 저작권 문제로 올리지 않았고, 키포인트 추출한 npz 파일은 올려둠.

**실행 순서** (p1_2부터 실행)

p1_2 → p1_3 → p1_4 → p2 → p3 → p4

<br>

## 2. Demo
- p1_4까지 실행하면 data/processed 폴더에 결과 파일이 생성.
- utils/viser_test.py의 PoseViser로 t1_pants_walk_turn_fixed.npy를 불러와 재생.
- 브라우저에서 localhost:8080 접속하면 3D로 확인 가능.

<br>

## 3. Results Summary

<후처리 전후 비교 결과>

| 항목 | 보정 전 | 보정 후 |
|---|---|---|
| 발이 지면 아래로 들어감 | 84cm | 0 |
| 뼈 길이 변동 | 1.92cm | 0.16cm |
| 무릎이 뒤로 꺾임 | 137번 | 0번 |
| 손이 몸통 관통 | 245프레임 | 0 |
| 지지발 미끄러짐 | 0.81m/s | 0.05m/s |
| 턴 구간 프레임당 최대 회전 | 161도 | 15도 |
