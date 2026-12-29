# Boxing Punch Classifier

복싱 펀치 종류를 분류하는 프로젝트입니다.

## 분류 대상

| 번호 | 펀치 | 방향 |
|-----|-----|-----|
| 1 | Jab | 앞손 직선 |
| 2 | Cross | 뒷손 직선 | 
| 3 | Lead Hook | 앞손 훅 |
| 4 | Rear Hook | 뒷손 훅 |
| 5 | Lead Uppercut | 앞손 어퍼컷 |
| 6 | Rear Uppercut | 뒷손 어퍼컷 |

## 결과

| 모델 | 전처리 | 정확도 | macro F1 |
|---|---|---|---|
| 1D-CNN | 없음 | 42.4% | 0.397 |
| 1D-CNN | 정규화 | 54.9% | 0.513 |
| **1D-CNN** | **정규화 + 거울상** | **58.1%** | **0.542** |
| ST-GCN | 정규화 + 거울상 | 57.0% | 0.533 |

## 실행

[BoxingVI](https://github.com/Bikudebug/BoxingVI)의 `annotation/`과 `skeleton/` 폴더를 `dataset/`에 넣은 뒤 실행합니다.

```bash
# 5-fold 학습과 평가
python -m src.train_baseline norm cnn

# 모델 저장 → 내 영상(가로 16:9)에서 관절 추출 → 58~69프레임의 펀치 예측
python -m src.save_model
python -m src.extract_pose data/external/video.mp4
python -m src.predict outputs/pose/video.npy 58 69
```
