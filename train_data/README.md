## 데이터셋 출처
https://github.com/Rapisurazurite/DiffFace : DIFF

https://github.com/ondyari/FaceForensics : FF_actor, FF_youtbue, FaceForensics++

https://github.com/YZY-stack/DF40/tree/main : DF40

https://github.com/yuezunli/celeb-deepfakeforensics : Celeb-DF-v2

## 주의사항
해당 훈련 데이터로더는 파일 디렉토리의 구성에 아주 민감합니다. 
그럼으로 현재 디렉토리 형태를 지켜주셔야합니다.

### 데이터셋 디렉토리 형태
... / <dataset_name> / <source_name> / <video_name> / <frame_name> 형태입니다.

real-fake 여부를 <source_name> 으로 구별해서 자동 라벨링 함으로, 디렉토리를 그대로 유지해주셔아합니다.