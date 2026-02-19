# test_dataset

## datasets
- preprocessed_test : 전처리된 프레임들의 위치
- raw_data : 원본 추론용 대회 테스트 데이터 위치

## config
해당 디렉토리 내부는 추론 중에 변경이 있으면 절대 안됩니다!
- submisson_info.csv : 각 "디렉토리"별 성능 저장
- submisson_info.txt : 모든 프레임별 성능 저장
- test_config.txt : 추론해야할 preprocessed_test 내부의 모든 프레임 위치

## 사용방법
제 프레임워크는 이미 추론했는지 정합성 검사를 test_config.txt 과 raw_data내부 파일을 읽고 개수와 파일명을 보고 대조합니다.

만약 이미 전처리된 데이터가 있다면 전처리를 하지않고 곧바로 시작합니다.

대회에서는 영상-이미지 전처리도 시간에 포함됨으로, 매 추론시마다, **test_config.txt** 내부내용을 아예 비워주시면 알아서 preprocessed_test도 비워서 다시 프레임 추출을 시작합니다. 대략 전처리는 현재 세팅 기준 37분 정도 걸립니다. 

공평성 여부가 신경쓰이신다면, preprocessed_test디렉토리 내부도 다 비우셔도 좋습니다.

### 주의사항
다만 config 내 파일들은 **수정 되는것은 괜찮으나, 파일명이 변경되거나 삭제는 하시면 절대 안됩니다.**