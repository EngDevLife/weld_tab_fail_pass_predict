# 스팟 용접 검출기
261213 21:00
- 배터리 팩 전체를 하나의 인풋으로 보고 1차적으로 스팟 부를 검출한다.
- 검출 된 스팟 부가  Fail인지 Pass인지 판단한다.

## 폴더구조
- data/raw/2026-11-12/ : 원본 사진과 촬영 로그 (읽기 전용, Git 제외)
- data/labels/ : 사람이 만든 라벨 (Git 기록)
- ml/ : 학습·변환 코드, ml/rule_based/ : 규칙 기반 기준선
- n6/ : ST Edge AI 설정과 분석 요약
- firmware/ : 보드 프로젝트
- experiments/ : 실험 기록표

## 환경 만들기 (S01)
1. (n6tab 환경을 만든 명령)
2. (torch를 설치한 명령)
3. pip install -r requirements.txt
4. python env_check.py  → CPU·GPU 차이가 1e-4 이하인지 확인

## 데이터
- 2026-11-12 촬영: ok 42장, ng 14장, 800x480 (STM32 UVC 카메라)