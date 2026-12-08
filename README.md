# 학생 성적 예측 서비스

UCI Student Performance 데이터로 학생의 최종 성적(G3, 0~20점)을 예측하는 CLI 프로그램입니다.

## 실행 방법
```bash
pip install pandas scikit-learn joblib
python student_model.py      # 모델 학습 + student_model.joblib 저장
python student_app.py        # 저장된 모델을 불러와 서비스 실행
```
데이터: `data/student-mat.csv` (UCI에서 받은 원본, 구분자 `;`)

## 세부 기능
1. 예상 최종 점수 계산
2. 목표 점수 달성 가능성 판단
3. 공부시간·결석 변경 시 점수 비교

## 출처
- 데이터: P. Cortez and A. Silva, "Using Data Mining to Predict Secondary School Student Performance", 2008 (UCI Machine Learning Repository)
- 코드: AI 어시스턴트(Claude)의 도움으로 초안을 작성하고, GitHub Copilot로 생성·수정 (참고 예제: 강의 예제 코드 github.com/cgsong0730/ds_and_ai)
