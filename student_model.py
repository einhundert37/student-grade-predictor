"""학생 최종 성적(G3) 예측 모델 생성 코드.

데이터: UCI Student Performance (student-mat.csv, 구분자 ';')
실행: python student_model.py [csv 경로]
결과: student_model.joblib (모델 + 앱에서 쓸 부가 정보)
"""
import sys

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = sys.argv[1] if len(sys.argv) > 1 else "data/student-mat.csv"
MODEL_PATH = "student_model.joblib"
TARGET = "G3"

# 앱에서 사용자에게 입력받을 항목 (라벨, 범위/선택지)
FEATURE_INFO = {
    "age": {"label": "나이", "kind": "num", "lo": 15, "hi": 22},
    "Medu": {"label": "어머니 학력 (0 없음 ~ 4 고등교육)", "kind": "num", "lo": 0, "hi": 4},
    "Fedu": {"label": "아버지 학력 (0 없음 ~ 4 고등교육)", "kind": "num", "lo": 0, "hi": 4},
    "studytime": {"label": "주간 공부시간 (1:2시간 미만, 2:2~5시간, 3:5~10시간, 4:10시간 초과)",
                  "kind": "num", "lo": 1, "hi": 4},
    "failures": {"label": "과거 낙제 횟수", "kind": "num", "lo": 0, "hi": 3},
    "goout": {"label": "친구와 외출 빈도 (1 낮음 ~ 5 높음)", "kind": "num", "lo": 1, "hi": 5},
    "freetime": {"label": "방과 후 자유시간 (1 적음 ~ 5 많음)", "kind": "num", "lo": 1, "hi": 5},
    "health": {"label": "건강 상태 (1 나쁨 ~ 5 좋음)", "kind": "num", "lo": 1, "hi": 5},
    "absences": {"label": "결석 횟수", "kind": "num", "lo": 0, "hi": 93},
    "G1": {"label": "1차 시험 점수 (0~20)", "kind": "num", "lo": 0, "hi": 20},
    "G2": {"label": "2차 시험 점수 (0~20)", "kind": "num", "lo": 0, "hi": 20},
    "higher": {"label": "대학 진학 희망", "kind": "cat", "choices": ["yes", "no"]},
    "internet": {"label": "집 인터넷 사용", "kind": "cat", "choices": ["yes", "no"]},
}
NUM = [k for k, v in FEATURE_INFO.items() if v["kind"] == "num"]
CAT = [k for k, v in FEATURE_INFO.items() if v["kind"] == "cat"]
FEATURES = NUM + CAT


def load_data(path):
    df = pd.read_csv(path, sep=";")
    # 전처리 1) G3가 0인 학생은 기말시험 미응시(중도 포기)로 보고 제외
    df = df[df[TARGET] > 0].copy()
    # 전처리 2) 결측치 제거 (원본에는 거의 없음)
    df = df.dropna(subset=FEATURES + [TARGET])
    return df


def build_candidates():
    # (모델, 하이퍼파라미터 후보)  ※ 'model__'는 Pipeline 안의 모델 이름
    return {
        "LinearRegression": (LinearRegression(), {"model__fit_intercept": [True, False]}),
        "Ridge": (Ridge(), {"model__alpha": [0.1, 1, 10, 100]}),
        "RandomForest": (RandomForestRegressor(random_state=42),
                         {"model__n_estimators": [100, 300],
                          "model__max_depth": [None, 5, 10],
                          "model__min_samples_leaf": [1, 3, 5]}),
        "GradientBoosting": (GradientBoostingRegressor(random_state=42),
                             {"model__n_estimators": [100, 200],
                              "model__learning_rate": [0.03, 0.05, 0.1],
                              "model__max_depth": [2, 3]}),
    }


def main():
    df = load_data(DATA_PATH)
    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"데이터 {len(df)}행 (학습 {len(X_train)} / 테스트 {len(X_test)})")

    prep = ColumnTransformer([
        ("num", StandardScaler(), NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
    ])

    results = {}
    for name, (est, grid) in build_candidates().items():
        pipe = Pipeline([("prep", prep), ("model", est)])
        gs = GridSearchCV(pipe, grid, cv=5, scoring="r2", n_jobs=-1)
        gs.fit(X_train, y_train)
        pred = gs.predict(X_test)
        results[name] = {
            "estimator": gs.best_estimator_,
            "cv_r2": gs.best_score_,
            "r2": r2_score(y_test, pred),
            "mae": mean_absolute_error(y_test, pred),
            "within2": float((abs(y_test - pred) <= 2).mean()),
            "params": gs.best_params_,
        }

    print(f"\n{'모델':<18}{'CV R2':>8}{'Test R2':>9}{'MAE':>7}{'±2점 이내':>10}")
    for name, r in results.items():
        print(f"{name:<18}{r['cv_r2']:>8.3f}{r['r2']:>9.3f}{r['mae']:>7.2f}{r['within2']:>10.1%}")

    # 교차검증 점수가 가장 높은 모델 선택 (테스트셋으로 고르면 과적합 위험)
    best_name = max(results, key=lambda n: results[n]["cv_r2"])
    best = results[best_name]
    print(f"\n최종 선택: {best_name}  {best['params']}")
    print(f"테스트 R2 = {best['r2']:.3f}  (목표 0.80 {'달성' if best['r2'] >= 0.8 else '미달'})")

    defaults = {c: int(round(df[c].median())) for c in NUM}
    defaults.update({c: df[c].mode()[0] for c in CAT})
    joblib.dump({
        "model": best["estimator"],
        "name": best_name,
        "features": FEATURES,
        "feature_info": FEATURE_INFO,
        "defaults": defaults,
        "metrics": {"r2": best["r2"], "mae": best["mae"], "within2": best["within2"]},
    }, MODEL_PATH)
    print(f"모델 저장 완료: {MODEL_PATH}")


if __name__ == "__main__":
    main()
