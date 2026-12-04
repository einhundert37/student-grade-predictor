"""학생 성적 예측 CLI 앱.

먼저 `python student_model.py`로 student_model.joblib을 만든 뒤 실행:
    python student_app.py
"""
import sys

import joblib
import pandas as pd

MODEL_PATH = "student_model.joblib"


def load_artifact():
    try:
        return joblib.load(MODEL_PATH)
    except FileNotFoundError:
        print(f"{MODEL_PATH} 파일이 없습니다. 먼저 `python student_model.py`를 실행하세요.")
        sys.exit(1)


ART = load_artifact()
MODEL, FEATURES, INFO, DEFAULTS = ART["model"], ART["features"], ART["feature_info"], ART["defaults"]
MAE = ART["metrics"]["mae"]


def predict(values):
    """입력 딕셔너리 -> 예상 최종 점수 (0~20으로 보정)"""
    row = pd.DataFrame([values])[FEATURES]
    return float(min(20, max(0, MODEL.predict(row)[0])))


def ask(name):
    """항목 하나를 입력받는다. 엔터를 치면 기본값."""
    info, default = INFO[name], DEFAULTS[name]
    while True:
        if info["kind"] == "num":
            raw = input(f"  {info['label']} [{info['lo']}~{info['hi']}, 기본 {default}]: ").strip()
            if raw == "":
                return default
            try:
                v = int(raw)
            except ValueError:
                print("  숫자(정수)로 입력해주세요.")
                continue
            if info["lo"] <= v <= info["hi"]:
                return v
            print("  범위를 확인해주세요.")
        else:
            raw = input(f"  {info['label']} {info['choices']}, 기본 {default}: ").strip().lower()
            if raw == "":
                return default
            if raw in info["choices"]:
                return raw
            print("  선택지 중에서 입력해주세요.")


def collect():
    print("학생 정보를 입력하세요. (엔터 = 기본값)")
    return {name: ask(name) for name in FEATURES}


def feature_1():
    """기능 1: 예상 최종 점수 계산"""
    score = predict(collect())
    print(f"\n▶ 예상 최종 점수: {score:.1f} / 20 ({score / 20:.0%})")
    print(f"  (모델의 평균 오차는 약 ±{MAE:.1f}점입니다)")

def feature_2():
    """기능 2: 목표 점수 달성 가능성 판단"""
    values = collect()
    while True:
        try:
            target = float(input("목표 점수 (0~20): "))
            if 0 <= target <= 20:
                break
        except ValueError:
            pass
        print("  0~20 사이 숫자를 입력해주세요.")
    score = predict(values)
    gap = target - score
    print(f"\n▶ 예상 {score:.1f}점 / 목표 {target:.1f}점 (차이 {gap:+.1f})")
    if gap <= 0:
        print("  현재 상태로 목표 달성이 가능해 보입니다.")
    elif gap <= MAE:
        print("  평균 오차 범위 안이라 조금만 노력하면 달성 가능성이 있습니다.")
    else:
        print(f"  평균 오차(±{MAE:.1f}점)보다 격차가 커서 상당한 변화가 필요합니다.")
def feature_3():
    """기능 3: 공부시간·결석 변경 시 점수 비교"""
    values = collect()
    before = predict(values)
    print("\n변경할 값을 입력하세요. (엔터 = 현재 값 유지)")
    new_values = dict(values)
    for name in ("studytime", "absences"):
        new_values[name] = ask_with_default(name, values[name])
    after = predict(new_values)
    print(f"\n▶ 변경 전 {before:.1f}점 → 변경 후 {after:.1f}점 ({after - before:+.1f})")
    print("\n  [공부시간 구간별 예상 점수]")
    for s in range(INFO["studytime"]["lo"], INFO["studytime"]["hi"] + 1):
        print(f"   studytime={s}: {predict({**new_values, 'studytime': s}):.1f}점")
    print("  ※ 데이터에서 학습한 상관관계이며, 실제 인과효과를 보장하지는 않습니다.")


def ask_with_default(name, current):
    old = DEFAULTS[name]
    DEFAULTS[name] = current
    try:
        return ask(name)
    finally:
        DEFAULTS[name] = old


MENU = """
===== 학생 성적 예측 서비스 =====
1. 예상 최종 점수 계산
2. 목표 점수 달성 가능성 판단
3. 공부시간·결석 변경 시 점수 비교
0. 종료
"""


def main():
    actions = {"1": feature_1,"2": feature_2,"3": feature_3}
    print(f"[모델: {ART['name']}, 테스트 R² = {ART['metrics']['r2']:.3f}]")
    while True:
        print(MENU)
        choice = input("메뉴 선택: ").strip()
        if choice == "0":
            print("종료합니다.")
            break
        if choice in actions:
            actions[choice]()
        else:
            print("0~3 중에서 선택해주세요.")


if __name__ == "__main__":
    main()
