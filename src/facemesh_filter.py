import cv2
import mediapipe as mp
import time
import numpy as np

# MediaPipe 초기화
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
mp_face_mesh = mp.solutions.face_mesh

# 그리기 설정
drawing_spec = mp_drawing.DrawingSpec(thickness=1, circle_radius=1)

def draw_sunglasses(image, face_landmarks):
    """
    눈 좌표를 기반으로 선글라스를 그리는 간단한 필터 함수
    """
    h, w, c = image.shape
    
    # 왼쪽 눈, 오른쪽 눈의 대략적인 중심 인덱스 (동공 주변)
    # FaceMesh 인덱스 참고: 
    # 왼쪽 눈: 33 (안쪽), 133 (바깥쪽), 159 (위), 145 (아래) -> 중심 대략 468 (Iris 모델 아니면 추정)
    # 여기서는 단순화를 위해 눈 주변 랜드마크의 평균이나 특정 포인트를 사용합니다.
    # 단순화: 왼쪽 눈 33~133 사이, 오른쪽 눈 362~263 사이
    
    # 왼쪽 눈 좌표 가져오기 (133: 바깥쪽, 33: 안쪽)
    left_eye_outer = face_landmarks.landmark[133]
    left_eye_inner = face_landmarks.landmark[33]
    
    # 오른쪽 눈 좌표 가져오기 (362: 안쪽, 263: 바깥쪽)
    right_eye_inner = face_landmarks.landmark[362]
    right_eye_outer = face_landmarks.landmark[263]
    
    # 픽셀 좌표로 변환
    pt_le_out = (int(left_eye_outer.x * w), int(left_eye_outer.y * h))
    pt_le_in = (int(left_eye_inner.x * w), int(left_eye_inner.y * h))
    pt_re_in = (int(right_eye_inner.x * w), int(right_eye_inner.y * h))
    pt_re_out = (int(right_eye_outer.x * w), int(right_eye_outer.y * h))
    
    # 선글라스 알 중심 및 반지름 계산
    # 왼쪽 알
    center_left = ((pt_le_out[0] + pt_le_in[0]) // 2, (pt_le_out[1] + pt_le_in[1]) // 2)
    radius_left = int(np.linalg.norm(np.array(pt_le_out) - np.array(pt_le_in)) * 1.1)
    
    # 오른쪽 알
    center_right = ((pt_re_out[0] + pt_re_in[0]) // 2, (pt_re_out[1] + pt_re_in[1]) // 2)
    radius_right = int(np.linalg.norm(np.array(pt_re_out) - np.array(pt_re_in)) * 1.1)
    
    # 검은색 알 그리기 (타원형)
    # axes: (width_radius, height_radius) - 가로로 긴 타원
    axes_left = (radius_left, int(radius_left * 0.6))
    axes_right = (radius_right, int(radius_right * 0.6))
    
    cv2.ellipse(image, center_left, axes_left, 0, 0, 360, (0, 0, 0), -1)
    cv2.ellipse(image, center_right, axes_right, 0, 0, 360, (0, 0, 0), -1)
    
    # 연결 다리 그리기 (브릿지)
    cv2.line(image, center_left, center_right, (0, 0, 0), thickness=5)
    
    # 약간의 광택 효과 (흰색 점)
    cv2.circle(image, (center_left[0] - radius_left//3, center_left[1] - radius_left//3), radius_left//4, (200, 200, 200), -1)
    cv2.circle(image, (center_right[0] - radius_right//3, center_right[1] - radius_right//3), radius_right//4, (200, 200, 200), -1)

def main():
    cap = cv2.VideoCapture(0)
    
    # FPS 계산 변수
    prev_time = 0
    
    # 좌표 출력을 위한 타이머
    last_print_time = 0

    with mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5) as face_mesh:
        
        while cap.isOpened():
            success, image = cap.read()
            if not success:
                print("카메라를 찾을 수 없습니다.")
                continue

            # 성능 향상을 위해 이미지 쓰기 불가 설정
            image.flags.writeable = False
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # FaceMesh 처리
            results = face_mesh.process(image)

            # 이미지 쓰기 가능 설정 및 BGR 변환
            image.flags.writeable = True
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

            if results.multi_face_landmarks:
                for face_landmarks in results.multi_face_landmarks:
                    # 1. 랜드마크 그리기 (기본)
                    mp_drawing.draw_landmarks(
                        image=image,
                        landmark_list=face_landmarks,
                        connections=mp_face_mesh.FACEMESH_TESSELATION,
                        landmark_drawing_spec=None,
                        connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_tesselation_style())
                    
                    # 2. 필터 적용 (선글라스)
                    draw_sunglasses(image, face_landmarks)
                    
                    # 3. 좌표 출력 (코 끝: 인덱스 1)
                    current_time = time.time()
                    if current_time - last_print_time > 1.0: # 1초마다 출력
                        nose_tip = face_landmarks.landmark[1]
                        print(f"[Landmark] Nose Tip (x, y, z): ({nose_tip.x:.4f}, {nose_tip.y:.4f}, {nose_tip.z:.4f})")
                        last_print_time = current_time

            # 4. FPS 표시
            curr_time = time.time()
            fps = 1 / (curr_time - prev_time) if prev_time != 0 else 0
            prev_time = curr_time
            
            cv2.putText(image, f'FPS: {int(fps)}', (20, 70), cv2.FONT_HERSHEY_PLAIN, 3, (0, 255, 0), 3)

            # 결과 보여주기
            cv2.imshow('MediaPipe FaceMesh Filter', image)
            
            if cv2.waitKey(5) & 0xFF == 27: # ESC 키로 종료
                break
                
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
