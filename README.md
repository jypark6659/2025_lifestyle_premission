스마트미러 메이커톤 사전미션(OCD)
======================
# 1. Minimax LLM API 기반 대화 응답 연습 코드
## 1.1. requirements
```python
# requirements.txt
openai>=1.0.0
python-dotenv
tenacity
colorama
```

```
pip install -r requirements.txt
```
`.env`에 사용하고자 하는 API 키를 저장하여 사용한다.

## 1.2. 실행법
`src/chat_client.py` 파일을 터미널, 프롬프트 등으로 실행한다.
```
python src/chat_client.py
```
CLI로 대화가 가능하며, 실행 후 첫 입력란에 엔터를 입력하면 디폴트 시스템으로 설정된다.
```
Enter System Prompt (default: You are a helpful assistant. You must answer in Korean.): (입력 예: <Enter>)
```
`exit`를 입력하여 종료한다.

## 1.3. 구현 검증
1. 프롬프트 템플릿을 System/Developer/User 역할로 분리한다.
    ```python
    # System & Developer
    class ConversationManager:
        def set_system_prompt(self, content: str):
            self.system_prompt = {"role": "system", "content": content}
    ```
    ```python
    # User
    manager.add_message("user", user_input)
    ```
2. 대화 히스토리를 최근 10턴 유지한다.
    ```python
    MAX_HISTORY_TURNS = 10      # Keep last 10 turns
    ```
3. 실패 시 재시도 2회 + 타임아웃을 지원한다.
    ```python
    DEFAULT_TIMEOUT = 30        # Seconds
    ```
    ```python
    @retry(
        stop=stop_after_attempt(3), # Initial + 2 retries
        wait=wait_fixed(2),
        retry=retry_if_exception_type((APIError, APITimeoutError)),
        reraise=True
    )
    ```
4. 응답에 Usage 포함 시 출력한다.
    ```python
    # Usage tracking
            usage = response.usage
            if usage:
                logger.info(f"Usage - Prompt: {usage.prompt_tokens}, Completion: {usage.completion_tokens}, Total: {usage.total_tokens}")
            else:
                # Fallback estimation if usage not provided
                logger.info(f"Usage info not available. Response length: {len(response.choices[0].message.content)}")

            return response.choices[0].message.content
    ```
***

# 2. MediaPipe FaceMesh 얼굴 좌표 + 필터
## 2.1. requirements
```python
# requirements.txt
opencv-python
mediapipe==0.10.9
numpy<2.0.0
protobuf==3.20.3
```

```
pip install -r requirements.txt
```

## 2.2. 실행법
`src/facemesh_filter.py` 파일을 터미널, 프롬프트 등으로 실행한다.
```
python src/facemesh_filter.py
```
실행 중인 데스크탑/모니터의 웹캠을 사용한다.
```python
cap = cv2.VideoCapture(0)
```
`<Esc>` 키로 종료한다.

## 2.3. 구현 검증
1. FaceMesh 랜드마크 좌표 출력
    ```python
    # 코 좌표 출력
    current_time = time.time()
    if current_time - last_print_time > 1.0: # 1초마다 출력
        nose_tip = face_landmarks.landmark[1]
        print(f"[Landmark] Nose Tip (x, y, z): ({nose_tip.x:.4f}, {nose_tip.y:.4f}, {nose_tip.z:.4f})")
        last_print_time = current_time
    ```
2. 선글라스 필터 적용
    ```python
    drawing_spec = mp_drawing.DrawingSpec(thickness=1, circle_radius=1)
    # 랜드마크 좌표를 이용하여 선글라스를 그리는 함수
    def draw_sunglasses(image, face_landmarks)
    ```
3. FPS 표시
    ```python
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time) if prev_time != 0 else 0
    prev_time = curr_time
            
    cv2.putText(image, f'FPS: {int(fps)}', (20, 70), cv2.FONT_HERSHEY_PLAIN, 3, (0, 255, 0), 3)
    ```
***
