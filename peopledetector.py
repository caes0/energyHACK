import cv2
from ultralytics import YOLO
import time

model = YOLO("yolov8n.pt")
cap = cv2.VideoCapture(0)

# 16:9
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

no_person_timer = None
LIGHT_OFF_DELAY = 10

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Ошибка камеры")
            break

        results = model(frame, verbose=False)
        person_detected = False

        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0])
                if model.names[cls] == "person":
                    person_detected = True
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)

        if person_detected:
            no_person_timer = None
            status = "LIGHT ON"
        else:
            if no_person_timer is None:
                no_person_timer = time.time()
            if time.time() - no_person_timer > LIGHT_OFF_DELAY:
                status = "LIGHT OFF"
            else:
                status = "WAITING..."

        cv2.putText(frame, status, (20,40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)

        cv2.imshow("Smart Energy AI", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == 27 or key == ord("q"):
             break

except KeyboardInterrupt:
    print("Остановлено пользователем")

finally:
    cap.release()
    cv2.destroyAllWindows()
    print("Камера закрыта корректно")