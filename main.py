import threading
import cv2
from deepface import DeepFace

# Initialize video capture
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

counter = 0
face_match = False

# Load your reference image with clear face
reference_img = cv2.imread("reference.jpg")

def check_face(frame):
    global face_match
    try:
        # Enforce face detection to avoid false positives
        verification = DeepFace.verify(frame, reference_img.copy(), enforce_detection=True, detector_backend='mtcnn')
        face_match = verification['verified']
    except Exception:
        # No face detected or verification failed
        face_match = False

while True:
    ret, frame = cap.read()
    if not ret:
        continue

    # Run face check every 30 frames in a separate thread to avoid blocking
    if counter % 30 == 0:
        threading.Thread(target=check_face, args=(frame.copy(),)).start()
    counter += 1

    # Display match status on frame
    if face_match:
        cv2.putText(frame, "MATCH", (20, 450), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 2, (0, 255, 0), 3)
    else:
        cv2.putText(frame, "NO MATCH", (20, 450), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 2, (0, 0, 255), 3)

    cv2.imshow("Video Feed", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
