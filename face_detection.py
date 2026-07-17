import cv2
import cv2
print(cv2)
print(cv2.__file__)
import cv2
import cv2
import cv2
import os

print(cv2.data.haarcascades)

print(os.path.exists(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
))
import cv2
face_cascade = cv2.CascadeClassifier(
    "haarcascade_frontalface_default.xml"
)
cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

print(cascade_path)

face_cascade = cv2.CascadeClassifier(cascade_path)

print(cv2.__version__)
print(hasattr(cv2, "CascadeClassifier"))

face = cv2.CascadeClassifier()
print(face)
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)
# Load Haar Cascade face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# Open webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    if not ret:
        print("Failed to access webcam")
        break

    # Convert frame to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30)
    )

    # Draw rectangle around detected faces
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(frame, "Face", (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 255, 0), 2)

    # Show output
    cv2.imshow("Virtual Face Detection", frame)

    # Press 'q' to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()