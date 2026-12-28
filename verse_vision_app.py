import random
import textwrap

import cv2
import numpy as np
import tensorflow as tf

from verses import EMOTION_TO_CATEGORY, VERSES

tf.get_logger().setLevel("ERROR")

# List of emotions that match the class order from training (alphabetical folder names)
EMOTIONS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]

CONFIDENCE_THRESHOLD = 0.5   # below this, the model is "not sure"
# emotion must hold this many frames before the verse changes
STABLE_FRAMES = 15


model = tf.keras.models.load_model("emotion_v3.keras")
print("Model loaded")

face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


def predict_emotion(gray_frame, box):
    """Crop the face, prepare it like the training images, and predict."""
    x, y, w, h = box
    face = gray_frame[y:y + h, x:x + w]
    face = cv2.resize(face, (48, 48))
    face = face.astype("float32").reshape(1, 48, 48, 1)

    probs = model(face, training=False).numpy()[0]
    index = np.argmax(probs)
    return EMOTIONS[index], float(probs[index])


def pick_verse(category, current=None):
    """Pick a random verse from the category, avoiding the one already showing."""
    options = [v for v in VERSES[category] if v != current]
    return random.choice(options)


def draw_verse(frame, verse):
    """Draw the verse in a dark banner at the bottom of the frame."""
    text, reference = verse
    lines = textwrap.wrap(text, width=60) + [f"- {reference}"]

    line_height = 22
    banner_height = line_height * len(lines) + 20
    frame_h, frame_w = frame.shape[:2]

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, frame_h - banner_height),
                  (frame_w, frame_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    for i, line in enumerate(lines):
        y = frame_h - banner_height + 25 + i * line_height
        cv2.putText(frame, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (255, 255, 255), 1, cv2.LINE_AA)


cam = cv2.VideoCapture(0)

last_faces = []
missed_frames = 0

candidate_category = None
candidate_count = 0
current_category = None
current_verse = None

while True:
    ok, frame = cam.read()
    if not ok:
        print("Couldn't read from the webcam")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray_for_detection = cv2.equalizeHist(gray)

    faces = face_detector.detectMultiScale(
        gray_for_detection,
        scaleFactor=1.1,
        minNeighbors=7,
        minSize=(120, 120),
    )

    if len(faces) > 0:
        last_faces = faces
        missed_frames = 0
    else:
        missed_frames += 1
        if missed_frames <= 10:
            faces = last_faces

    if len(faces) > 0:
        # Use the biggest face (the person closest to the camera)
        box = max(faces, key=lambda f: f[2] * f[3])
        x, y, w, h = box

        emotion, confidence = predict_emotion(gray, box)

        if confidence < CONFIDENCE_THRESHOLD:
            label = "not sure"
            category = "everyday"
        else:
            label = f"{emotion} {confidence:.0%}"
            category = EMOTION_TO_CATEGORY[emotion]

        # Only change the verse once the category has been steady for a while
        if category == candidate_category:
            candidate_count += 1
        else:
            candidate_category = category
            candidate_count = 1

        if candidate_count >= STABLE_FRAMES and category != current_category:
            current_category = category
            current_verse = pick_verse(category)

        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 255, 0), 2, cv2.LINE_AA)

    if current_verse is not None:
        draw_verse(frame, current_verse)

    cv2.imshow("VerseVision", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    if key == ord("n") and current_category is not None:
        current_verse = pick_verse(current_category, current_verse)

cam.release()
cv2.destroyAllWindows()
