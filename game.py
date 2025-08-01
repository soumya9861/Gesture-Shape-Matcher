import cv2
import mediapipe as mp
import numpy as np
import pygame
import math
import os
import sys

# === Settings ===
PIECE_SIZE = 100
SNAP_THRESHOLD = 40
SHAPE_NAMES = ["circle", "square", "rectangle", "triangle"]
TARGETS = [(25, 100), (200, 100), (375, 100), (500, 100)]

# Camera selection: use laptop webcam
CAMERA_SOURCE = "local"

# === Initialize pygame ===
pygame.init()
pygame.mixer.init()

# === Sound Loading ===
success_sound = None
sound_path = "C:/Users/ssoum/OneDrive/Desktop/puzzle game/puzzle game/success.wav"
if os.path.exists(sound_path):
    try:
        success_sound = pygame.mixer.Sound(sound_path)
    except Exception as e:
        print("⚠️ Could not load sound: success.wav. Error:", e)
else:
    print("⚠️ 'success.wav' not found. Sound will be disabled.")

# === Load Shape Pieces ===
pieces = []
for i, name in enumerate(SHAPE_NAMES):
    path = f"shape_{name}.png"
    if not os.path.exists(path):
        print(f"❌ Missing: {path} (required for the game)")
        sys.exit(1)
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None or img.shape[2] < 4:
        print(f"❌ {path} must be a valid PNG with transparency (alpha channel).")
        sys.exit(1)
    img = cv2.resize(img, (PIECE_SIZE, PIECE_SIZE))
    pieces.append({
        "name": name,
        "image": img,
        "pos": [100 + i * 120, 300],
        "target": TARGETS[i],
        "placed": False,
        "dragging": False
    })

# === MediaPipe Hands Setup ===
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7, min_tracking_confidence=0.5)
mp_draw = mp.solutions.drawing_utils

# === Webcam Setup ===
def find_working_camera(max_index=4):
    for i in range(max_index):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            ret, frame = cap.read()
            cap.release()
            if ret:
                return i
    return None

cam_index = find_working_camera()
if cam_index is None:
    print("❌ Could not access any local webcam.")
    sys.exit(1)
cap = cv2.VideoCapture(cam_index)
print(f"✅ Local Webcam {cam_index} accessed.")
print("🎮 Game started! Use a pinch gesture (thumb+index) to drag, open hand to drop shapes.")

# === Helper Functions ===
def distance(p1, p2):
    return math.hypot(p2[0] - p1[0], p2[1] - p1[1])

def inside_piece(x, y, piece):
    px, py = piece["pos"]
    return px < x < px + PIECE_SIZE and py < y < py + PIECE_SIZE

def overlay_image(bg, overlay, pos):
    x, y = pos
    h, w = overlay.shape[:2]
    if y + h > bg.shape[0] or x + w > bg.shape[1]:
        return
    alpha = overlay[:, :, 3] / 255.0
    for c in range(3):
        bg[y:y+h, x:x+w, c] = bg[y:y+h, x:x+w, c] * (1 - alpha) + overlay[:, :, c] * alpha

def get_gesture(hand_landmarks, w, h):
    lm = hand_landmarks.landmark
    thumb_tip = int(lm[4].x * w), int(lm[4].y * h)
    index_tip = int(lm[8].x * w), int(lm[8].y * h)

    pinch_dist = distance(thumb_tip, index_tip)
    pinch_threshold = 50  # can be tuned!
    open_threshold = 90

    if pinch_dist < pinch_threshold:
        pinch_point = ((index_tip[0] + thumb_tip[0]) // 2, (index_tip[1] + thumb_tip[1]) // 2)
        return "pinch", pinch_point
    elif pinch_dist > open_threshold:
        return "open", None
    else:
        return "unknown", None

# === Main Game Loop ===
cv2.namedWindow("Gesture Shape Matcher", cv2.WND_PROP_FULLSCREEN)
cv2.setWindowProperty("Gesture Shape Matcher", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

active_piece = None  # Keep track of which piece is being dragged
while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Frame not received from camera.")
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(img_rgb)

    gesture, pinch_point = "none", None

    # Detect hand and gesture
    if result.multi_hand_landmarks:
        hand_landmarks = result.multi_hand_landmarks[0]  # Only one hand supported
        gesture, pinch_point = get_gesture(hand_landmarks, w, h)
        mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
        if pinch_point:
            cv2.circle(frame, pinch_point, 20, (0, 150, 255), 3)
    else:
        gesture = "open"  # If hand disappears, release piece

    # Piece movement logic
    if gesture == "pinch" and pinch_point:
        if active_piece is None:
            # Pick piece under finger
            for piece in reversed(pieces):
                if not piece["placed"] and inside_piece(pinch_point[0], pinch_point[1], piece):
                    active_piece = piece
                    piece["dragging"] = True
                    break
        if active_piece and active_piece["dragging"]:
            active_piece["pos"][0] = pinch_point[0] - PIECE_SIZE // 2
            active_piece["pos"][1] = pinch_point[1] - PIECE_SIZE // 2

    elif gesture == "open" and active_piece and active_piece["dragging"]:
        dx = active_piece["pos"][0] - active_piece["target"][0]
        dy = active_piece["pos"][1] - active_piece["target"][1]
        if abs(dx) < SNAP_THRESHOLD and abs(dy) < SNAP_THRESHOLD:
            active_piece["pos"] = list(active_piece["target"])
            active_piece["placed"] = True
            if success_sound:
                success_sound.play()
        active_piece["dragging"] = False
        active_piece = None

    elif active_piece and not active_piece["dragging"]:
        active_piece = None

    # Draw Targets
    for i, target in enumerate(TARGETS):
        shape = SHAPE_NAMES[i]
        x, y = target
        if shape == "circle":
            cv2.circle(frame, (x + 50, y + 50), 45, (0, 255, 255), 3)
        elif shape == "square":
            cv2.rectangle(frame, (x, y), (x + 100, y + 100), (255, 255, 0), 3)
        elif shape == "rectangle":
            cv2.rectangle(frame, (x, y + 25), (x + 100, y + 75), (0, 255, 255), 3)
        elif shape == "triangle":
            pts = np.array([[x + 50, y], [x + 100, y + 100], [x, y + 100]], np.int32)
            cv2.polylines(frame, [pts], isClosed=True, color=(255, 0, 255), thickness=3)

    # Overlay pieces
    for piece in pieces:
        overlay_image(frame, piece["image"], piece["pos"])

    # Show win message
    if all(p["placed"] for p in pieces):
        cv2.putText(frame, " All Shapes Matched!", (140, 450),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 4)

    # Display frame
    cv2.imshow("Gesture Shape Matcher", frame)
    if cv2.waitKey(1) & 0xFF == 27:  # ESC to quit
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
print("👋 Game exited.")
