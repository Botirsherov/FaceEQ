"""
FaceEQ — Day 5 of BUILDCORED ORCAS
Head yaw  → scrubs audio position (left = rewind, right = forward)
Head pitch → changes playback speed (up = faster, down = slower)
Your head IS the rotary encoder.
"""

import cv2
import mediapipe as mp
import numpy as np
import pygame
import sys
import os
import time


AUDIO_FILE = "track.mp3"          # Drop any MP3/WAV here with this name
AUDIO_DIR  = os.path.dirname(os.path.abspath(__file__))

SCRUB_SENS      = 0.15     

SPEED_MIN       = 0.5
SPEED_MAX       = 2.0
SPEED_NEUTRAL   = 1.0

YAW_DEAD_ZONE   = 3.0
PITCH_DEAD_ZONE = 4.0

PITCH_RANGE     = 25.0     

CHUNK_MS        = 80

# HUD colours
C_BG      = (10, 10, 14)
C_PANEL   = (22, 22, 30)
C_YAW     = (0, 220, 180)
C_PITCH   = (255, 160, 40)
C_TEXT    = (200, 200, 200)
C_ACCENT  = (255, 255, 255)
C_WARN    = (255, 80, 80)


def get_head_angles(landmarks, img_w, img_h):
    """Return (yaw, pitch) in degrees using a 3-D PnP solve on 6 face points."""
    model_points = np.array([
        (  0.0,    0.0,    0.0),   # Nose tip          #1
        (  0.0, -330.0,  -65.0),   # Chin              #152
        (-225.0,  170.0, -135.0),  # Left eye corner   #263
        ( 225.0,  170.0, -135.0),  # Right eye corner  #33
        (-150.0, -150.0, -125.0),  # Left mouth corner #287
        ( 150.0, -150.0, -125.0),  # Right mouth corner#57
    ], dtype=np.float64)

    lm_ids = [1, 152, 263, 33, 287, 57]
    img_points = np.array([
        (landmarks[i].x * img_w, landmarks[i].y * img_h)
        for i in lm_ids
    ], dtype=np.float64)

    focal   = img_w
    center  = (img_w / 2, img_h / 2)
    cam_mtx = np.array([[focal, 0, center[0]],
                         [0, focal, center[1]],
                         [0,     0,          1]], dtype=np.float64)
    dist    = np.zeros((4, 1))

    ok, rvec, _ = cv2.solvePnP(model_points, img_points,
                                cam_mtx, dist,
                                flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return 0.0, 0.0

    rmat, _ = cv2.Rodrigues(rvec)
    sy = np.sqrt(rmat[0, 0] ** 2 + rmat[1, 0] ** 2)
    singular = sy < 1e-6

    if not singular:
        pitch = np.degrees(np.arctan2(-rmat[2, 1], rmat[2, 2]))
        yaw   = np.degrees(np.arctan2( rmat[2, 0], sy))
    else:
        pitch = np.degrees(np.arctan2(-rmat[1, 2], rmat[1, 1]))
        yaw   = 0.0

    return float(yaw), float(pitch)


def draw_rounded_rect(img, x, y, w, h, r, color):
    cv2.rectangle(img, (x + r, y), (x + w - r, y + h), color, -1)
    cv2.rectangle(img, (x, y + r), (x + w, y + h - r), color, -1)
    for cx, cy in [(x+r, y+r), (x+w-r, y+r),
                   (x+r, y+h-r), (x+w-r, y+h-r)]:
        cv2.circle(img, (cx, cy), r, color, -1)


def draw_bar(img, x, y, w, h, value, mn, mx, color, label):
    """Horizontal bar from centre (neutral), value ∈ [mn, mx]."""
    draw_rounded_rect(img, x, y, w, h, 4, C_PANEL)
    centre_x = x + w // 2
    norm  = (value - mn) / (mx - mn)          # 0…1
    fill  = int(norm * w)
    bar_x = x + fill if value >= (mn+mx)/2 else x + fill
    half  = w // 2
    off   = int((value / (mx - mn)) * half)
    if value >= 0:
        cv2.rectangle(img, (centre_x, y+2),
                      (centre_x + off, y+h-2), color, -1)
    else:
        cv2.rectangle(img, (centre_x + off, y+2),
                      (centre_x, y+h-2), color, -1)
    # centre tick
    cv2.line(img, (centre_x, y), (centre_x, y+h), C_ACCENT, 1)
    cv2.putText(img, label, (x, y - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, C_TEXT, 1, cv2.LINE_AA)


def fmt_time(seconds):
    s = max(0, int(seconds))
    return f"{s//60:02d}:{s%60:02d}"



class AudioController:
    """
    pygame.mixer streams audio from a start position.
    To 'scrub': stop, seek to new pos, restart.
    Speed change: reload with different frequency (approximation using sample rate trick).
    """

    def __init__(self, path):
        # Load raw bytes once; we'll use pygame.mixer.Sound for short chunks
        # or just pygame.mixer.music for simple playback.
        self.path      = path
        self.position  = 0.0      # seconds
        self.speed     = 1.0
        self.playing   = True
        self.duration  = 0.0
        self._last_t   = time.time()
        self._started  = False

        try:
            from mutagen.mp3 import MP3
            self.duration = MP3(path).info.length
        except Exception:
            self.duration = 300.0   # fallback 5 min

        pygame.mixer.music.load(path)
        pygame.mixer.music.play(start=0.0)
        self._started = True

    def update(self, yaw, pitch):
        now    = time.time()
        dt     = now - self._last_t
        self._last_t = now

        if abs(yaw) > YAW_DEAD_ZONE:
            delta = yaw * SCRUB_SENS * dt * 60   
            self.position = np.clip(self.position + delta, 0, self.duration)
            try:
                pygame.mixer.music.set_pos(self.position)
            except Exception:
                pass

        if abs(pitch) > PITCH_DEAD_ZONE:
            t = np.clip(pitch / PITCH_RANGE, -1.0, 1.0)   
            if t >= 0:
                target_speed = SPEED_NEUTRAL + t * (SPEED_MAX - SPEED_NEUTRAL)
            else:
                target_speed = SPEED_NEUTRAL + t * (SPEED_NEUTRAL - SPEED_MIN)
        else:
            target_speed = SPEED_NEUTRAL

        self.speed += (target_speed - self.speed) * 0.15

        try:
            freq, size, channels = pygame.mixer.get_init()
            new_freq = int(freq * self.speed)
            new_freq = max(8000, min(96000, new_freq))
            if abs(new_freq - freq) / freq > 0.05:
                pos = self.get_position()
                pygame.mixer.quit()
                pygame.mixer.init(frequency=new_freq, size=size, channels=channels)
                pygame.mixer.music.load(self.path)
                pygame.mixer.music.play(start=max(0, pos))
        except Exception:
            pass

        if pygame.mixer.music.get_busy():
            self.position += dt * self.speed
            self.position  = min(self.position, self.duration)

    def get_position(self):
        return self.position

    def toggle_pause(self):
        if pygame.mixer.music.get_busy():
            pygame.mixer.music.pause()
            self.playing = False
        else:
            pygame.mixer.music.unpause()
            self.playing = True

    def stop(self):
        pygame.mixer.music.stop()



def main():
    audio_path = os.path.join(AUDIO_DIR, AUDIO_FILE)
    if not os.path.exists(audio_path):
        print(f"\n[FaceEQ] ERROR: '{AUDIO_FILE}' not found in {AUDIO_DIR}")
        print("         Drop an MP3 or WAV named 'track.mp3' next to main.py")
        sys.exit(1)

    pygame.init()
    pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=512)

    mp_face = mp.solutions.face_mesh
    face_mesh = mp_face.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6,
    )

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    audio = AudioController(audio_path)

    yaw_smooth   = 0.0
    pitch_smooth = 0.0
    alpha        = 0.35    

    print("\n[FaceEQ] Controls:")
    print("  Head LEFT / RIGHT → rewind / fast-forward")
    print("  Head UP   / DOWN  → speed up / slow down")
    print("  SPACE             → pause / resume")
    print("  Q / ESC           → quit\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w  = frame.shape[:2]
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = face_mesh.process(rgb)

        yaw   = 0.0
        pitch = 0.0
        face_found = False

        if result.multi_face_landmarks:
            lms = result.multi_face_landmarks[0].landmark
            yaw_raw, pitch_raw = get_head_angles(lms, w, h)
            yaw_smooth   = alpha * yaw_raw   + (1 - alpha) * yaw_smooth
            pitch_smooth = alpha * pitch_raw + (1 - alpha) * pitch_smooth
            yaw   = yaw_smooth
            pitch = pitch_smooth
            face_found = True

            for i in [33, 263, 1, 61, 291, 199]:
                lx = int(lms[i].x * w)
                ly = int(lms[i].y * h)
                cv2.circle(frame, (lx, ly), 2, C_YAW, -1)

        if face_found:
            audio.update(yaw, pitch)

        overlay = frame.copy()
        cv2.rectangle(overlay, (0, h - 180), (w, h), C_BG, -1)
        cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)

        cv2.putText(frame, "FaceEQ", (18, 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.95, C_ACCENT, 2, cv2.LINE_AA)
        cv2.putText(frame, "BUILDCORED ORCAS — Day 5", (18, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, C_TEXT, 1, cv2.LINE_AA)

        if not face_found:
            cv2.putText(frame, "NO FACE DETECTED — stay centred",
                        (w//2 - 180, h//2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, C_WARN, 2, cv2.LINE_AA)

        bar_w = w - 60
        bar_h = 22

        yaw_label   = f"YAW  {yaw:+.1f}°  ({'<<' if yaw < -YAW_DEAD_ZONE else '>>' if yaw > YAW_DEAD_ZONE else '--'}  scrub)"
        pitch_label = f"PITCH {pitch:+.1f}°  (speed {audio.speed:.2f}x)"

        draw_bar(frame, 30, h - 165, bar_w, bar_h,
                 np.clip(yaw, -30, 30), -30, 30, C_YAW, yaw_label)
        draw_bar(frame, 30, h - 120, bar_w, bar_h,
                 np.clip(pitch, -30, 30), -30, 30, C_PITCH, pitch_label)

        tl_y  = h - 60
        tl_x0 = 30
        tl_x1 = w - 30
        tl_w  = tl_x1 - tl_x0
        draw_rounded_rect(frame, tl_x0, tl_y, tl_w, 18, 4, C_PANEL)
        prog  = audio.get_position() / max(audio.duration, 1)
        fill  = int(prog * tl_w)
        if fill > 0:
            draw_rounded_rect(frame, tl_x0, tl_y, fill, 18, 4, C_YAW)

        cv2.putText(frame,
                    f"{fmt_time(audio.get_position())} / {fmt_time(audio.duration)}",
                    (tl_x0, tl_y - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, C_TEXT, 1, cv2.LINE_AA)

        pause_str = "PAUSED" if not audio.playing else "PLAYING"
        cv2.putText(frame, pause_str,
                    (w - 110, tl_y - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    C_WARN if not audio.playing else C_YAW, 1, cv2.LINE_AA)

        cx = int(w/2 + np.clip(yaw,  -30, 30) / 30 * (w/4))
        cy = int(h/2 - np.clip(pitch,-30, 30) / 30 * (h/4))
        cv2.circle(frame, (cx, cy), 12, C_YAW,   1, cv2.LINE_AA)
        cv2.circle(frame, (cx, cy),  3, C_PITCH, -1)
        cv2.line(frame, (cx - 18, cy), (cx + 18, cy), C_YAW, 1)
        cv2.line(frame, (cx, cy - 18), (cx, cy + 18), C_YAW, 1)

        cv2.imshow("FaceEQ", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):
            break
        elif key == ord(' '):
            audio.toggle_pause()

    audio.stop()
    cap.release()
    face_mesh.close()
    cv2.destroyAllWindows()
    pygame.quit()


if __name__ == "__main__":
    main()