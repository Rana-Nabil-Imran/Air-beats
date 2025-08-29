import cv2
import mediapipe as mp
import numpy as np
import sounddevice as sd
import soundfile as sf
from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
from comtypes import CLSCTX_ALL
import threading
from scipy.signal import resample

print("""**************************************************************** WELCOME **************************************************************************************""")
print("                                                                    To                                                                                            ")
print("                                                                 AIRBEATS                                                                                          """)

# --- Audio file ---
FILENAME = "Project Testing.wav"
data, fs = sf.read(FILENAME, dtype='float32')
if data.ndim == 1:
    data = data.reshape((-1, 1))
n_samples, n_channels = data.shape

# --- System volume setup (Left hand) ---
devices = AudioUtilities.GetSpeakers()
interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
volume = interface.QueryInterface(IAudioEndpointVolume)

# --- Pitch control setup (Right hand) ---
pitch_factor = 1.0  # 1.0 = normal pitch
lock = threading.Lock()
position = 0
CHUNK_SIZE = 1024

# --- Current audio chunk for equalizer ---
audio_chunk = np.zeros((CHUNK_SIZE, n_channels), dtype=np.float32)

def apply_pitch_shift(chunk, factor):
    """Simple pitch shift using resampling."""
    if factor == 1.0:
        return chunk
    n_frames = int(len(chunk) / factor)
    shifted = resample(chunk, n_frames, axis=0)
    if len(shifted) < len(chunk):
        pad = np.zeros((len(chunk) - len(shifted), chunk.shape[1]))
        shifted = np.vstack((shifted, pad))
    else:
        shifted = shifted[:len(chunk)]
    return shifted

def audio_callback(outdata, frames, time_info, status):
    global position, audio_chunk
    if status:
        print(status)
    with lock:
        end = position + frames
        if end < n_samples:
            chunk = data[position:end]
        else:
            chunk = np.vstack((data[position:], data[:end - n_samples]))
        audio_chunk = chunk.copy()
        outdata[:] = apply_pitch_shift(chunk, pitch_factor)
        position = end % n_samples

# --- Start audio stream ---
stream = sd.OutputStream(samplerate=fs, channels=n_channels,
                         callback=audio_callback, blocksize=CHUNK_SIZE)
stream.start()

# --- Hand tracking setup ---
mpHands = mp.solutions.hands
hands = mpHands.Hands(max_num_hands=2, min_detection_confidence=0.7)
mpDraw = mp.solutions.drawing_utils
cap = cv2.VideoCapture(0)

def draw_equalizer(img, left_tip, right_tip):
    """Draw thin vertical equalizer bars at midpoint between hands."""
    num_bars = 25
    bar_width = 3
    max_height = 100

    mx = int((left_tip[0] + right_tip[0]) / 2)
    my = int((left_tip[1] + right_tip[1]) / 2)

    # RMS level for bars
    if audio_chunk.size == 0:
        level = 0
    else:
        rms = np.sqrt(np.mean(audio_chunk**2, axis=0))
        level = np.mean(rms)

    bar_heights = (level * max_height * np.random.rand(num_bars)).astype(int)
    spacing = 5
    start_x = mx - (num_bars * (bar_width + spacing)) // 2

    for i, h in enumerate(bar_heights):
        px = start_x + i * (bar_width + spacing)
        py_top = my - h // 2
        py_bottom = my + h // 2
        cv2.rectangle(img, (px, py_top), (px + bar_width, py_bottom), (255, 255, 255), -1)

try:
    while True:
        ret, img = cap.read()
        if not ret:
            break

        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = hands.process(imgRGB)

        hands_positions = {}  # store fingertip positions for equalizer

        if results.multi_hand_landmarks and results.multi_handedness:
            for handLms, handType in zip(results.multi_hand_landmarks, results.multi_handedness):
                mpDraw.draw_landmarks(img, handLms, mpHands.HAND_CONNECTIONS)
                h, w, _ = img.shape
                lmList = [(int(lm.x * w), int(lm.y * h)) for lm in handLms.landmark]

                if lmList:
                    x1, y1 = lmList[4]  # thumb tip
                    x2, y2 = lmList[8]  # index tip
                    length = np.hypot(x2 - x1, y2 - y1)

                    if handType.classification[0].label == "Left":
                        vol = np.interp(length, [10, 100],
                                        [volume.GetVolumeRange()[0], volume.GetVolumeRange()[1]])
                        volume.SetMasterVolumeLevel(vol, None)
                        hands_positions['Left'] = (x1, y1), (x2, y2)

                    if handType.classification[0].label == "Right":
                        factor = np.clip(np.interp(length, [10, 100], [0.7, 1]), 0.5, 1.5)
                        with lock:
                            pitch_factor = factor
                        hands_positions['Right'] = (x1, y1), (x2, y2)

                    cv2.circle(img, (x1, y1), 10, (255, 0, 0), cv2.FILLED)
                    cv2.circle(img, (x2, y2), 10, (255, 0, 0), cv2.FILLED)
                    cv2.line(img, (x1, y1), (x2, y2), (0, 255, 0), 3)

        # Draw equalizer only if both hands detected
        if 'Left' in hands_positions and 'Right' in hands_positions:
            left_tip = hands_positions['Left'][1]  # index fingertip
            right_tip = hands_positions['Right'][1]
            draw_equalizer(img, left_tip, right_tip)

        cv2.imshow("Volume (Left) + Pitch (Right)", img)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
finally:
    cap.release()
    cv2.destroyAllWindows()
    stream.stop()
    stream.close()
