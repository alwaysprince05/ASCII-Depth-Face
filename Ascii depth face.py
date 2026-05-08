
# ── Auto-install ─────────────────────────────────────────────────────────────
import subprocess, sys, importlib
for mod, pkg in [("cv2","opencv-python"),("mediapipe","mediapipe"),("numpy","numpy")]:
    try:
        importlib.import_module(mod)
    except ImportError:
        print(f"[setup] installing {pkg}...")
        subprocess.check_call([sys.executable,"-m","pip","install",pkg,"-q"])

import cv2, mediapipe as mp, numpy as np, random, math, time

# ════════════════════════════════════════════════════
#  SETTINGS — tweak these
# ════════════════════════════════════════════════════
WIN       = 900      # window size
CELL      = 11       # char cell size in pixels (bigger = more readable)
SEG_THR   = 0.40     # body mask threshold
GAMMA     = 0.70     # face contrast (lower = more shadow detail)

# Rain: each column has independent rain drops falling DOWN
RAIN_SPEED_MIN = 0.3   # cells per frame (slow columns)
RAIN_SPEED_MAX = 0.9   # cells per frame (fast columns)
DROP_LENGTH    = 18    # how many cells long each rain drop is

# Colour: "iridescent", "matrix", "fire"
COLOUR_MODE = "iridescent"
# ════════════════════════════════════════════════════

COLS = WIN // CELL
ROWS = WIN // CELL

# ASCII density ramp: space=empty, right side=bright/dense
RAMP = " .:!+*=-$%#@▓█"

def brightness_to_char(b):
    """0-255 brightness → char from density ramp"""
    idx = int(b / 255.0 * (len(RAMP)-1))
    return RAMP[max(0, min(len(RAMP)-1, idx))]

def get_col(c, r, b, t, is_head=False):
    """Return BGR colour for a char"""
    if is_head:
        return (255, 255, 255)   # bright white leading flash
    bfac = b / 255.0
    if COLOUR_MODE == "matrix":
        g = int(60 + 195 * bfac)
        return (0, g, int(g*0.25))
    elif COLOUR_MODE == "fire":
        return (0, int(120*bfac), int(200+55*bfac))
    else:  # iridescent
        nx = c/COLS; ny = r/ROWS
        w  = math.sin(t*0.7 + nx*6 + ny*4)
        h  = (w+1)*0.5
        rv = int((210-160*h)*(0.3+0.7*bfac))
        gv = int((230-20*abs(h-0.2))*(0.4+0.6*bfac))
        bv = int((160+90*h)*(0.5+0.5*bfac))
        return (max(0,min(255,bv)), max(0,min(255,gv)), max(0,min(255,rv)))

# ── Rain drop state ───────────────────────────────────────────────────────────
# Each column: head position (float, 0=top, ROWS=bottom), speed
rain_heads  = np.random.uniform(0, ROWS, COLS)
rain_speeds = np.random.uniform(RAIN_SPEED_MIN, RAIN_SPEED_MAX, COLS)

# ── MediaPipe ─────────────────────────────────────────────────────────────────
seg = mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=1)

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
if not cap.isOpened():
    sys.exit("[error] No webcam found.")

cv2.namedWindow("ASCII Depth Face", cv2.WINDOW_NORMAL)
cv2.resizeWindow("ASCII Depth Face", WIN, WIN)

# Two layers:
# layer_face  = static face ASCII (full brightness, no fade)
# layer_rain  = rain drops on top (fades fast)
layer_face = np.zeros((WIN, WIN, 3), dtype=np.uint8)
layer_rain = np.zeros((WIN, WIN, 3), dtype=np.uint8)

t0 = time.time()
print("[running]  Q / ESC to quit")

while True:
    ok, frame = cap.read()
    if not ok: break

    frame = cv2.flip(frame, 1)
    rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    now   = time.time() - t0

    # ── Segment body ──────────────────────────────────────────────────────────
    res      = seg.process(rgb)
    body_map = cv2.resize(res.segmentation_mask, (WIN,WIN),
                          interpolation=cv2.INTER_LINEAR)

    # ── Brightness/depth map ──────────────────────────────────────────────────
    gray    = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray_eq = cv2.equalizeHist(gray)                        # boost face contrast
    gray_sm = cv2.GaussianBlur(gray_eq, (3,3), 0)
    gray_big = cv2.resize(gray_sm, (WIN,WIN), interpolation=cv2.INTER_LINEAR)

    # Gamma curve to deepen shadows
    lut = np.array([int((i/255.0)**GAMMA * 255) for i in range(256)], dtype=np.uint8)
    gray_big = cv2.LUT(gray_big, lut)

    # Downsample to cell grid
    cell_bright = cv2.resize(gray_big,   (COLS,ROWS), interpolation=cv2.INTER_AREA)
    cell_body   = cv2.resize(body_map,   (COLS,ROWS), interpolation=cv2.INTER_AREA)

    # ── Advance rain drops DOWNWARD ───────────────────────────────────────────
    rain_heads = rain_heads + rain_speeds   # move DOWN each frame
    # When drop fully exits bottom, reset to above the top
    for c in range(COLS):
        if rain_heads[c] - DROP_LENGTH > ROWS:
            rain_heads[c] = -random.randint(0, DROP_LENGTH)
            rain_speeds[c] = random.uniform(RAIN_SPEED_MIN, RAIN_SPEED_MAX)

    # ── Clear layers ──────────────────────────────────────────────────────────
    layer_face[:] = 0
    layer_rain = (layer_rain.astype(np.float32) * 0.55).astype(np.uint8)  # rain fades fast

    # ── Draw face ASCII layer (full clear each frame = crisp face detail) ─────
    for c in range(COLS):
        for r in range(ROWS):
            b_val = cell_body[r, c]
            if b_val < SEG_THR:
                continue                      # outside body

            brightness = int(cell_bright[r, c])
            if brightness < 15:
                continue                      # deep shadow = no char = face depth

            ch  = brightness_to_char(brightness)
            col = get_col(c, r, brightness, now)
            px  = c * CELL
            py  = r * CELL + CELL             # baseline

            cv2.putText(layer_face, ch, (px, py),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        CELL/37.0, col, 1, cv2.LINE_AA)

    # ── Draw rain DROP layer (falls down over face) ───────────────────────────
    for c in range(COLS):
        head_r = rain_heads[c]                # float row position of drop head

        for drop_i in range(DROP_LENGTH):
            r = int(head_r) - drop_i          # rows from head upward
            if r < 0 or r >= ROWS:
                continue

            # Only draw rain where body exists
            if cell_body[r, c] < SEG_THR:
                continue

            brightness = int(cell_bright[r, c])
            if brightness < 10:
                continue

            # Pick a random char for rain (changes every frame = flickering rain)
            ch = random.choice("01アイウエオカキクケコ01")

            # Brightness fades from head (bright) to tail (dim)
            fade    = 1.0 - drop_i / DROP_LENGTH
            is_head = (drop_i == 0)

            if is_head:
                col = (255, 255, 255)         # white flash at head
            else:
                base_col = get_col(c, r, brightness, now)
                col = tuple(int(v * fade) for v in base_col)

            px = c * CELL
            py = r * CELL + CELL

            cv2.putText(layer_rain, ch, (px, py),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        CELL/37.0, col, 1, cv2.LINE_AA)

    # ── Combine: face base + rain on top ──────────────────────────────────────
    # Face layer dimmed slightly so rain pops on top
    combined = cv2.addWeighted(layer_face, 0.75, layer_rain, 1.0, 0)

    # ── Bloom ─────────────────────────────────────────────────────────────────
    blur1 = cv2.GaussianBlur(combined, (5,5),  0)
    blur2 = cv2.GaussianBlur(combined, (17,17), 0)
    out   = cv2.addWeighted(combined, 1.0, blur1, 0.35, 0)
    out   = cv2.addWeighted(out,      1.0, blur2, 0.15, 0)

    cv2.putText(out, "Q quit", (8, WIN-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (30,50,30), 1, cv2.LINE_AA)

    cv2.imshow("ASCII Depth Face", out)
    if cv2.waitKey(1) & 0xFF in (ord("q"),ord("Q"),27):
        break

cap.release()
cv2.destroyAllWindows()
seg.close()
print("[done]")