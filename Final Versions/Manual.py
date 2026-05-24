import time, os, cv2, threading, serial
import RPi.GPIO as GPIO
from picamera2 import Picamera2
from ultralytics import YOLO

os.environ.setdefault("DISPLAY", ":0")

# ─── CONFIGURATION ─────────────────────────────
STEP_PIN, DIR_PIN = 17, 27 
ARDUINO_PORT, ARDUINO_BAUD = "/dev/ttyUSB0", 9600
BIN_ANGLES = {"Capacitor": 0, "Fuse": 72, "Inductor": 144, "LED": 216, "Resistor": 288}
CLASS_COLORS = {"Capacitor": (255, 200, 0), "Fuse": (0, 100, 255), "Inductor": (120, 255, 0), "LED": (0, 255, 255), "Resistor": (255, 0, 200)}

TOTAL_STEPS_REV = 3200 
STEP_DELAY = 0.00025 
FPS_CAP = 30 
MODEL_PATH = "/home/raspberry/best.pt"
CONFIDENCE_THRESHOLD = 0.60

# ─── GLOBAL STATE ──────────────────────────
current_angle = 0
phase = "STANDBY"
active_label = None
active_box = None
active_conf = 0.0
hardware_lock = threading.Lock()

# ══════════════════════════════════════════
# STANDALONE CAMERA SETUP
# ══════════════════════════════════════════

def setup_camera():
    cam = Picamera2()
    config = cam.create_preview_configuration(
        main={"size": (640, 640), "format": "BGR888"},
        controls={
            "FrameDurationLimits": (33333, 33333), 
            #"ExposureTime": 15000,                 
            #"AnalogueGain": 1.0,                   
            "AfMode": 2                           
            #"AeEnable": False                      
        }
    )
    cam.configure(config)
    cam.start()
    time.sleep(2) 
    return cam

# ══════════════════════════════════════════
# HARDWARE CONTROL
# ══════════════════════════════════════════

def setup_gpio():
    GPIO.setmode(GPIO.BCM)
    GPIO.setwarnings(False)
    GPIO.setup([STEP_PIN, DIR_PIN], GPIO.OUT)

def rotate_to(target_angle):
    global current_angle
    diff = (target_angle - current_angle + 180) % 360 - 180
    if abs(diff) < 1: return

    GPIO.output(DIR_PIN, GPIO.HIGH if diff > 0 else GPIO.LOW)
    steps = int((abs(diff) / 360.0) * TOTAL_STEPS_REV)

    for i in range(steps):
        delay = STEP_DELAY
        if i < 15 or i > (steps - 15):
            delay = STEP_DELAY * 1.5
            
        GPIO.output(STEP_PIN, GPIO.HIGH); time.sleep(delay)
        GPIO.output(STEP_PIN, GPIO.LOW); time.sleep(delay)
    
    current_angle = target_angle

# ══════════════════════════════════════════
# THREADED TASKS (Fixed Phase Transitions)
# ══════════════════════════════════════════

def run_rotation(target):
    global phase
    with hardware_lock:
        rotate_to(target)
        phase = "AT_BIN"

def run_homing():
    global phase, active_box, active_conf
    with hardware_lock:
        time.sleep(0.3)
        rotate_to(0)
        active_box = None
        active_conf = 0.0
        phase = "STANDBY"

# ══════════════════════════════════════════
# UI HELPERS
# ══════════════════════════════════════════

def draw_ui(frame, fps, instruction):
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, h-60), (w, h), (0, 0, 0), -1)
    
    # UI Text
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(frame, f"PHASE: {phase}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    
    # Confidence Display
    conf_suffix = f" ({active_conf:.0%})" if active_conf > 0 and active_label else ""
    cv2.putText(frame, f"{instruction}{conf_suffix}", (20, h-20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 180), 2)
    
    # Rectangle Logic
    if active_box is not None and phase not in ["OPEN", "HOMING", "STANDBY"]:
        x1, y1, x2, y2 = map(int, active_box.xyxy[0])
        color = CLASS_COLORS.get(active_label, (255, 255, 255))
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
        cv2.putText(frame, f"{active_label} {active_conf:.0%}", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    return frame

# ══════════════════════════════════════════
# MAIN LOGIC
# ══════════════════════════════════════════

def main():
    global phase, active_label, active_box, active_conf, current_angle
    
    setup_gpio()
    try:
        arduino = serial.Serial(ARDUINO_PORT, ARDUINO_BAUD, timeout=1)
        time.sleep(2)
    except:
        arduino = None
    
    camera = setup_camera()
    model = YOLO(MODEL_PATH)
    
    win_name = "Sorter"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, 720, 720) 
    
    fps = 0
    prev_time = time.time()
    detections = {}

    try:
        while True:
            loop_start = time.time()
            frame = camera.capture_array()
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            
            now = time.time()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now

            # Instruction Mapping (Explicitly defined for every phase)
            if phase == "STANDBY":
                instr = "Press ENTER to Scan Item"
            elif phase == "RECOGNIZING":
                instr = "Scanning..."
                results = model.predict(frame, conf=CONFIDENCE_THRESHOLD, imgsz=320, verbose=False)
                if results and len(results[0].boxes):
                    box = results[0].boxes[0]
                    lbl = model.names[int(box.cls)]
                    active_box, active_label, active_conf = box, lbl, float(box.conf)
                    detections[lbl] = detections.get(lbl, 0) + 1
                    if detections[lbl] >= 3: phase = "DETECTED"
            elif phase == "DETECTED":
                instr = f"Match: {active_label}. Press ENTER."
            elif phase == "BUSY":
                instr = "Moving Motors... Please Wait"
            elif phase == "AT_BIN":
                instr = "In Position. Press ENTER to Open."
            elif phase == "OPEN":
                instr = "Gate Open. Press ENTER to Home."
            elif phase == "HOMING":
                instr = "Returning Home... Please Wait"
            else:
                instr = "Wait..."

            display_frame = draw_ui(frame, fps, instr)
            cv2.imshow(win_name, display_frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == 13: # ENTER Key
                if phase == "STANDBY":
                    detections = {}
                    phase = "RECOGNIZING"
                elif phase == "DETECTED":
                    phase = "BUSY"
                    target = BIN_ANGLES.get(active_label, 0)
                    threading.Thread(target=run_rotation, args=(target,), daemon=True).start()
                elif phase == "AT_BIN":
                    if arduino: arduino.write(b"OPEN\n")
                    phase = "OPEN"
                elif phase == "OPEN":
                    if arduino: arduino.write(b"CLOSE\n")
                    phase = "HOMING"
                    threading.Thread(target=run_homing, daemon=True).start()
            
            elif key == ord('q'):
                break

            # FPS Cap
            elapsed = time.time() - loop_start
            wait = (1.0 / FPS_CAP) - elapsed
            if wait > 0:
                time.sleep(wait)

    finally:
        camera.stop()
        if arduino: arduino.close()
        GPIO.cleanup()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
