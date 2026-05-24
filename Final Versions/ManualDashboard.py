import time, os, cv2, threading, serial
import RPi.GPIO as GPIO
from picamera2 import Picamera2
from ultralytics import YOLO
from collections import Counter

os.environ.setdefault("DISPLAY", ":0")

# ─── CONFIGURATION ─────────────────────────────
STEP_PIN, DIR_PIN = 17, 27 
ARDUINO_PORT, ARDUINO_BAUD = "/dev/ttyUSB0", 9600
BIN_ANGLES = {"Capacitor": 0, "Fuse": 72, "Inductor": 144, "LED": 216, "Resistor": 288}
CLASS_COLORS = {
    "Capacitor": (255, 200, 0), 
    "Fuse": (0, 100, 255), 
    "Inductor": (120, 255, 0), 
    "LED": (0, 255, 255), 
    "Resistor": (255, 0, 200)
}

TOTAL_STEPS_REV = 3200 
STEP_DELAY = 0.00025 
FPS_CAP = 30 
MODEL_PATH = "/home/raspberry/best.pt"
CONFIDENCE_THRESHOLD = 0.60 

# ─── GLOBAL STATE ──────────────────────────
current_angle = 0
sort_counts = {k: 0 for k in BIN_ANGLES.keys()}
phase = "STANDBY"
active_label = None
active_box = None
active_conf = 0.0
latest_frame = None
running = True
hardware_lock = threading.Lock()

# ══════════════════════════════════════════
# HARDWARE & CAMERA SETUP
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

def rotate_to(target_angle):
    global current_angle
    diff = (target_angle - current_angle + 180) % 360 - 180
    if abs(diff) < 1: return
    GPIO.output(DIR_PIN, GPIO.HIGH if diff > 0 else GPIO.LOW)
    steps = int((abs(diff) / 360.0) * TOTAL_STEPS_REV)
    for i in range(steps):
        delay = STEP_DELAY * 1.5 if (i < 15 or i > (steps - 15)) else STEP_DELAY
        GPIO.output(STEP_PIN, GPIO.HIGH); time.sleep(delay)
        GPIO.output(STEP_PIN, GPIO.LOW); time.sleep(delay)
    current_angle = target_angle

def inference_thread(model_path):
    global phase, active_label, active_box, active_conf, running
    model = YOLO(model_path)
    detection_buffer = []
    while running:
        if phase == "RECOGNIZING" and latest_frame is not None:
            results = model.predict(latest_frame, conf=CONFIDENCE_THRESHOLD, imgsz=320, verbose=False)
            if results and len(results[0].boxes):
                box = results[0].boxes[0]
                lbl = model.names[int(box.cls)]
                active_box, active_label, active_conf = box, lbl, float(box.conf)
                detection_buffer.append(lbl)
                if len(detection_buffer) >= 5:
                    most_common = Counter(detection_buffer).most_common(1)[0]
                    if most_common[1] >= 3:
                        active_label = most_common[0]
                        phase = "DETECTED"
                        detection_buffer = []
            else:
                if len(detection_buffer) > 0: detection_buffer.pop(0)
        time.sleep(0.01)

# ══════════════════════════════════════════
# NEW DASHBOARD UI DRAWING
# ══════════════════════════════════════════

def draw_enhanced_ui(frame, fps):
    h, w = frame.shape[:2]
    panel_w = 280
    # Sidebar Canvas
    canvas = cv2.copyMakeBorder(frame, 0, 0, 0, panel_w, cv2.BORDER_CONSTANT, value=(25, 25, 25))
    
    # 1. Header
    cv2.rectangle(canvas, (w, 0), (w+panel_w, 60), (45, 45, 45), -1)
    cv2.putText(canvas, "SORTER DASHBOARD", (w+20, 40), cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), 1)

    # 2. System Status
    status_color = (0, 255, 0) if phase == "STANDBY" else (0, 180, 255)
    cv2.circle(canvas, (w+30, 100), 8, status_color, -1)
    cv2.putText(canvas, f"PHASE: {phase}", (w+55, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    cv2.putText(canvas, f"FPS: {fps:.1f}", (w+20, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)

    # 3. Confidence Progress Bar
    cv2.line(canvas, (w+20, 170), (w+panel_w-20, 170), (60, 60, 60), 1)
    cv2.putText(canvas, "AI CONFIDENCE", (w+20, 195), cv2.FONT_HERSHEY_DUPLEX, 0.4, (100, 255, 180), 1)
    
    if active_label:
        color = CLASS_COLORS.get(active_label, (255, 255, 255))
        cv2.putText(canvas, str(active_label).upper(), (w+20, 225), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        # Bar background
        cv2.rectangle(canvas, (w+20, 240), (w+220, 255), (40, 40, 40), -1)
        # Bar fill
        fill_w = int(200 * active_conf)
        cv2.rectangle(canvas, (w+20, 240), (w+20+fill_w, 255), color, -1)
        cv2.putText(canvas, f"{active_conf:.1%}", (w+20, 275), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    # 4. Inventory List
    cv2.line(canvas, (w+20, 310), (w+panel_w-20, 310), (60, 60, 60), 1)
    cv2.putText(canvas, "INVENTORY", (w+20, 335), cv2.FONT_HERSHEY_DUPLEX, 0.4, (100, 255, 180), 1)
    y_off = 370
    for item, count in sort_counts.items():
        color = CLASS_COLORS.get(item, (200, 200, 200))
        cv2.putText(canvas, f"{item}:", (w+20, y_off), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)
        cv2.putText(canvas, f"{count}", (w+200, y_off), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        y_off += 30

    # 5. Bottom Instruction Banner
    cv2.rectangle(canvas, (0, h-60), (w, h), (0, 0, 0), -1)
    instr = phase_instructions.get(phase, "Wait...")
    cv2.putText(canvas, instr, (20, h-22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 180), 2)

    # 6. Camera Feed Overlays
    if active_box is not None and phase not in ["OPEN", "HOMING", "STANDBY"]:
        x1, y1, x2, y2 = map(int, active_box.xyxy[0])
        color = CLASS_COLORS.get(active_label, (255, 255, 255))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 3)
        cv2.putText(canvas, f"{active_label}", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        
    return canvas

phase_instructions = {
    "STANDBY": "Place Item & Press [ENTER] to Scan",
    "RECOGNIZING": "Identifying Component...",
    "DETECTED": "Press [ENTER] to Move Carousel",
    "ROTATING": "Busy (Motors Moving)...",
    "AT_BIN": "Press [ENTER] to Open Gate",
    "OPEN": "Gate Open - Press [ENTER] to Close",
    "HOMING": "Returning to Start..."
}

# ══════════════════════════════════════════
# MAIN LOOP
# ══════════════════════════════════════════

def main():
    global phase, active_label, active_box, latest_frame, running, active_conf
    GPIO.setmode(GPIO.BCM)
    GPIO.setup([STEP_PIN, DIR_PIN], GPIO.OUT)
    
    arduino = None
    try:
        arduino = serial.Serial(ARDUINO_PORT, ARDUINO_BAUD, timeout=1)
        time.sleep(2)
    except: pass
    
    camera = setup_camera()
    threading.Thread(target=inference_thread, args=(MODEL_PATH,), daemon=True).start()
    
    win_name = "Dashboard"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, 920, 640) 
    
    prev_time = time.time()

    try:
        while True:
            loop_start = time.time()
            raw_frame = camera.capture_array()
            latest_frame = cv2.cvtColor(raw_frame, cv2.COLOR_RGB2BGR)
            
            fps = 1.0 / max(time.time() - prev_time, 1e-6)
            prev_time = time.time()

            cv2.imshow(win_name, draw_enhanced_ui(latest_frame, fps))
            
            key = cv2.waitKey(1) & 0xFF
            if key == 13: # ENTER
                if phase == "STANDBY": 
                    phase = "RECOGNIZING"
                elif phase == "DETECTED":
                    phase = "ROTATING"
                    def motor_work():
                        with hardware_lock:
                            rotate_to(BIN_ANGLES.get(active_label, 0))
                            globals()['phase'] = "AT_BIN"
                    threading.Thread(target=motor_work, daemon=True).start()
                elif phase == "AT_BIN":
                    if arduino: 
                        arduino.write(b"OPEN\n")
                        # Keep bar/label visible until this exact moment
                        globals()['active_box'] = None 
                        globals()['active_conf'] = 0.0
                    phase = "OPEN"
                elif phase == "OPEN":
                    if arduino: arduino.write(b"CLOSE\n")
                    phase = "HOMING"
                    def home_work():
                        with hardware_lock:
                            time.sleep(0.3)
                            rotate_to(0)
                            sort_counts[active_label] += 1
                            globals()['active_label'] = None
                            globals()['phase'] = "STANDBY"
                    threading.Thread(target=home_work, daemon=True).start()
            elif key == ord('q'):
                break

            wait = (1.0 / FPS_CAP) - (time.time() - loop_start)
            if wait > 0: time.sleep(wait)

    finally:
        running = False
        if arduino: arduino.close()
        camera.stop(); GPIO.cleanup(); cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
