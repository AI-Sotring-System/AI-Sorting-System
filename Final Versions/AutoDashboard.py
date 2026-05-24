import time, os, cv2, threading, serial
import RPi.GPIO as GPIO
from picamera2 import Picamera2
from ultralytics import YOLO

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
hardware_lock = threading.Lock()
sorting = False
running = True
current_angle = 0
last_box = None
last_label = None
last_conf = 0.0 
latest_frame = None  
inventory = {k: 0 for k in BIN_ANGLES.keys()}
phase = "IDLE"

# ══════════════════════════════════════════
# HARDWARE & CAMERA SETUP
# ══════════════════════════════════════════

def setup_camera():
    cam = Picamera2()
    config = cam.create_preview_configuration(
        main={"size": (640, 640), "format": "BGR888"},
        controls={
            "FrameDurationLimits": (33333, 33333),
            #"ExposureTime": 10000,
            #"AeEnable": True,
            #"AnalogueGain": 1.0,                   
            "AfMode": 2      
            #"AfRange": 1       
        }
    )
    cam.configure(config)
    cam.start() 
    return cam

def rotate_to(target_angle):
    global current_angle
    diff = (target_angle - current_angle + 180) % 360 - 180
    if abs(diff) < 1: return
    GPIO.output(DIR_PIN, GPIO.HIGH if diff > 0 else GPIO.LOW)
    steps = int((abs(diff) / 360.0) * TOTAL_STEPS_REV)
    for i in range(steps):
        delay = STEP_DELAY * 1.5 if (i < 20 or i > steps-20) else STEP_DELAY
        GPIO.output(STEP_PIN, GPIO.HIGH); time.sleep(delay)
        GPIO.output(STEP_PIN, GPIO.LOW); time.sleep(delay)
    current_angle = target_angle

# ══════════════════════════════════════════
# BACKGROUND INFERENCE THREAD
# ══════════════════════════════════════════

def inference_thread(model_path, arduino_ser):
    global sorting, last_box, last_label, last_conf, phase, latest_frame
    model = YOLO(model_path)
    detections = {}

    while running:
        if not sorting and latest_frame is not None:
            results = model.predict(latest_frame, conf=CONFIDENCE_THRESHOLD, imgsz=320, verbose=False)
            
            if results and len(results[0].boxes):
                box = results[0].boxes[0]
                lbl = model.names[int(box.cls)]
                last_box, last_label, last_conf = box, lbl, float(box.conf)
                
                detections[lbl] = detections.get(lbl, 0) + 1
                if detections[lbl] >= 3:
                    sorting = True
                    phase = "SORTING"
                    
                    with hardware_lock:
                        rotate_to(BIN_ANGLES.get(lbl, 0))
                        time.sleep(0.3)
                        if arduino_ser:
                            arduino_ser.write(b"OPEN\n")
                            # Keep value displayed UNTIL this moment
                            last_conf = 0.0 
                            last_label = None
                            last_box = None
                            time.sleep(0.8)
                            arduino_ser.write(b"CLOSE\n")
                        time.sleep(0.3)
                        rotate_to(0)
                        current_angle = 0
                        inventory[lbl] += 1
                    
                    detections = {}
                    sorting = False
                    phase = "SCANNING"
            else:
                if not sorting:
                    last_box = last_label = None
                    last_conf = 0.0
                    detections = {}
        
        time.sleep(0.01)

# ══════════════════════════════════════════
# UI DRAWING
# ══════════════════════════════════════════

def draw_enhanced_ui(frame, fps):
    h, w = frame.shape[:2]
    panel_w = 280
    ui_panel = cv2.copyMakeBorder(frame, 0, 0, 0, panel_w, cv2.BORDER_CONSTANT, value=(25, 25, 25))
    
    # 1. Header
    cv2.rectangle(ui_panel, (w, 0), (w+panel_w, 60), (45, 45, 45), -1)
    cv2.putText(ui_panel, "COMPONENT SORTER", (w+20, 40), cv2.FONT_HERSHEY_DUPLEX, 0.7, (255, 255, 255), 1)

    # 2. Status
    status_color = (0, 255, 0) if not sorting else (0, 165, 255)
    cv2.circle(ui_panel, (w+30, 100), 8, status_color, -1)
    cv2.putText(ui_panel, f"PHASE: {phase}", (w+55, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
    cv2.putText(ui_panel, f"FPS: {fps:.1f}", (w+20, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)

    # 3. Confidence Section
    cv2.line(ui_panel, (w+20, 170), (w+panel_w-20, 170), (60, 60, 60), 1)
    cv2.putText(ui_panel, "CURRENT SCAN", (w+20, 200), cv2.FONT_HERSHEY_DUPLEX, 0.5, (100, 255, 180), 1)
    
    if last_label:
        color = CLASS_COLORS.get(last_label, (255, 255, 255))
        cv2.putText(ui_panel, str(last_label).upper(), (w+20, 235), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.rectangle(ui_panel, (w+20, 250), (w+220, 265), (40, 40, 40), -1)
        fill_w = int(200 * last_conf)
        if fill_w > 0:
            cv2.rectangle(ui_panel, (w+20, 250), (w+20+fill_w, 265), color, -1)
        cv2.putText(ui_panel, f"{last_conf:.1%}", (w+20, 285), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
    else:
        cv2.putText(ui_panel, "IDLE", (w+20, 235), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100, 100, 100), 1)

    # 4. Inventory (Colored)
    cv2.line(ui_panel, (w+20, 315), (w+panel_w-20, 315), (60, 60, 60), 1)
    cv2.putText(ui_panel, "SESSION INVENTORY", (w+20, 340), cv2.FONT_HERSHEY_DUPLEX, 0.5, (100, 255, 180), 1)
    
    y_start = 375
    for i, (item, count) in enumerate(inventory.items()):
        item_color = CLASS_COLORS.get(item, (200, 200, 200))
        cv2.putText(ui_panel, f"{item}:", (w+20, y_start + (i*35)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1)
        cv2.putText(ui_panel, f"{count}", (w+220, y_start + (i*35)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, item_color, 2)

    # Camera Overlays
    if last_box is not None and not sorting:
        x1, y1, x2, y2 = map(int, last_box.xyxy[0])
        cv2.rectangle(ui_panel, (x1, y1), (x2, y2), (0, 255, 180), 2)

    return ui_panel

# ══════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════

def main():
    global latest_frame, running
    GPIO.setmode(GPIO.BCM)
    GPIO.setup([STEP_PIN, DIR_PIN], GPIO.OUT)
    
    try: 
        arduino_ser = serial.Serial(ARDUINO_PORT, ARDUINO_BAUD, timeout=1)
        time.sleep(2)
    except: 
        arduino_ser = None

    camera = setup_camera()
    threading.Thread(target=inference_thread, args=(MODEL_PATH, arduino_ser), daemon=True).start()

    win_name = "AI Dashboard"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, 920, 640) 

    t_prev = time.time()
    
    try:
        while True:
            loop_start = time.time()
            frame = camera.capture_array()
            latest_frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            
            fps = 1.0 / max(time.time() - t_prev, 1e-6)
            t_prev = time.time()

            cv2.imshow(win_name, draw_enhanced_ui(latest_frame, fps))
            if cv2.waitKey(1) & 0xFF == ord('q'): break

            wait = (1.0 / FPS_CAP) - (time.time() - loop_start)
            if wait > 0: time.sleep(wait)

    finally:
        running = False
        camera.stop(); GPIO.cleanup(); cv2.destroyAllWindows()
        if arduino_ser: arduino_ser.close()

if __name__ == "__main__":
    main()
