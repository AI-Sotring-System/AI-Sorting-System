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
CONFIDENCE_THRESHOLD = 0.50

# ─── GLOBAL STATE ──────────────────────────
hardware_lock = threading.Lock()
sorting = False
running = True
current_angle = 0
last_box = None
last_label = None
last_conf = 0
latest_frame = None # Shared frame for the AI thread
detections = {}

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
            #"AfRange": 2,                           
            #"AeEnable": False                      
        }
    )
    cam.configure(config)
    cam.start()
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
        if i < 10 or i > (steps - 10):
            delay = STEP_DELAY * 1.5
        GPIO.output(STEP_PIN, GPIO.HIGH); time.sleep(delay)
        GPIO.output(STEP_PIN, GPIO.LOW); time.sleep(delay)
    
    current_angle = target_angle

# ══════════════════════════════════════════
# BACKGROUND INFERENCE THREAD
# ══════════════════════════════════════════

def inference_thread(model_path, arduino_ser):
    """ Runs AI in background to prevent UI lag. """
    global sorting, last_box, last_label, last_conf, detections, latest_frame
    model = YOLO(model_path)

    while running:
        # Only process AI if we aren't currently sorting and a frame is available
        if not sorting and latest_frame is not None:
            results = model.predict(latest_frame, conf=CONFIDENCE_THRESHOLD, imgsz=320, verbose=False)
            
            if results and len(results[0].boxes):
                box = results[0].boxes[0]
                lbl = model.names[int(box.cls)]
                last_box, last_label, last_conf = box, lbl, float(box.conf)
                
                detections[lbl] = detections.get(lbl, 0) + 1
                if detections[lbl] >= 3:
                    sorting = True
                    
                    # Automate the physical sorting sequence
                    def worker(target_lbl):
                        global sorting, detections, current_angle, last_box, last_label
                        with hardware_lock:
                            rotate_to(BIN_ANGLES.get(target_lbl, 0))
                            time.sleep(0.5)
                            if arduino_ser:
                                arduino_ser.write(b"OPEN\n")
                                # Clear UI elements as the gate opens
                                last_box = None
                                last_label = None
                                time.sleep(0.3)
                                arduino_ser.write(b"CLOSE\n")
                            time.sleep(0.5)
                            rotate_to(0)
                            current_angle = 0
                        detections = {}
                        sorting = False
                    
                    threading.Thread(target=worker, args=(lbl,), daemon=True).start()
            else:
                if not sorting:
                    last_box = None
                    detections = {}
        
        # Micro-sleep to prevent the thread from eating 100% CPU
        time.sleep(0.01)

# ══════════════════════════════════════════
# MAIN LOOP
# ══════════════════════════════════════════

def main():
    global sorting, latest_frame, running
    
    setup_gpio()
    try:
        arduino = serial.Serial(ARDUINO_PORT, ARDUINO_BAUD, timeout=1)
        time.sleep(2)
    except:
        arduino = None

    camera = setup_camera()
    
    # Start the background AI thread
    threading.Thread(target=inference_thread, args=(MODEL_PATH, arduino), daemon=True).start()

    win_name = "Sorter"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, 720, 720) 

    t_prev = time.time()

    try:
        while True:
            loop_start = time.time()
            
            # 1. Capture current frame
            raw_frame = camera.capture_array()
            # 2. Update the shared frame for the AI thread
            latest_frame = cv2.cvtColor(raw_frame, cv2.COLOR_RGB2BGR)
            
            # 3. Calculate UI FPS
            now = time.time()
            fps = 1.0 / max(now - t_prev, 1e-6)
            t_prev = now

            # 4. UI DRAWING
            status = "SORTING..." if sorting else "SCANNING..."
            cv2.putText(latest_frame, f"FPS: {fps:.1f} | {status}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            if last_box is not None:
                x1, y1, x2, y2 = map(int, last_box.xyxy[0])
                color = CLASS_COLORS.get(last_label, (0, 255, 0))
                cv2.rectangle(latest_frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(latest_frame, f"{last_label}", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            cv2.imshow(win_name, latest_frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

            # 5. Maintain 30 FPS timing
            elapsed = time.time() - loop_start
            wait = (1.0 / FPS_CAP) - elapsed
            if wait > 0:
                time.sleep(wait)

    finally:
        running = False # Tell AI thread to stop
        camera.stop()
        if arduino: arduino.close()
        GPIO.cleanup()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
