import time, os, io, threading
import cv2
import serial
import RPi.GPIO as GPIO
from flask import Flask, Response, jsonify, render_template_string
from picamera2 import Picamera2
from ultralytics import YOLO
from pyngrok import ngrok 

os.environ.setdefault("DISPLAY", ":0")

# ─── 1. CONFIGURATION ─────────────────────────────────────
STEP_PIN, DIR_PIN = 17, 27 
ARDUINO_PORT, ARDUINO_BAUD = "/dev/ttyUSB0", 9600

# High-Performance Stepper Settings (3200 steps/rev)
TOTAL_STEPS_REV = 3200 
STEP_DELAY      = 0.00025 

BIN_ANGLES = {"Capacitor": 0, "Fuse": 72, "Inductor": 144, "LED": 216, "Resistor": 288}
CLASS_COLORS = {
    "Capacitor": (255, 200, 0), "Fuse": (0, 100, 255),
    "Inductor": (120, 255, 0), "LED": (0, 255, 255),
    "Resistor": (255, 0, 200)
}

MODEL_PATH = "/home/raspberry/best.pt"
CONFIDENCE_THRESHOLD = 0.65

# ─── 2. SHARED STATE ──────────────────────────────────────
lock = threading.Lock()
jpeg_lock = threading.Lock()
current_angle = 0
latest_jpeg = None
sorting_active = False # New flag to prevent AI overlap
sort_counts = {k: 0 for k in BIN_ANGLES.keys()}

state = {
    "phase": "waiting",
    "label": "None",
    "conf": 0.0,
    "message": "System Ready - Scanning...",
}

# ─── 3. HARDWARE & CAMERA SETUP ───────────────────────────

def setup_hardware():
    GPIO.setmode(GPIO.BCM)
    GPIO.setwarnings(False)
    GPIO.setup([STEP_PIN, DIR_PIN], GPIO.OUT)
    try:
        ser = serial.Serial(ARDUINO_PORT, ARDUINO_BAUD, timeout=1)
        time.sleep(2)
        return ser
    except: return None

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
    return cam

def rotate_to(target_angle):
    global current_angle
    diff = (target_angle - current_angle + 180) % 360 - 180
    if abs(diff) < 1: return
    GPIO.output(DIR_PIN, GPIO.HIGH if diff > 0 else GPIO.LOW)
    steps = int((abs(diff) / 360.0) * TOTAL_STEPS_REV)
    for i in range(steps):
        delay = STEP_DELAY * 1.5 if (i < 20 or i > steps - 20) else STEP_DELAY
        GPIO.output(STEP_PIN, GPIO.HIGH); time.sleep(delay)
        GPIO.output(STEP_PIN, GPIO.LOW); time.sleep(delay)
    current_angle = target_angle

# ─── 4. MOBILE UI (REMOVED BUTTONS FOR AUTO-MODE) ──────────

PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no">
    <title>Auto AI Sorter</title>
    <style>
        :root { --bg: #0f172a; --card: #1e293b; --accent: #22c55e; --text: #f1f5f9; }
        body { background: var(--bg); color: var(--text); font-family: system-ui, sans-serif; margin: 0; padding: 15px; }
        .app-container { max-width: 600px; margin: auto; display: flex; flex-direction: column; gap: 15px; }
        .card { background: var(--card); border-radius: 16px; padding: 15px; border: 1px solid #334155; }
        .header { text-align: center; }
        .header h1 { font-size: 1rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 2px; }
        .stream-container { width: 100%; border-radius: 12px; overflow: hidden; background: #000; line-height: 0; }
        .stream-container img { width: 100%; height: auto; }
        .status-bar { margin: 15px 0 5px 0; text-align: center; font-weight: 600; color: var(--accent); }
        .progress-container { background: #334155; height: 10px; border-radius: 5px; overflow: hidden; margin-bottom: 5px; }
        #progress-fill { width: 0%; height: 100%; background: var(--accent); transition: width 0.2s ease; }
        .inventory-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(100px, 1fr)); gap: 10px; }
        .inv-item { background: #0f172a; padding: 12px; border-radius: 10px; text-align: center; border: 1px solid #334155; }
        .inv-label { font-size: 0.7rem; color: #94a3b8; display: block; margin-bottom: 2px; }
        .inv-count { font-size: 1.1rem; font-weight: bold; }
    </style>
</head>
<body>
    <div class="app-container">
        <div class="header"><h1>AI-Based Auto Sorter</h1></div>
        <div class="card">
            <div class="stream-container"><img src="/stream"></div>
            <div id="status" class="status-bar">Initializing...</div>
            <div class="progress-container"><div id="progress-fill"></div></div>
        </div>
        <div class="card">
            <h2 style="font-size: 0.8rem; color: #94a3b8; margin-top:0;">Session Inventory</h2>
            <div class="inventory-grid" id="inventory"></div>
        </div>
    </div>
    <script>
        const colors = {"Capacitor":"#FFC800", "Fuse":"#0064FF", "Inductor":"#78FF00", "LED":"#00FFFF", "Resistor":"#FF00C8"};
        async function refresh() {
            try {
                const r = await fetch('/api/state');
                const s = await r.json();
                document.getElementById('status').innerText = s.message;
                const percent = (s.conf * 100).toFixed(0);
                const fill = document.getElementById('progress-fill');
                fill.style.width = percent + '%';
                fill.style.backgroundColor = colors[s.label] || "#22c55e";
                let invHtml = "";
                for (let k in s.counts) {
                    invHtml += `<div class="inv-item"><span class="inv-label">${k}</span><span class="inv-count" style="color:${colors[k]}">${s.counts[k]}</span></div>`;
                }
                document.getElementById('inventory').innerHTML = invHtml;
            } catch(e) {}
        }
        setInterval(refresh, 300);
    </script>
</body>
</html>
"""

# ─── 5. AUTOMATED HARDWARE THREAD ─────────────────────────

def auto_hardware_worker(target_label, arduino):
    """Fully automated sequence: Move -> Open -> Close -> Home."""
    global state, sort_counts, sorting_active
    
    with lock: state.update(phase="sorting", message=f"Processing {target_label}...")
    
    # 1. Rotate to Bin
    rotate_to(BIN_ANGLES.get(target_label, 0))
    time.sleep(0.3)
    
    # 2. Gate Operation
    if arduino:
        arduino.write(b"OPEN\n")
        time.sleep(0.5) # Wait for component to drop
        arduino.write(b"CLOSE\n")
        time.sleep(0.3)
        
    # 3. Return Home
    rotate_to(0)
    
    # 4. Record and Reset
    sort_counts[target_label] += 1
    sorting_active = False
    with lock: state.update(phase="waiting", label="None", conf=0.0, message="Ready - Scanning...")

def worker(model, arduino, camera):
    global state, latest_jpeg, sorting_active
    detections = {}
    last_box = None
    
    while True:
        frame = camera.capture_array()
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        
        # Only scan if the hardware isn't busy sorting
        if not sorting_active:
            results = model.predict(frame, conf=CONFIDENCE_THRESHOLD, imgsz=320, verbose=False)
            if results and len(results[0].boxes):
                box = results[0].boxes[0]; lbl = model.names[int(box.cls)]; conf = float(box.conf)
                last_box = box
                detections[lbl] = detections.get(lbl, 0) + 1
                with lock: state.update(label=lbl, conf=conf)
                
                if detections[lbl] >= 3:
                    sorting_active = True # Lock AI scan
                    threading.Thread(target=auto_hardware_worker, args=(lbl, arduino), daemon=True).start()
                    detections = {}
            else:
                detections = {}; last_box = None
                with lock: state.update(label="None", conf=0.0)

        # Draw UI Overlays
        if last_box is not None and not sorting_active:
            x1, y1, x2, y2 = map(int, last_box.xyxy[0])
            color = CLASS_COLORS.get(state["label"], (255,255,255))
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"{state['label']} {state['conf']:.0%}", (x1, y1-12), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        with jpeg_lock:
            _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 60])
            latest_jpeg = buf.tobytes()
        time.sleep(0.01)

# ─── 6. FLASK SERVER & MAIN ──────────────────────────────

app = Flask(__name__)
@app.route("/")
def index(): return render_template_string(PAGE)
@app.route("/stream")
def stream():
    def gen():
        while True:
            with jpeg_lock:
                if latest_jpeg: yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + latest_jpeg + b'\r\n')
            time.sleep(0.06)
    return Response(gen(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route("/api/state")
def api_state():
    res = dict(state); res["counts"] = sort_counts
    return jsonify(res)

def main():
    ngrok.kill()
    ngrok.set_auth_token("Your Auth Token")
    url = ngrok.connect(5000).public_url
    print(f"AUTO-APP LIVE: {url}")
    
    arduino = setup_hardware()
    model = YOLO(MODEL_PATH)
    camera = setup_camera()
    
    threading.Thread(target=worker, args=(model, arduino, camera), daemon=True).start()
    app.run(host="0.0.0.0", port=5000, threaded=True, use_reloader=False)

if __name__ == "__main__":
    main()
