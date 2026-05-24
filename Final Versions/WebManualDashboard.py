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

# High-Performance Stepper Settings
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
confirm_event = threading.Event()
current_angle = 0
latest_jpeg = None
sort_counts = {k: 0 for k in BIN_ANGLES.keys()}

state = {
    "phase": "waiting",
    "label": "None",
    "conf": 0.0,
    "message": "System Ready",
    "action_btn": None,
    "action_id": None
}

# ─── 3. HARDWARE & CAMERA SETUP (SEPARATED) ───────────────

def setup_hardware():
    """Configures GPIO and Serial connections."""
    GPIO.setmode(GPIO.BCM)
    GPIO.setwarnings(False)
    GPIO.setup([STEP_PIN, DIR_PIN], GPIO.OUT)
    try:
        ser = serial.Serial(ARDUINO_PORT, ARDUINO_BAUD, timeout=1)
        time.sleep(2)
        return ser
    except:
        return None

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

# ─── 4. SIDEBAR DASHBOARD UI ──────────────────────────────

PAGE = """
<!DOCTYPE html>
<html>
<head>
    <title>Sorter Dashboard</title>
    <style>
        body { background: #0b0e14; color: #e1e1e1; font-family: sans-serif; padding: 20px; margin: 0; }
        .container { display: flex; gap: 20px; max-width: 1100px; margin: auto; }
        .feed-box { flex: 2; background: #161b22; padding: 20px; border-radius: 12px; border: 1px solid #30363d; }
        .stats-box { width: 280px; background: #161b22; padding: 20px; border-radius: 12px; border: 1px solid #30363d; }
        img { width: 100%; border-radius: 8px; border: 1px solid #333; }
        .stat-line { display: flex; justify-content: space-between; padding: 12px 0; border-bottom: 1px solid #21262d; align-items: center; }
        .val { color: #58a6ff; font-weight: bold; }
        .progress-track { width: 100%; height: 10px; background: #21262d; border-radius: 5px; margin-top: 10px; overflow: hidden; }
        #progress-fill { width: 0%; height: 100%; background: #58a6ff; transition: width 0.3s ease; }
        .btn { width: 100%; padding: 16px; margin-top: 15px; background: #238636; color: white; border: none; border-radius: 8px; cursor: pointer; display: none; font-weight: bold; }
        h2 { font-size: 0.8rem; color: #8b949e; text-transform: uppercase; letter-spacing: 1px; margin-top: 0; }
    </style>
</head>
<body>
    <div class="container">
        <div class="feed-box">
            <h2>Live Feed</h2>
            <img src="/stream">
            <p id="msg" style="margin-top:15px; color: #8b949e; font-style: italic;">System Status...</p>
            <button id="btn" class="btn" onclick="confirm()">Confirm Action</button>
        </div>
        <div class="stats-box">
            <h2>Detection Info</h2>
            <div class="stat-line"><span>Label</span><span class="val" id="lbl">-</span></div>
            <div style="padding: 12px 0;">
                <div style="display:flex; justify-content:space-between;"><span>Confidence</span><span class="val" id="cnf">0%</span></div>
                <div class="progress-track"><div id="progress-fill"></div></div>
            </div>
            <h2 style="margin-top:30px">Inventory</h2>
            <div id="history"></div>
        </div>
    </div>
    <script>
        const colors = {"Capacitor":"#FFC800", "Fuse":"#0064FF", "Inductor":"#78FF00", "LED":"#00FFFF", "Resistor":"#FF00C8"};
        async function refresh() {
            try {
                const r = await fetch('/api/state');
                const s = await r.json();
                document.getElementById('msg').innerText = s.message;
                document.getElementById('lbl').innerText = s.label;
                const percent = (s.conf * 100).toFixed(0);
                document.getElementById('cnf').innerText = percent + '%';
                const fill = document.getElementById('progress-fill');
                fill.style.width = percent + '%';
                fill.style.backgroundColor = colors[s.label] || "#58a6ff";
                
                let historyHtml = "";
                for (let k in s.counts) {
                    historyHtml += `<div class="stat-line"><span>${k}</span><span class="val" style="color:${colors[k]}">${s.counts[k]}</span></div>`;
                }
                document.getElementById('history').innerHTML = historyHtml;
                
                const b = document.getElementById('btn');
                if (s.action_btn) { b.style.display='block'; b.innerText=s.action_btn; }
                else { b.style.display='none'; }
            } catch(e) {}
        }
        function confirm() { fetch('/api/confirm', {method:'POST'}); }
        setInterval(refresh, 400);
    </script>
</body>
</html>
"""

# ─── 5. HARDWARE TASK & WORKER LOGIC ──────────────────────

def hardware_task(target_label, arduino):
    """Executes motor/gate sequence in background so video stays smooth."""
    global state, sort_counts
    
    with lock: state.update(phase="moving", message=f"Moving to {target_label} bin...", action_btn=None)
    rotate_to(BIN_ANGLES.get(target_label, 0))
    with lock: state.update(phase="at_bin", message="Carousel Ready.", action_btn="Open Gate")
    
    confirm_event.wait(); confirm_event.clear()
    with lock: state.update(phase="gate_open", message="Gate is OPEN", action_btn="Close & Home")
    if arduino: arduino.write(b"OPEN\n")
    
    confirm_event.wait(); confirm_event.clear()
    with lock: state.update(phase="homing", message="Returning Home...", action_btn=None)
    if arduino: arduino.write(b"CLOSE\n")
    time.sleep(0.3)
    rotate_to(0)
    
    sort_counts[target_label] += 1
    with lock: state.update(phase="waiting", label="None", conf=0.0, message="Ready for next item.", action_btn=None)

def worker(model, arduino, camera):
    global state, latest_jpeg
    detections = {}
    last_box = None
    
    while True:
        frame = camera.capture_array()
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        
        if state["phase"] == "waiting":
            results = model.predict(frame, conf=CONFIDENCE_THRESHOLD, imgsz=320, verbose=False)
            if results and len(results[0].boxes):
                box = results[0].boxes[0]; lbl = model.names[int(box.cls)]; conf = float(box.conf)
                last_box = box
                detections[lbl] = detections.get(lbl, 0) + 1
                with lock: state.update(label=lbl, conf=conf)
                if detections[lbl] >= 3:
                    with lock: state.update(phase="detected", message=f"Detected {lbl}. Proceed?", action_btn=f"Confirm {lbl}")
                    confirm_event.clear()
            else:
                detections = {}; last_box = None
                with lock: state.update(label="None", conf=0.0)

        if last_box is not None and state["phase"] in ["waiting", "detected"]:
            x1, y1, x2, y2 = map(int, last_box.xyxy[0])
            color = CLASS_COLORS.get(state["label"], (255, 255, 255))
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        with jpeg_lock:
            _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 60])
            latest_jpeg = buf.tobytes()

        if state["phase"] == "detected" and confirm_event.is_set():
            confirm_event.clear()
            threading.Thread(target=hardware_task, args=(state["label"], arduino), daemon=True).start()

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
            time.sleep(0.05)
    return Response(gen(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route("/api/state")
def api_state():
    res = dict(state); res["counts"] = sort_counts
    return jsonify(res)
@app.route("/api/confirm", methods=["POST"])
def api_confirm(): confirm_event.set(); return jsonify({"ok": True})

def main():
    ngrok.kill()
    ngrok.set_auth_token("Your Auth Token")
    url = ngrok.connect(5000).public_url
    print(f"AUTO-APP LIVE: {url}")
    
    arduino = setup_hardware()
    model = YOLO(MODEL_PATH)
    camera = setup_camera() # Now calling our dedicated function
    
    threading.Thread(target=worker, args=(model, arduino, camera), daemon=True).start()
    app.run(host="0.0.0.0", port=5000, threaded=True, use_reloader=False)

if __name__ == "__main__":
    main()
