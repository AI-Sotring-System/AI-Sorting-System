#include <Servo.h>

Servo gate;
#define SERVO_PIN 2
#define CLOSED_POS 120  // adjust to match your SERVO_CLOSED_DC equivalent
#define OPEN_POS   0  // adjust to match your SERVO_OPEN_DC equivalent

void setup() {
  Serial.begin(9600);
  gate.attach(SERVO_PIN);
  gate.write(CLOSED_POS);
}

void loop() {
  if (Serial.available()) {
    String cmd = Serial.readStringUntil('\n');
    cmd.trim();
    if (cmd == "OPEN")       gate.write(OPEN_POS);
    else if (cmd == "CLOSE") gate.write(CLOSED_POS);
  }
}
