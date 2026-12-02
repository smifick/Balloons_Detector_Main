// NodeMCU V3: D1 = GPIO5. Use only with an electrically verified
// low-current, 3.3 V-compatible control input or driver.
// This GPIO is not an isolated relay contact or a laser power output.
#include <Arduino.h>

constexpr uint8_t CONTROL_PIN = 5;
constexpr uint32_t LINK_TIMEOUT_MS = 350;
bool enabled = false;
uint32_t lastOn = 0;
uint32_t lastLedToggle = 0;
char driveMode = 'Z';

void releaseControl() {
  pinMode(CONTROL_PIN, INPUT); // high impedance, no internal pull-up
  enabled = false;
  driveMode = 'Z';
}

void setup() {
  releaseControl();
  digitalWrite(LED_BUILTIN, HIGH);
  pinMode(LED_BUILTIN, OUTPUT);
  Serial.begin(115200);
  Serial.println("LASER_CONTROL_V1 OFF");
}

void loop() {
  while (Serial.available()) {
    const char command = Serial.read();
    if (command == '1') {
      digitalWrite(CONTROL_PIN, LOW);
      pinMode(CONTROL_PIN, OUTPUT_OPEN_DRAIN);
      enabled = true;
      driveMode = 'L';
      lastOn = millis();
      Serial.println("ON");
    } else if (command == 'H') {
      digitalWrite(CONTROL_PIN, HIGH);
      pinMode(CONTROL_PIN, OUTPUT);
      enabled = true;
      driveMode = 'H';
      lastOn = millis();
      Serial.println("ON HIGH");
    } else if (command == '0') {
      releaseControl();
      Serial.println("OFF");
    } else if (command == '?') {
      Serial.println("LASER_CONTROL_V1");
      Serial.print("STATE=");
      Serial.print(enabled ? "ON" : "OFF");
      Serial.print(" GPIO5=");
      Serial.print(digitalRead(CONTROL_PIN));
      Serial.print(" UPTIME_MS=");
      Serial.print(millis());
      Serial.print(" DRIVE=");
      Serial.println(driveMode);
    }
  }
  if (enabled && uint32_t(millis() - lastOn) >= LINK_TIMEOUT_MS) {
    releaseControl();
    Serial.println("TIMEOUT OFF");
  }
  if (uint32_t(millis() - lastLedToggle) >= 500) {
    lastLedToggle = millis();
    digitalWrite(LED_BUILTIN, !digitalRead(LED_BUILTIN));
  }
  delay(1);
}
