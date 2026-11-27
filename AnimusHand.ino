#include <BLE.h>

#define SERVICE_UUID           "6e400001-b5a0-f393-e0a9-e50e24dcca9e"
#define CHARACTERISTIC_UUID_RX "6e400002-b5a0-f393-e0a9-e50e24dcca9e"

constexpr int LED_PIN = 2;
constexpr int NUM_FINGERS = 5;

volatile bool deviceConnected = false;
volatile bool estopActive = false;
int fingerAngles[NUM_FINGERS] = {180, 180, 180, 180, 180};

void handleRxPayload(const String& raw) {
  String rx = raw;
  rx.trim();
  if (rx.length() == 0) return;

  if (rx.equalsIgnoreCase("STOP")) {
    estopActive = true;
    Serial.println("[BLE] E-STOP received.");
    return;
  }

  estopActive = false;
  int idx = 0;
  int start = 0;
  while (idx < NUM_FINGERS && start <= rx.length()) {
    int comma = rx.indexOf(',', start);
    String part = (comma == -1) ? rx.substring(start) : rx.substring(start, comma);
    part.trim();
    if (part.length() > 0) {
      fingerAngles[idx] = constrain(part.toInt(), 0, 180);
    }
    idx++;
    if (comma == -1) break;
    start = comma + 1;
  }

  int brightness = map(constrain(fingerAngles[1], 70, 170), 70, 170, 255, 0);
  analogWrite(LED_PIN, brightness);
  Serial.printf("[BLE] T:%d I:%d M:%d R:%d P:%d\n",
                fingerAngles[0], fingerAngles[1], fingerAngles[2],
                fingerAngles[3], fingerAngles[4]);
}

void setup() {
  Serial.begin(115200);
  pinMode(LED_PIN, OUTPUT);
  analogWrite(LED_PIN, 0);

  if (!BLE.begin("Animus-Hand")) {
    Serial.println("[BLE] Failed to start BLE.");
    while (true) {
      delay(1000);
    }
  }

  BLEServer server = BLE.createServer();
  server.onConnect([](BLEServer s, const BLEConnInfo& conn) {
    deviceConnected = true;
    Serial.printf("[BLE] Connected: %s\n", conn.getAddress().toString().c_str());
  });
  server.onDisconnect([](BLEServer s, const BLEConnInfo& conn, uint8_t reason) {
    deviceConnected = false;
    estopActive = false;
    analogWrite(LED_PIN, 0);
    Serial.printf("[BLE] Disconnected (0x%02X). Restarting advertising...\n", reason);
    s.startAdvertising();
  });

  BLEService service = server.createService(SERVICE_UUID);
  BLECharacteristic rxChar = service.createCharacteristic(
    CHARACTERISTIC_UUID_RX,
    BLEProperty::Write,
    BLEPermission::WriteOpen
  );
  rxChar.onWrite([](BLECharacteristic chr, const BLEConnInfo& conn) {
    handleRxPayload(chr.getStringValue());
  });

  server.start();

  BLEAdvertising adv = BLE.getAdvertising();
  adv.addServiceUUID(SERVICE_UUID);
  adv.start();

  Serial.println("[BLE] Animus-Hand ready.");
}

void loop() {
  if (estopActive) {
    digitalWrite(LED_PIN, ((millis() / 100) % 2) ? HIGH : LOW);
  }
  delay(10);
}
