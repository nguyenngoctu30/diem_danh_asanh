/*
  ĐIỂM DANH RFID: ESP32 + RC522 + TFT ILI9341 240x320 + Supabase
  Tiếng Việt có dấu trên màn hình, sĩ số "có mặt/tổng", danh sách quét gần nhất.

  Thư viện cần cài (Library Manager):
    - MFRC522 (GithubCommunity / miguelbalboa)
    - Adafruit GFX Library
    - Adafruit ILI9341
    - U8g2_for_Adafruit_GFX      <-- MỚI (font tiếng Việt)
    - ArduinoJson (v7)

  Đấu dây TFT:   CS=27  DC=26  RESET=25  SCK=18  SDI(MOSI)=23  SDO(MISO)=19  LED=3.3V  VCC=3.3V  GND
  Đấu dây RC522: SDA(SS)=33  SCK=14  MOSI=13  MISO=32  RST=21  3.3V  GND   (chỉ 3.3V!)

  Trước khi nạp: chạy schema_v2.sql trong Supabase.
*/

#include <SPI.h>
#include <WiFi.h>
#include <HTTPClient.h>
#include <WiFiClientSecure.h>
#include <ArduinoJson.h>
#include <MFRC522.h>
#include <Adafruit_GFX.h>
#include <Adafruit_ILI9341.h>
#include <U8g2_for_Adafruit_GFX.h>
#include <time.h>

// ====== CẤU HÌNH ======
const char* WIFI_SSID  = "Vimarvtd";
const char* WIFI_PASS  = "vtd122022";
const char* SB_BASE    = "https://zrgkbqrpdwgdrzanopxa.supabase.co/rest/v1";
const char* SB_KEY     = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6InpyZ2ticXJwZHdnZHJ6YW5vcHhhIiwicm9sZSI6ImFub24iLCJpYXQiOjE3OTYwODg2MzYsImV4cCI6MjExMTY2NDYzNn0._iyJ5DT4TDS_87ATn4l_u67NNts-NZoE_lwIFmIggJs";
const char* DEVICE_ID  = "esp32-cong-01";
const char* CLASS_NAME = "12A3";            // PHẢI trùng tên lớp trên web

const unsigned long POLL_MS = 5000;         // cứ mỗi 5 giây hỏi Supabase để cập nhật sĩ số

// ====== CHÂN TFT ======
#define TFT_SCK  18
#define TFT_MISO 19
#define TFT_MOSI 23
#define TFT_CS   27
#define TFT_DC   26
#define TFT_RST  25

// ====== CHÂN RC522 ======
#define RC_SCK   14
#define RC_MISO  32
#define RC_MOSI  13
#define RC_SS    33
#define RC_RST   21

SPIClass tftSPI(HSPI);
Adafruit_ILI9341 tft(&tftSPI, TFT_DC, TFT_CS, TFT_RST);
MFRC522 rfid(RC_SS, RC_RST);

// ====== MÀU ======
#define RGB565(r, g, b) ((uint16_t)((((r) & 0xF8) << 8) | (((g) & 0xFC) << 3) | ((b) >> 3)))
const uint16_t C_BG    = RGB565(11, 18, 32);
const uint16_t C_CARD  = RGB565(24, 36, 62);
const uint16_t C_HEAD  = RGB565(29, 78, 216);
const uint16_t C_TEXT  = RGB565(241, 245, 249);
const uint16_t C_DIM   = RGB565(148, 163, 184);
const uint16_t C_OK    = RGB565(34, 197, 94);
const uint16_t C_OUT   = RGB565(245, 158, 11);
const uint16_t C_ERR   = RGB565(239, 68, 68);
const uint16_t C_INFO  = RGB565(59, 130, 246);
const uint16_t C_TRACK = RGB565(51, 65, 85);

// =====================================================================
//  CHỮ TIẾNG VIỆT: vẽ font unifont (u8g2) vào canvas 1-bit rồi phóng to ra TFT
// =====================================================================
#define CV_W    320
#define CV_H    20
#define CV_BASE 15

GFXcanvas1 canvas(CV_W, CV_H);
U8G2_FOR_ADAFRUIT_GFX u8g2;

// Đọc 1 ký tự UTF-8
uint16_t nextCp(const char*& p) {
  uint8_t c = (uint8_t)*p;
  if (!c) return 0;
  p++;
  if (c < 0x80) return c;
  int extra = (c >= 0xF0) ? 3 : (c >= 0xE0) ? 2 : 1;
  uint32_t cp = (extra == 1) ? (c & 0x1F) : (extra == 2) ? (c & 0x0F) : (c & 0x07);
  while (extra-- > 0 && (((uint8_t)*p) & 0xC0) == 0x80) { cp = (cp << 6) | ((uint8_t)*p & 0x3F); p++; }
  return cp > 0xFFFF ? '?' : (uint16_t)cp;
}

void encodeCp(uint16_t cp, char* o) {
  if (cp < 0x80)       { o[0] = cp; o[1] = 0; }
  else if (cp < 0x800) { o[0] = 0xC0 | (cp >> 6); o[1] = 0x80 | (cp & 0x3F); o[2] = 0; }
  else                 { o[0] = 0xE0 | (cp >> 12); o[1] = 0x80 | ((cp >> 6) & 0x3F); o[2] = 0x80 | (cp & 0x3F); o[3] = 0; }
}

// Thử font Việt 1, nếu không có ký tự đó thì dùng font Việt 2 (chữ có 2 dấu như ấ, ệ, ợ...)
int glyphWidth(const char* b, bool setOnly = false) {
  u8g2.setFont(u8g2_font_unifont_t_vietnamese1);
  int w = u8g2.getUTF8Width(b);
  if (w <= 0) {
    u8g2.setFont(u8g2_font_unifont_t_vietnamese2);
    w = u8g2.getUTF8Width(b);
  }
  return w;
}

int measure(const char* s) {
  int w = 0;
  while (uint16_t cp = nextCp(s)) {
    char b[4]; encodeCp(cp, b);
    int cw = glyphWidth(b);
    w += (cw > 0) ? cw : (cp == ' ' ? 8 : 0);
  }
  return w;
}

// Cắt bớt chữ và thêm "..." nếu quá rộng
String clip(const String& str, int maxW) {
  if (measure(str.c_str()) <= maxW) return str;
  const char* base = str.c_str();
  const char* p = base;
  int dots = measure("...");
  int w = 0;
  String out;
  while (true) {
    const char* start = p;
    uint16_t cp = nextCp(p);
    if (!cp) break;
    char b[4]; encodeCp(cp, b);
    int cw = glyphWidth(b);
    if (cw <= 0) cw = (cp == ' ') ? 8 : 0;
    if (w + cw + dots > maxW) break;
    w += cw;
    out += str.substring(start - base, p - base);
  }
  return out + "...";
}

int fitScale(const String& s, int maxW, int maxScale) {
  int w = measure(s.c_str());
  for (int sc = maxScale; sc >= 1; sc--) if (w * sc <= maxW) return sc;
  return 1;
}

// Vẽ chữ Việt: y = đỉnh ô chữ (cao 20*scale), align: 0 trái, 1 giữa, 2 phải
void drawVN(const String& str, int x, int y, uint8_t scale, uint16_t color, uint8_t align = 0) {
  const char* s = str.c_str();
  canvas.fillScreen(0);
  int cx = 0;
  while (uint16_t cp = nextCp(s)) {
    char b[4]; encodeCp(cp, b);
    int cw = glyphWidth(b);
    if (cw <= 0) { cx += (cp == ' ') ? 8 : 0; continue; }
    if (cx + cw > CV_W) break;
    u8g2.drawUTF8(cx, CV_BASE, b);
    cx += cw;
  }
  if (cx <= 0) return;

  int px = x;
  if (align == 1)      px = x - (cx * scale) / 2;
  else if (align == 2) px = x - cx * scale;

  for (int row = 0; row < CV_H; row++) {
    int run = -1;
    for (int col = 0; col <= cx; col++) {
      bool on = (col < cx) && canvas.getPixel(col, row);
      if (on && run < 0) run = col;
      if (!on && run >= 0) {
        tft.fillRect(px + run * scale, y + row * scale, (col - run) * scale, scale, color);
        run = -1;
      }
    }
  }
}

// =====================================================================
//  TRẠNG THÁI
// =====================================================================
struct Rec { String n, d, t; };
Rec rec[4];
int recN = 0;
int present = 0, total = 0;

bool showingResult = false;
unsigned long resultAt = 0;

String nowHM() {
  struct tm ti;
  if (!getLocalTime(&ti, 0)) return "--:--";
  char b[8];
  strftime(b, sizeof(b), "%H:%M", &ti);
  return String(b);
}

int wifiBars() {
  if (WiFi.status() != WL_CONNECTED) return 0;
  int r = WiFi.RSSI();
  return r > -60 ? 4 : r > -70 ? 3 : r > -80 ? 2 : 1;
}

// =====================================================================
//  GIAO DIỆN
// =====================================================================
void drawWifi(int x, int y) {
  int bars = wifiBars();
  for (int i = 0; i < 4; i++) {
    int h = 4 + i * 4;
    uint16_t c = (i < bars) ? C_TEXT : RGB565(96, 125, 200);
    tft.fillRect(x + i * 6, y + 16 - h, 4, h, c);
  }
}

void drawHeader() {
  tft.fillRect(0, 0, 320, 32, C_HEAD);
  drawVN(String("Lớp ") + CLASS_NAME, 10, 6, 1, C_TEXT);
  drawWifi(292, 8);
  drawVN(nowHM(), 282, 6, 1, C_TEXT, 2);
}

void drawDashboard() {
  tft.fillScreen(C_BG);
  drawHeader();

  // ---- Thẻ sĩ số ----
  tft.fillRoundRect(8, 40, 304, 78, 10, C_CARD);
  drawVN("Sĩ số có mặt hôm nay", 20, 42, 1, C_DIM);

  String ps = String(present);
  tft.setTextSize(5);
  tft.setTextColor(present > 0 ? C_OK : C_TEXT);
  tft.setCursor(20, 62);
  tft.print(ps);
  tft.setTextSize(3);
  tft.setTextColor(C_DIM);
  tft.setCursor(20 + ps.length() * 30 + 2, 78);
  tft.print("/" + String(total));

  int pct = total > 0 ? (present * 100 / total) : 0;
  String pt = String(pct) + "%";
  tft.setTextSize(3);
  tft.setTextColor(C_TEXT);
  tft.setCursor(300 - pt.length() * 18, 66);
  tft.print(pt);

  tft.fillRoundRect(20, 108, 280, 6, 3, C_TRACK);
  if (total > 0 && present > 0) {
    int bw = 280 * present / total;
    if (bw < 6) bw = 6;
    if (bw > 280) bw = 280;
    tft.fillRoundRect(20, 108, bw, 6, 3, C_OK);
  }

  // ---- Thẻ quét gần nhất ----
  tft.fillRoundRect(8, 124, 304, 58, 10, C_CARD);
  if (recN == 0) {
    drawVN("Chưa có lượt quét hôm nay", 160, 142, 1, C_DIM, 1);
  } else {
    bool in = (rec[0].d == "in");
    uint16_t col = in ? C_OK : C_OUT;
    drawVN("Quét gần nhất", 20, 126, 1, C_DIM);

    String chip = String(in ? "VÀO " : "RA ") + rec[0].t;
    int cw = measure(chip.c_str()) + 16;
    tft.fillRoundRect(300 - cw, 127, cw, 20, 10, col);
    drawVN(chip, 300 - cw / 2, 127, 1, C_BG, 1);

    int sc = fitScale(rec[0].n, 284, 2);
    String nm = (sc == 1) ? clip(rec[0].n, 284) : rec[0].n;
    drawVN(nm, 20, sc == 2 ? 146 : 156, sc, col);
  }

  // ---- Danh sách các lượt trước đó ----
  for (int i = 1; i < recN && i <= 3; i++) {
    int y = 185 + (i - 1) * 18;
    bool in = (rec[i].d == "in");
    drawVN(rec[i].t, 12, y, 1, C_DIM);
    drawVN(clip(rec[i].n, 190), 62, y, 1, C_TEXT);
    drawVN(in ? "VÀO" : "RA", 308, y, 1, in ? C_OK : C_OUT, 2);
  }

  showingResult = false;
}

// Màn hình kết quả khi quét thẻ
void drawResult(const String& banner, const String& mainText, const String& sub,
                uint16_t accent, bool showCount) {
  tft.fillScreen(C_BG);
  tft.fillRect(0, 0, 320, 48, accent);
  drawVN(banner, 160, 4, 2, C_BG, 1);

  int sc = fitScale(mainText, 304, 3);
  String m = (sc == 1) ? clip(mainText, 304) : mainText;
  drawVN(m, 160, 62 + (3 - sc) * 8, sc, C_TEXT, 1);

  if (sub.length()) drawVN(clip(sub, 304), 160, 132, 1, C_DIM, 1);

  if (showCount) {
    tft.fillRoundRect(60, 172, 200, 58, 10, C_CARD);
    drawVN("Có mặt", 160, 174, 1, C_DIM, 1);
    String cnt = String(present) + "/" + String(total);
    tft.setTextSize(4);
    tft.setTextColor(accent);
    tft.setCursor(160 - (int)cnt.length() * 12, 194);
    tft.print(cnt);
  }
  showingResult = true;
  resultAt = millis();
}

void splash(const String& line) {
  tft.fillScreen(C_BG);
  drawVN("ĐIỂM DANH RFID", 160, 80, 2, C_TEXT, 1);
  drawVN(line, 160, 140, 1, C_DIM, 1);
}

// =====================================================================
//  WIFI
// =====================================================================
bool    apFound   = false;
int     apChannel = 0;
uint8_t apBssid[6];

void onWiFiEvent(WiFiEvent_t event, WiFiEventInfo_t info) {
  if (event == ARDUINO_EVENT_WIFI_STA_DISCONNECTED)
    Serial.printf("WiFi that bai, ma ly do: %d\n", info.wifi_sta_disconnected.reason);
  else if (event == ARDUINO_EVENT_WIFI_STA_GOT_IP)
    Serial.println("Da co IP: " + WiFi.localIP().toString());
}

void scanForSSID() {
  Serial.println("Dang quet WiFi...");
  int n = WiFi.scanNetworks();
  apFound = false;
  int bestRssi = -1000;
  for (int i = 0; i < n; i++) {
    if (WiFi.SSID(i) == WIFI_SSID) {
      Serial.printf("Thay '%s': RSSI %d dBm, kenh %d, bao mat %d\n",
                    WIFI_SSID, WiFi.RSSI(i), WiFi.channel(i), (int)WiFi.encryptionType(i));
      if (WiFi.RSSI(i) > bestRssi) {
        bestRssi = WiFi.RSSI(i);
        apChannel = WiFi.channel(i);
        memcpy(apBssid, WiFi.BSSID(i), 6);
        apFound = true;
      }
    }
  }
  if (!apFound) Serial.printf("KHONG thay '%s' (thay %d mang khac)\n", WIFI_SSID, n);
  WiFi.scanDelete();
}

void beginWiFi() {
  if (apFound) WiFi.begin(WIFI_SSID, WIFI_PASS, apChannel, apBssid);
  else         WiFi.begin(WIFI_SSID, WIFI_PASS);
}

void connectWiFi() {
  WiFi.onEvent(onWiFiEvent);
  WiFi.persistent(false);
  WiFi.mode(WIFI_OFF);
  delay(300);
  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);
  WiFi.setAutoReconnect(false);   // loop() tự lo việc nối lại

  scanForSSID();

  for (int attempt = 1; attempt <= 5 && WiFi.status() != WL_CONNECTED; attempt++) {
    Serial.printf("Ket noi WiFi lan %d...\n", attempt);
    beginWiFi();
    unsigned long t0 = millis();
    while (WiFi.status() != WL_CONNECTED && millis() - t0 < 12000) delay(300);
    if (WiFi.status() != WL_CONNECTED) { WiFi.disconnect(); delay(500); }
  }
}

// =====================================================================
//  SUPABASE (gọi hàm RPC, giữ kết nối HTTPS để các lần quét sau nhanh hơn)
// =====================================================================
WiFiClientSecure secureClient;
HTTPClient http;

int postRpc(const char* fn, const String& body, JsonDocument& doc, int tries, int timeoutMs = 8000) {
  int code = -1;
  for (int a = 1; a <= tries; a++) {
    if (WiFi.status() != WL_CONNECTED) return -1;
    if (!http.begin(secureClient, String(SB_BASE) + "/rpc/" + fn)) continue;
    http.setConnectTimeout(timeoutMs);
    http.setTimeout(timeoutMs);
    http.addHeader("apikey", SB_KEY);
    http.addHeader("Authorization", String("Bearer ") + SB_KEY);
    http.addHeader("Content-Type", "application/json");
    code = http.POST(body);
    if (code == 200) {
      String payload = http.getString();
      http.end();
      doc.clear();
      if (!deserializeJson(doc, payload)) return 200;
      Serial.println("JSON loi: " + payload);
      return -2;
    }
    Serial.printf("%s HTTP %d (%s) | RSSI %d dBm | lan %d\n",
                  fn, code, HTTPClient::errorToString(code).c_str(), WiFi.RSSI(), a);
    if (code > 0) Serial.println(http.getString());
    http.end();
    secureClient.stop();          // bỏ kết nối cũ, lần sau bắt tay lại
  }
  return code;
}

// Lấy sĩ số + danh sách quét gần nhất từ JSON trả về
// Trả về true nếu dữ liệu khác lần trước (để biết có cần vẽ lại màn hình)
String lastSig = "";

bool applyStatus(JsonDocument& doc) {
  present = doc["present"] | 0;
  total   = doc["total"]   | 0;
  recN = 0;
  JsonArray arr = doc["recent"].as<JsonArray>();
  for (JsonObject o : arr) {
    if (recN >= 4) break;
    rec[recN].n = String((const char*)(o["n"] | ""));
    rec[recN].d = String((const char*)(o["d"] | ""));
    rec[recN].t = String((const char*)(o["t"] | ""));
    recN++;
  }
  String sig = String(present) + "/" + String(total);
  for (int i = 0; i < recN; i++) sig += "|" + rec[i].n + rec[i].d + rec[i].t;
  bool changed = (sig != lastSig);
  lastSig = sig;
  return changed;
}

// -1 = lỗi mạng, 0 = không có gì thay đổi, 1 = có thay đổi
int fetchStatus() {
  JsonDocument doc;
  String body = String("{\"p_class\":\"") + CLASS_NAME + "\"}";
  if (postRpc("class_status", body, doc, 1, 6000) != 200) return -1;
  return applyStatus(doc) ? 1 : 0;
}

// =====================================================================
//  RFID
// =====================================================================
String readUID() {
  String s;
  for (byte i = 0; i < rfid.uid.size; i++) {
    if (rfid.uid.uidByte[i] < 0x10) s += "0";
    s += String(rfid.uid.uidByte[i], HEX);
  }
  s.toUpperCase();
  return s;
}

void handleCard(const String& uid) {
  if (WiFi.status() != WL_CONNECTED) {
    drawResult("MẤT WIFI", "Chưa gửi được", "UID: " + uid, C_ERR, false);
    return;
  }

  tft.fillRect(0, 212, 320, 28, C_HEAD);
  drawVN("Đang xử lý...", 160, 216, 1, C_TEXT, 1);

  JsonDocument doc;
  String body = String("{\"p_uid\":\"") + uid + "\",\"p_class\":\"" + CLASS_NAME +
                "\",\"p_device\":\"" + DEVICE_ID + "\"}";
  int code = postRpc("scan_card", body, doc, 2);

  if (code != 200) {
    drawResult("LỖI KẾT NỐI", "Hãy quét lại thẻ", "UID: " + uid, C_ERR, false);
    return;
  }

  bool known = doc["known"] | false;
  applyStatus(doc);

  if (known) {
    String name = String((const char*)(doc["name"]  | ""));
    String cls  = String((const char*)(doc["class"] | ""));
    bool in  = String((const char*)(doc["dir"] | "in")) == "in";
    bool dup = doc["dup"] | false;
    String sub = String("Lớp ") + cls;
    String hm = nowHM();
    if (hm != "--:--") sub += String("  ·  ") + hm;
    if (dup) sub += "  (quét lặp)";
    drawResult(in ? "ĐÃ VÀO LỚP" : "ĐÃ RA VỀ", name, sub, in ? C_OK : C_OUT, true);
  } else {
    drawResult("THẺ CHƯA ĐĂNG KÝ", uid, "Mở web để gán tên cho thẻ này", C_INFO, false);
  }
}

// =====================================================================
//  SETUP / LOOP
// =====================================================================
void setup() {
  Serial.begin(115200);

  tftSPI.begin(TFT_SCK, TFT_MISO, TFT_MOSI, TFT_CS);
  tft.begin();
  tft.setRotation(1);                 // ngang 320x240

  u8g2.begin(canvas);
  u8g2.setFontMode(1);                // nền trong suốt
  u8g2.setFontDirection(0);
  u8g2.setForegroundColor(1);

  splash("Đang khởi động...");

  SPI.begin(RC_SCK, RC_MISO, RC_MOSI, RC_SS);
  rfid.PCD_Init();
  byte ver = rfid.PCD_ReadRegister(MFRC522::VersionReg);
  Serial.printf("RC522 version: 0x%02X\n", ver);
  if (ver == 0x00 || ver == 0xFF) {
    Serial.println("KHONG THAY RC522: kiem tra day va nguon 3.3V");
    splash("Không thấy đầu đọc RC522!");
    delay(2500);
  }

  splash("Đang kết nối WiFi...");
  connectWiFi();
  secureClient.setInsecure();         // demo; production nên nạp root CA
  http.setReuse(true);
  configTime(7 * 3600, 0, "pool.ntp.org", "time.google.com");   // giờ Việt Nam

  if (WiFi.status() == WL_CONNECTED) {
    splash("Đang tải sĩ số lớp...");
    fetchStatus();
  }
  drawDashboard();
}

void loop() {
  // --- Giữ WiFi: mất kết nối thì thử nối lại mỗi 20 giây ---
  static unsigned long lastWifiTry = 0;
  static bool lastWifiOk = true;
  bool wifiOk = (WiFi.status() == WL_CONNECTED);
  if (!wifiOk && millis() - lastWifiTry > 20000) {
    lastWifiTry = millis();
    Serial.println("Mat WiFi, thu noi lai...");
    WiFi.disconnect();
    beginWiFi();
  }
  if (wifiOk != lastWifiOk) {
    lastWifiOk = wifiOk;
    if (!showingResult) drawHeader();
  }

  // --- Hết thời gian hiện kết quả -> về màn hình chính ---
  if (showingResult && millis() - resultAt > 4000) drawDashboard();

  // --- Cập nhật đồng hồ / vạch sóng WiFi ---
  static unsigned long lastHdr = 0;
  static String lastHM = "";
  static int lastBars = -1;
  if (!showingResult && millis() - lastHdr > 5000) {
    lastHdr = millis();
    String hm = nowHM();
    int bars = wifiBars();
    if (hm != lastHM || bars != lastBars) { lastHM = hm; lastBars = bars; drawHeader(); }
  }

  // --- Đồng bộ sĩ số từ Supabase mỗi POLL_MS (thấy ngay khi reset/xóa trên web) ---
  // Nếu mạng lỗi thì giãn dần khoảng cách thử lại (tối đa 60 giây) để khỏi treo vòng lặp.
  static unsigned long lastRefresh = 0;
  static unsigned long pollGap = POLL_MS;
  if (!showingResult && wifiOk && millis() - lastRefresh > pollGap) {
    lastRefresh = millis();
    int r = fetchStatus();
    if (r < 0) {
      pollGap = min(pollGap * 2, 60000UL);
    } else {
      pollGap = POLL_MS;
      if (r == 1) drawDashboard();          // chỉ vẽ lại khi dữ liệu thật sự đổi
    }
  }

  // --- Quét thẻ ---
  if (!rfid.PICC_IsNewCardPresent() || !rfid.PICC_ReadCardSerial()) return;

  String uid = readUID();
  rfid.PICC_HaltA();
  rfid.PCD_StopCrypto1();
  Serial.println("UID: " + uid);

  handleCard(uid);
  lastRefresh = millis();
  pollGap = POLL_MS;
}
