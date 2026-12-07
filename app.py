"""
PTZ Camera + theo dõi chỗ ngồi bằng YOLO26

Cài thêm:   pip install -U ultralytics
Chạy:       python app.py
Lần đầu chạy, ultralytics tự tải trọng số yolo26n.pt.

Biến môi trường:
  CAM1_PASS, CAM2_PASS   mật khẩu 2 camera (BẮT BUỘC đặt — không còn ghi cứng trong code)
  SEAT_API_KEY           khoá cho API công khai /api/public/seats (nhập trùng vào ô "Khoá API"
                         ở tab Hệ thống trên web Vercel). Bỏ trống = không kiểm tra khoá.
  CORS_ORIGINS           domain web được phép gọi API công khai, cách nhau bằng dấu phẩy
                         (mặc định: https://diemdanhasanhv1.vercel.app)
  WEB_USERNAME, WEB_PASSWORD, FLASK_SECRET_KEY   đăng nhập giao diện điều khiển

Tuỳ chọn cho YOLO (không đặt thì dùng mặc định):
  YOLO_MODEL   yolo26n.pt | yolo26s.pt | yolo26m.pt ...   (có GPU thì nên dùng s/m)
  YOLO_IMGSZ   960        (tăng lên nếu hay sót người ở xa; giảm xuống nếu máy yếu)
  YOLO_CONF    0.30
  YOLO_DEVICE  cpu | 0   (0 = GPU đầu tiên; bỏ trống = tự chọn)

Đánh giá độ chính xác nhận diện người:
  Trang /eval (nút "📊 Đánh giá YOLO"): chấm theo ghế, đếm người, độ trễ, và theo khung người (IoU)
  Dữ liệu lưu trong thư mục eval/  (detect_log.csv, ground_truth.csv, samples/)
  python app.py --eval-boxes [--iou 0.5]   in kết quả chấm theo khung rồi thoát (không mở camera)
"""
import os
import csv
import json
import math
import hmac
import time
import threading
import queue
import socket
import random
from collections import deque
from datetime import datetime, timedelta
from functools import wraps
from urllib.parse import quote, urlparse, urlunparse

# Phải set trước khi tạo VideoCapture đầu tiên
# Chỉ dùng TCP. Các tuỳ chọn "tắt hết buffer" (max_delay=0, framedrop...) làm
# luồng dễ vỡ hình/đứt khi Wi-Fi yếu hoặc chạy 2 camera, nên đã bỏ.
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|fflags;nobuffer"

import cv2
import numpy as np
from flask import (
    Flask, Response, request, jsonify, send_from_directory,
    session, redirect, url_for, abort
)
from onvif import ONVIFCamera
from zeep.transports import Transport

# ==========================
# CONFIG
# ==========================
# Mỗi camera: id (dùng trong URL), tên hiển thị, IP, user, password.
# Nếu RTSP/ONVIF của camera dùng port/đường dẫn khác thì sửa rtsp_port, rtsp_path, onvif_port.
# Mật khẩu lấy từ biến môi trường CAM1_PASS / CAM2_PASS (không ghi cứng vào code).
CAMERAS_CONFIG = [
    {
        "id": "cam1", "name": "Camera 1",
        "ip": "192.168.0.51", "user": "admin",
        "password": os.environ.get("CAM1_PASS", ""),
        # /live/ch00_1 = luồng phụ (nhẹ), /live/ch00_0 = luồng chính (nét hơn, nặng hơn)
        "rtsp_port": 554, "rtsp_path": "/live/ch00_1", "onvif_port": 8899,
    },
    {
        "id": "cam2", "name": "Camera 2",
        "ip": "192.168.0.52", "user": "admin",
        "password": os.environ.get("CAM2_PASS", ""),
        "rtsp_port": 554, "rtsp_path": "/live/ch00_1", "onvif_port": 8899,
    },
]

for _cfg in CAMERAS_CONFIG:
    if not _cfg["password"]:
        print(f"[config] ⚠ Chưa đặt mật khẩu cho {_cfg['id']} — "
              f"hãy đặt biến môi trường {_cfg['id'].upper()}_PASS rồi chạy lại")

SPEED       = 0.5
TARGET_FPS  = 20
JPEG_Q      = 72
RESIZE_TO   = (960, 540)

MAX_ZOOM    = 4.0
ZOOM_STEP   = 0.2

BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
SNAPSHOT_DIR = os.path.join(BASE_DIR, "snapshots")
RECORD_DIR   = os.path.join(BASE_DIR, "recordings")
os.makedirs(SNAPSHOT_DIR, exist_ok=True)
os.makedirs(RECORD_DIR,   exist_ok=True)

WEB_USERNAME = os.environ.get("WEB_USERNAME", "admin")
WEB_PASSWORD = os.environ.get("WEB_PASSWORD", "changeme123")

# ---------- API CÔNG KHAI cho web điểm danh (Vercel) ----------
SEAT_API_KEY = os.environ.get("SEAT_API_KEY", "")
ALLOWED_ORIGINS = {
    o.strip() for o in os.environ.get(
        "CORS_ORIGINS", "https://diemdanhasanhv1.vercel.app").split(",") if o.strip()
}

_ENCODE_PARAMS  = [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_Q]
_FRAME_INTERVAL = 1.0 / TARGET_FPS

# ---------- ỔN ĐỊNH KẾT NỐI CAMERA ----------
RTSP_OPEN_TIMEOUT_MS = 6000    # mở RTSP quá 6s không được thì bỏ
RTSP_READ_TIMEOUT_MS = 6000    # đứng hình quá 6s thì coi là mất luồng
RECONNECT_MIN_S      = 2.0     # chờ tối thiểu trước khi nối lại (để camera nhả phiên RTSP cũ)
RECONNECT_MAX_S      = 30.0    # chờ tối đa khi camera liên tục không lên
STABLE_AFTER_S       = 15.0    # luồng sống ≥ 15s mới coi là "ổn định" và reset thời gian chờ
ONVIF_TIMEOUT_S      = 6       # timeout cho mọi lệnh ONVIF (trước đây là vô hạn)


def _tcp_reachable(host, port, timeout=2.0):
    """Kiểm tra nhanh camera có mở cổng không — rẻ hơn nhiều so với để ffmpeg treo 8s."""
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False

# ---------- YOLO / CHỖ NGỒI ----------
YOLO_MODEL   = os.environ.get("YOLO_MODEL", "yolo26n.pt")
YOLO_IMGSZ   = int(os.environ.get("YOLO_IMGSZ", "960"))
YOLO_CONF    = float(os.environ.get("YOLO_CONF", "0.30"))
YOLO_DEVICE  = os.environ.get("YOLO_DEVICE") or None
YOLO_THREADS = int(os.environ.get("YOLO_THREADS", max(1, (os.cpu_count() or 4) // 2)))

DETECT_PAUSE    = 0.4    # nghỉ tối thiểu (giây) giữa 2 lần quét; mỗi lần quét 1 camera, lần lượt
SIT_CONFIRM_S   = 3.0    # có người ở vị trí liên tục ≥ 3s mới tính là "đã ngồi" (tránh người đi ngang)
LEAVE_CONFIRM_S = 8.0    # mất người ≥ 8s mới tính là "rời chỗ" (tránh YOLO nháy mất 1-2 khung)
MISS_GRACE_S    = 1.5    # đang chờ xác nhận mà mất người < 1.5s thì không reset bộ đếm
SEAT_RADIUS     = 0.11   # bán kính vùng ghế, tính theo chiều rộng khung hình (0.11 ≈ 11% bề ngang)

SEATS_FILE  = os.path.join(BASE_DIR, "seats.json")        # vị trí ghế (sửa tay hoặc chỉnh trên web)
EVENTS_FILE = os.path.join(BASE_DIR, "seat_events.csv")   # nhật ký ngồi/rời chỗ (mở bằng Excel được)

# ---------- ĐẾM NGƯỜI (đếm mọi người YOLO thấy, KHÔNG cần ngồi đúng ghế) ----------
# Vẫn đếm khi camera bị xoay (chỉ phần chỗ ngồi tạm dừng). Camera mất kết nối → không đếm.
COUNT_SMOOTH_N    = 5      # lấy trung vị 5 lần quét gần nhất (~4s) để số không nhảy theo từng khung
COUNT_LOG_FILE    = os.path.join(BASE_DIR, "people_count.csv")   # số người theo thời gian (mở bằng Excel)
COUNT_LOG_EVERY_S = int(os.environ.get("COUNT_LOG_EVERY_S", "60"))  # mỗi 60s ghi 1 dòng; 0 = tắt

# ---------- ĐÁNH GIÁ ĐỘ CHÍNH XÁC NHẬN DIỆN NGƯỜI ----------
# Trang /eval: chụp 1 khung → bạn đánh dấu ghế nào THỰC TẾ có người + đếm số người thật
# → so với kết quả YOLO của đúng khung đó → tính Precision / Recall / F1.
EVAL_DIR        = os.path.join(BASE_DIR, "eval")
DETECT_LOG_FILE = os.path.join(EVAL_DIR, "detect_log.csv")    # mỗi lần quét: thời gian suy luận, số người, confidence
TRUTH_LOG_FILE  = os.path.join(EVAL_DIR, "ground_truth.csv")  # mỗi lần bạn ghi nhận thực tế trên trang /eval
SAMPLE_IMG_DIR  = os.path.join(EVAL_DIR, "samples", "images") # ảnh gốc của các lần đánh giá
SAMPLE_PRED_DIR = os.path.join(EVAL_DIR, "samples", "pred")   # khung YOLO dự đoán (định dạng YOLO + conf)
SAMPLE_LBL_DIR  = os.path.join(EVAL_DIR, "samples", "labels") # BẠN tự vẽ nhãn vào đây (CVAT/labelImg) để chấm theo khung
for _d in (SAMPLE_IMG_DIR, SAMPLE_PRED_DIR, SAMPLE_LBL_DIR):
    os.makedirs(_d, exist_ok=True)

DETECT_LOG_HEADER = ["Thời gian", "Camera", "Suy luận (ms)", "Tuổi khung (ms)",
                     "Số người", "Conf TB", "Conf thấp nhất", "Ghế có người (tức thời)"]
TRUTH_LOG_HEADER  = ["Thời gian", "Mã lần", "Camera", "Ghế", "Tên", "Thực tế",
                     "YOLO tức thời", "Đã xác nhận (3s)", "Số người thực tế", "Số người YOLO"]


def _append_csv(path, header, rows):
    try:
        new = not os.path.exists(path)
        with open(path, "a", newline="", encoding="utf-8-sig") as f:
            wr = csv.writer(f)
            if new:
                wr.writerow(header)
            wr.writerows(rows)
    except Exception as e:
        print(f"[eval] Không ghi được {path}: {e}")


def _prf(pairs):
    """pairs = [(thực tế, dự đoán)] dạng bool → TP/FP/FN/TN + các chỉ số."""
    tp = sum(1 for t, p in pairs if t and p)
    fp = sum(1 for t, p in pairs if not t and p)
    fn = sum(1 for t, p in pairs if t and not p)
    tn = sum(1 for t, p in pairs if not t and not p)
    pr = tp / (tp + fp) if tp + fp else None
    rc = tp / (tp + fn) if tp + fn else None
    f1 = 2 * pr * rc / (pr + rc) if pr and rc else None
    acc = (tp + tn) / len(pairs) if pairs else None
    r = lambda v: None if v is None else round(v, 4)
    return {"n": len(pairs), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": r(pr), "recall": r(rc), "f1": r(f1), "accuracy": r(acc)}


# ---------- CHẤM THEO TỪNG KHUNG NGƯỜI (IoU) ----------
# Cần nhãn thật do bạn vẽ: eval/samples/labels/<tên ảnh>.txt, định dạng YOLO "0 cx cy w h" (0-1).
# Vẽ bằng CVAT / Label Studio / labelImg trên ảnh trong eval/samples/images, xuất "YOLO format".
# Ảnh không có người → tạo file .txt rỗng.
# Xem kết quả: trang /eval (bảng "Theo khung người"), hoặc chạy:  python app.py --eval-boxes [--iou 0.5]
def _read_yolo_boxes(path, with_conf):
    out = []
    if not os.path.exists(path):
        return out
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) < 5 or p[0] != "0":           # chỉ lớp 0 = person
                continue
            cx, cy, w, h = map(float, p[1:5])
            box = [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]
            if with_conf:
                box.append(float(p[5]) if len(p) > 5 else 1.0)
            out.append(box)
    return out


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def evaluate_boxes(iou_thr=0.5):
    """So khung YOLO (samples/pred) với nhãn thật (samples/labels) → P/R/F1/AP + quét ngưỡng conf."""
    names = sorted(f[:-4] for f in os.listdir(SAMPLE_LBL_DIR) if f.endswith(".txt"))
    if not names:
        return None
    dets, n_gt, per_img = [], 0, []
    for n in names:
        gts = _read_yolo_boxes(os.path.join(SAMPLE_LBL_DIR, n + ".txt"), False)
        preds = _read_yolo_boxes(os.path.join(SAMPLE_PRED_DIR, n + ".txt"), True)
        used, img_tp = set(), 0
        for p in sorted(preds, key=lambda b: -b[4]):          # ghép tham lam theo conf giảm dần
            best, bj = 0.0, -1
            for j, g in enumerate(gts):
                if j not in used:
                    v = _iou(p, g)
                    if v > best:
                        best, bj = v, j
            ok = best >= iou_thr
            if ok:
                used.add(bj)
                img_tp += 1
            dets.append((p[4], ok))
        n_gt += len(gts)
        per_img.append({"image": n, "gt": len(gts), "pred": len(preds), "tp": img_tp,
                        "fp": len(preds) - img_tp, "fn": len(gts) - img_tp})

    tp = sum(ok for _, ok in dets)
    fp, fn = len(dets) - tp, n_gt - tp
    pr = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / n_gt if n_gt else 0.0
    f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0

    # AP nội suy mọi điểm (kiểu VOC/COCO). Chỉ có các khung conf ≥ YOLO_CONF nên AP có thể thấp hơn chuẩn.
    det = sorted(dets, key=lambda x: -x[0])
    ctp = np.cumsum([ok for _, ok in det]) if det else np.zeros(0)
    cfp = np.cumsum([not ok for _, ok in det]) if det else np.zeros(0)
    mrec = np.concatenate([[0], ctp / max(n_gt, 1), [1]])
    mpre = np.concatenate([[1], ctp / np.maximum(ctp + cfp, 1), [0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))

    sweep = []
    for t in np.arange(0.25, 0.81, 0.05):
        sel = [ok for c, ok in dets if c >= t]
        t_tp = sum(sel)
        p = t_tp / len(sel) if sel else 0.0
        r = t_tp / n_gt if n_gt else 0.0
        sweep.append({"conf": round(float(t), 2), "precision": round(p, 4), "recall": round(r, 4),
                      "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0})
    return {"iou": iou_thr, "images": len(names), "gt": n_gt, "pred": len(dets),
            "tp": tp, "fp": fp, "fn": fn, "precision": round(pr, 4), "recall": round(rc, 4),
            "f1": round(f1, 4), "ap": round(ap, 4), "sweep": sweep, "per_image": per_img}


def _eval_boxes_cli():
    """python app.py --eval-boxes [--iou 0.5] — in kết quả rồi thoát, KHÔNG mở camera."""
    import sys
    thr = 0.5
    if "--iou" in sys.argv:
        thr = float(sys.argv[sys.argv.index("--iou") + 1])
    r = evaluate_boxes(thr)
    if r is None:
        print(f"Chưa có nhãn nào trong {SAMPLE_LBL_DIR}. Hãy vẽ nhãn cho ảnh trong {SAMPLE_IMG_DIR} trước.")
        sys.exit(0)
    print(f"Số ảnh: {r['images']}   Người thật: {r['gt']}   YOLO dự đoán: {r['pred']}   IoU ≥ {thr}")
    print(f"TP={r['tp']}  FP={r['fp']}  FN={r['fn']}")
    print(f"Precision = {r['precision']:.2%}   Recall = {r['recall']:.2%}   "
          f"F1 = {r['f1']:.2%}   AP@{thr:.2f} = {r['ap']:.2%}")
    print("(AP chỉ tính trên các khung có conf ≥ YOLO_CONF lúc chạy, nên có thể thấp hơn AP chuẩn.)\n")
    print(f"{'conf':>6} {'P':>8} {'R':>8} {'F1':>8}")
    for s in r["sweep"]:
        print(f"{s['conf']:6.2f} {s['precision']:8.2%} {s['recall']:8.2%} {s['f1']:8.2%}")
    out = os.path.join(EVAL_DIR, "box_eval_per_image.csv")
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["Ảnh", "Người thật", "YOLO", "TP", "FP", "FN"])
        w.writerows([[x["image"], x["gt"], x["pred"], x["tp"], x["fp"], x["fn"]] for x in r["per_image"]])
    print(f"\nChi tiết từng ảnh: {out}")
    sys.exit(0)

# Sơ đồ lớp, thứ tự đúng như sơ đồ: mỗi dãy = [hàng 1 trái, hàng 1 phải, hàng 2 trái, hàng 2 phải]
# x, y = vị trí ghế trên khung hình camera (0-1, gốc ở góc trên-trái, lấy theo ảnh bạn đã ghi tên).
# Camera 1 nhìn thấy Dãy 1 + 2, Camera 2 nhìn thấy Dãy 3 + 4.
# Đây chỉ là giá trị ban đầu — dùng nút "🎯 Chỉnh vị trí ghế" trên web để kéo cho khớp chính xác.
DEFAULT_SEATS = [
    # ---- Camera 1 ----
    {"day": 1, "name": "Bá Phong",    "cam": "cam1", "x": 0.90, "y": 0.58},
    {"day": 1, "name": "Huy Hoàng",   "cam": "cam1", "x": 0.70, "y": 0.72},
    {"day": 1, "name": "Quốc Huy",    "cam": "cam1", "x": 0.87, "y": 0.14},
    {"day": 1, "name": "Thuỷ Tiên",   "cam": "cam1", "x": 0.66, "y": 0.25},
    {"day": 2, "name": "Hoài Thương", "cam": "cam1", "x": 0.39, "y": 0.90},
    {"day": 2, "name": "Sỹ Tài",      "cam": "cam1", "x": 0.20, "y": 0.90},
    {"day": 2, "name": "Siu Mai",     "cam": "cam1", "x": 0.37, "y": 0.52},
    {"day": 2, "name": "Trinh",       "cam": "cam1", "x": 0.22, "y": 0.58},
    # ---- Camera 2 ----
    {"day": 3, "name": "Hà Trâm",     "cam": "cam2", "x": 0.90, "y": 0.90},
    {"day": 3, "name": "Hải Quân",    "cam": "cam2", "x": 0.73, "y": 0.82},
    {"day": 3, "name": "Bảo An",      "cam": "cam2", "x": 0.90, "y": 0.56},
    {"day": 3, "name": "Thanh Vân",   "cam": "cam2", "x": 0.73, "y": 0.43},
    {"day": 4, "name": "Ksor Khin",   "cam": "cam2", "x": 0.48, "y": 0.56},
    {"day": 4, "name": "Thuỳ Dương",  "cam": "cam2", "x": 0.26, "y": 0.37},
    {"day": 4, "name": "Hưng",        "cam": "cam2", "x": 0.51, "y": 0.19},
    {"day": 4, "name": "Hà",          "cam": "cam2", "x": 0.33, "y": 0.10},
]


# ==========================
# CAMERA CLASS — mỗi camera có state, thread, PTZ riêng
# ==========================
class Camera:
    """
    3 luồng chạy độc lập cho mỗi camera:
      - reader  : CHỈ đọc khung từ RTSP (không làm gì nặng) → socket luôn được rút cạn, ít rớt.
      - process : zoom/resize/JPEG/ghi hình/phát ra web theo TARGET_FPS, lấy khung mới nhất.
      - onvif   : giữ kết nối PTZ, tự nối lại khi camera khởi động lại / mạng chập chờn.
    """

    def __init__(self, cfg):
        self.id   = cfg["id"]
        self.name = cfg["name"]
        self.ip   = cfg["ip"]
        self.user = cfg["user"]
        self.pwd  = cfg["password"]
        self.onvif_port = cfg.get("onvif_port", 8899)
        self.rtsp_port  = cfg.get("rtsp_port", 554)
        # 0 = luồng chính (720p, nặng), 1 = luồng phụ (360p, nhẹ — nên dùng khi chạy 2 camera qua Wi-Fi)
        self.stream_index = cfg.get("stream_index", 1)
        # Nếu chưa khai báo rtsp_path thì chờ ONVIF báo đường dẫn đúng rồi mới kết nối video
        self.uri_ready = bool(cfg.get("rtsp_path"))
        self._born = time.monotonic()
        self._uri_fetched = False
        # quote() để ký tự đặc biệt trong password không làm hỏng URL
        self.rtsp_url = (f"rtsp://{quote(self.user, safe='')}:{quote(self.pwd, safe='')}"
                         f"@{self.ip}:{self.rtsp_port}{cfg.get('rtsp_path', '')}")

        # video state
        self.state_lock = threading.Lock()
        self.connected = False
        self.last_frame_time = 0.0
        self.frame_timestamps = deque(maxlen=60)
        self.zoom_level = 1.0
        self.speed = SPEED
        self.recording = False
        self.video_writer = None

        # self.cap CHỈ được đụng bởi luồng reader. Nơi khác muốn nối lại thì gọi reconnect().
        self.cap = None
        self._reconnect_req = threading.Event()

        self.raw_lock = threading.Lock()
        self.raw_frame = None

        # Khung gốc (CHƯA zoom số) dành cho YOLO → toạ độ ghế luôn cố định dù người dùng zoom
        self.det_lock = threading.Lock()
        self.det_frame = None
        self.det_time = 0.0
        # Báo cho luồng process biết có khung mới
        self.frame_cond = threading.Condition()
        self.frame_seq = 0
        # True khi người dùng đã xoay PTZ → vị trí ghế có thể lệch, tạm dừng theo dõi
        self.view_moved = False

        self.clients_lock = threading.Lock()
        self.clients = []

        # PTZ state
        self.ptz_ok = False
        self.ptz_svc = None
        self.token = None
        self._ptz_err = 0
        self.ptz_lock = threading.Lock()
        self.ptz_vx = 0.0
        self.ptz_vy = 0.0
        self.ptz_event = threading.Event()

    def start(self):
        threading.Thread(target=self._onvif_loop,   daemon=True, name=f"{self.id}-onvif").start()
        threading.Thread(target=self._ptz_worker,   daemon=True, name=f"{self.id}-ptz").start()
        threading.Thread(target=self._camera_loop,  daemon=True, name=f"{self.id}-cam").start()
        threading.Thread(target=self._process_loop, daemon=True, name=f"{self.id}-proc").start()

    # ---------- ONVIF ----------
    def _make_onvif(self):
        try:
            tr = Transport(timeout=ONVIF_TIMEOUT_S, operation_timeout=ONVIF_TIMEOUT_S)
            return ONVIFCamera(self.ip, self.onvif_port, self.user, self.pwd, transport=tr)
        except TypeError:
            # bản onvif-zeep cũ không có tham số transport
            return ONVIFCamera(self.ip, self.onvif_port, self.user, self.pwd)

    def _onvif_loop(self):
        """Chạy mãi: mất PTZ (ptz_ok=False) thì tự nối lại, không bỏ cuộc sau lần đầu."""
        warned = False
        while True:
            if self.ptz_ok:
                time.sleep(3)
                continue
            if not _tcp_reachable(self.ip, self.onvif_port):
                if not warned:
                    print(f"[{self.id}] ONVIF {self.ip}:{self.onvif_port} không phản hồi — "
                          f"kiểm tra nguồn/Wi-Fi/IP camera. Sẽ tự thử lại…")
                    warned = True
                time.sleep(10)
                continue
            try:
                cam = self._make_onvif()
                media = cam.create_media_service()
                ptz = cam.create_ptz_service()
                profiles = media.GetProfiles()
                self.ptz_svc = ptz
                self.token = profiles[0].token
                self._ptz_err = 0
                self.ptz_ok = True
                warned = False
                print(f"[{self.id}] ONVIF PTZ connected")
                if not self._uri_fetched:
                    self._fetch_stream_uri(media, profiles)
                    self._uri_fetched = True
            except Exception as e:
                print(f"[{self.id}] ONVIF không kết nối được: {type(e).__name__}: "
                      f"{str(e)[:150]} — thử lại sau 10s")
                time.sleep(10)

    def _fetch_stream_uri(self, media, profiles):
        """Hỏi camera đường dẫn RTSP đúng qua ONVIF rồi dùng nó."""
        try:
            for i, p in enumerate(profiles):
                try:
                    r = media.GetStreamUri({
                        "StreamSetup": {"Stream": "RTP-Unicast",
                                        "Transport": {"Protocol": "RTSP"}},
                        "ProfileToken": p.token,
                    })
                    print(f"[{self.id}] profile {i} ({p.token}): {r.Uri}")
                    if i == min(self.stream_index, len(profiles) - 1):
                        u = urlparse(r.Uri)
                        # Dùng IP thật của camera (một số máy trả 127.0.0.1) + gắn user/pass
                        netloc = f"{quote(self.user, safe='')}:{quote(self.pwd, safe='')}@{self.ip}"
                        if u.port:
                            netloc += f":{u.port}"
                        self.rtsp_url = urlunparse((u.scheme, netloc, u.path, u.params, u.query, u.fragment))
                        self.uri_ready = True
                        print(f"[{self.id}] Dùng RTSP từ ONVIF (profile {i})")
                except Exception as e:
                    print(f"[{self.id}] GetStreamUri profile {i} lỗi: {e}")
        except Exception as e:
            print(f"[{self.id}] Không lấy được stream URI: {e}")

    def _ptz_failed(self, what, e):
        print(f"[{self.id}] PTZ {what} error: {e}")
        self._ptz_err += 1
        if self._ptz_err >= 3 and self.ptz_ok:
            print(f"[{self.id}] PTZ lỗi liên tiếp — nối lại ONVIF")
            self.ptz_ok = False          # _onvif_loop sẽ tự dựng lại kết nối

    def _ptz_worker(self):
        sent_vx = sent_vy = 0.0
        IDLE_TIMEOUT = 0.3
        last_nonzero_t = 0.0
        while True:
            self.ptz_event.wait(timeout=IDLE_TIMEOUT)
            self.ptz_event.clear()
            if not self.ptz_ok:
                continue
            with self.ptz_lock:
                vx, vy = self.ptz_vx, self.ptz_vy
            now = time.monotonic()
            if vx != 0.0 or vy != 0.0:
                last_nonzero_t = now
            idle = (now - last_nonzero_t) >= IDLE_TIMEOUT
            if (vx, vy) == (sent_vx, sent_vy):
                continue
            if idle and vx == 0.0 and vy == 0.0:
                if sent_vx != 0.0 or sent_vy != 0.0:
                    try:
                        self.ptz_svc.Stop({"ProfileToken": self.token})
                        self._ptz_err = 0
                    except Exception as e:
                        self._ptz_failed("Stop", e)
                    sent_vx = sent_vy = 0.0
                continue
            try:
                req = self.ptz_svc.create_type("ContinuousMove")
                req.ProfileToken = self.token
                req.Velocity = {"PanTilt": {"x": vx, "y": vy}}
                self.ptz_svc.ContinuousMove(req)
                self._ptz_err = 0
                sent_vx, sent_vy = vx, vy
            except Exception as e:
                self._ptz_failed("Move", e)

    def ptz_set(self, vx, vy):
        if vx != 0.0 or vy != 0.0:
            self.view_moved = True      # góc nhìn đổi → ghế đã định nghĩa không còn đúng chỗ
        with self.ptz_lock:
            self.ptz_vx, self.ptz_vy = vx, vy
        self.ptz_event.set()

    # ---------- VIDEO ----------
    def _broadcast(self, jpeg: bytes):
        with self.clients_lock:
            dead = []
            for q in self.clients:
                if q.full():
                    try: q.get_nowait()
                    except queue.Empty: pass
                try:
                    q.put_nowait(jpeg)
                except queue.Full:
                    dead.append(q)
            for q in dead:
                self.clients.remove(q)

    @staticmethod
    def _apply_zoom(img, zoom):
        if zoom <= 1.0:
            return img
        h, w = img.shape[:2]
        nw = max(int(w / zoom), 10)
        nh = max(int(h / zoom), 10)
        x1 = (w - nw) // 2
        y1 = (h - nh) // 2
        return cv2.resize(img[y1:y1+nh, x1:x1+nw], (w, h))

    def _set_connected(self, value):
        with self.state_lock:
            self.connected = value

    def _drop_capture(self):
        c, self.cap = self.cap, None
        if c is not None:
            try:
                c.release()
            except Exception:
                pass

    def _sleep(self, seconds):
        """Ngủ có jitter, nhưng thức ngay nếu người dùng bấm 'Kết nối lại'."""
        return self._reconnect_req.wait(seconds * random.uniform(0.8, 1.25))

    def _camera_loop(self):
        """Luồng READER: chỉ mở/đọc/nối lại RTSP. Không làm việc nặng ở đây."""
        backoff = RECONNECT_MIN_S
        fails = 0
        up_since = None
        while True:
            if not self.uri_ready and time.monotonic() - self._born < 60:
                time.sleep(0.5)   # chờ ONVIF (tối đa 60s) trả đường dẫn RTSP
                continue

            if self._reconnect_req.is_set():          # người dùng bấm "Kết nối lại"
                self._reconnect_req.clear()
                self._drop_capture()
                self._set_connected(False)
                backoff, fails, up_since = RECONNECT_MIN_S, 0, None

            # ----- chưa có kết nối: mở mới -----
            if self.cap is None:
                self._set_connected(False)
                if not _tcp_reachable(self.ip, self.rtsp_port):
                    print(f"[{self.id}] {self.ip}:{self.rtsp_port} không phản hồi "
                          f"(mất nguồn/Wi-Fi?) — thử lại sau ~{backoff:.0f}s")
                    self._sleep(backoff)
                    backoff = min(backoff * 2, RECONNECT_MAX_S)
                    continue
                print(f"[{self.id}] Connecting RTSP {self.ip}…")
                c = cv2.VideoCapture(
                    self.rtsp_url, cv2.CAP_FFMPEG,
                    [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, RTSP_OPEN_TIMEOUT_MS,
                     cv2.CAP_PROP_READ_TIMEOUT_MSEC, RTSP_READ_TIMEOUT_MS])
                if not c.isOpened():
                    c.release()
                    print(f"[{self.id}] Mở RTSP thất bại — thử lại sau ~{backoff:.0f}s")
                    self._sleep(backoff)
                    backoff = min(backoff * 2, RECONNECT_MAX_S)
                    continue
                self.cap = c
                fails = 0
                up_since = time.monotonic()
                print(f"[{self.id}] RTSP đã mở")
                continue

            # ----- đang kết nối: đọc khung -----
            t0 = time.monotonic()
            try:
                ok, img = self.cap.read()
            except Exception as e:
                print(f"[{self.id}] cap.read lỗi: {e}")
                ok, img = False, None
            dt = time.monotonic() - t0

            if not ok or img is None:
                fails += 1
                # đọc treo ≥ 2s (đứng hình) → nối lại ngay; lỗi lẻ tẻ nhanh thì cho phép tối đa 5 lần
                if dt > 2.0 or fails >= 5:
                    stable = up_since is not None and (time.monotonic() - up_since) >= STABLE_AFTER_S
                    backoff = RECONNECT_MIN_S if stable else min(backoff * 2, RECONNECT_MAX_S)
                    print(f"[{self.id}] Mất luồng – nối lại sau ~{backoff:.0f}s…")
                    self._drop_capture()
                    self._set_connected(False)
                    fails, up_since = 0, None
                    self._sleep(backoff)   # cho camera thời gian nhả phiên RTSP cũ
                continue
            fails = 0

            now = time.time()
            with self.det_lock:                       # khung gốc (chưa zoom) cho YOLO
                self.det_frame, self.det_time = img, now
            with self.state_lock:
                self.connected = True
                self.last_frame_time = now
                self.frame_timestamps.append(now)
            with self.frame_cond:                     # đánh thức luồng process
                self.frame_seq += 1
                self.frame_cond.notify_all()

    def _process_loop(self):
        """Luồng PROCESS: lấy khung mới nhất, zoom/resize/ghi hình/JPEG, tối đa TARGET_FPS."""
        last_seq = 0
        last_sent = 0.0
        while True:
            with self.frame_cond:
                self.frame_cond.wait_for(lambda: self.frame_seq != last_seq, timeout=1.0)
                seq = self.frame_seq
            if seq == last_seq:
                continue
            last_seq = seq

            now = time.monotonic()
            if now - last_sent < _FRAME_INTERVAL:
                continue
            last_sent = now

            try:
                img, _ = self.get_det_frame()
                if img is None:
                    continue
                with self.state_lock:
                    zl, rec, vw = self.zoom_level, self.recording, self.video_writer
                img = self._apply_zoom(img, zl)
                if RESIZE_TO:
                    img = cv2.resize(img, RESIZE_TO, interpolation=cv2.INTER_LINEAR)
                with self.raw_lock:
                    self.raw_frame = img
                if rec and vw is not None:
                    vw.write(img)
                ret, buf = cv2.imencode(".jpg", img, _ENCODE_PARAMS)
                if ret:
                    self._broadcast(buf.tobytes())
            except Exception as e:
                print(f"[{self.id}] Lỗi xử lý khung: {e}")
                time.sleep(0.2)

    def generate(self):
        q = queue.Queue(maxsize=3)
        with self.clients_lock:
            self.clients.append(q)
        try:
            while True:
                try:
                    jpeg = q.get(timeout=5.0)
                except queue.Empty:
                    continue
                yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n")
        finally:
            with self.clients_lock:
                if q in self.clients:
                    self.clients.remove(q)

    def reconnect(self):
        """Gọi từ web: chỉ đặt cờ, luồng reader tự nối lại (không chặn request Flask)."""
        self._reconnect_req.set()

    def get_frame(self):
        with self.raw_lock:
            return None if self.raw_frame is None else self.raw_frame.copy()

    def get_det_frame(self):
        with self.det_lock:
            return self.det_frame, self.det_time

    def status(self):
        now = time.time()
        with self.state_lock:
            conn, lft = self.connected, self.last_frame_time
            rec, zl, spd = self.recording, self.zoom_level, self.speed
            ts = list(self.frame_timestamps)
        fps = 0.0
        if len(ts) >= 2:
            span = ts[-1] - ts[0]
            if span > 0:
                fps = round((len(ts) - 1) / span, 1)
        age = (now - lft) if lft else None
        return {
            "id": self.id, "name": self.name,
            "online": bool(conn and age is not None and age < 3),
            "ptz": self.ptz_ok, "fps": fps,
            "frame_age_ms": round(age * 1000) if age else None,
            "recording": rec, "zoom": zl, "speed": spd,
        }


import sys as _sys
if "--eval-boxes" in _sys.argv:        # chỉ chấm điểm rồi thoát, không mở camera / YOLO
    _eval_boxes_cli()

CAMERAS = {c["id"]: Camera(c) for c in CAMERAS_CONFIG}
for _c in CAMERAS.values():
    _c.start()


def get_cam(cid) -> Camera:
    cam = CAMERAS.get(cid)
    if cam is None:
        abort(404)
    return cam


# ==========================
# SEAT MONITOR — YOLO26 phát hiện người → gán vào ghế → "đã ngồi"
# ==========================
class SeatMonitor:
    """
    Mỗi lần quét: YOLO tìm tất cả 'person' trong khung gốc của camera, lấy tâm khung người,
    ghép 1-1 với ghế gần nhất (trong bán kính SEAT_RADIUS). Ghế có người liên tục
    ≥ SIT_CONFIRM_S → 'seated' (đã ngồi). Mất người ≥ LEAVE_CONFIRM_S → 'empty' (trống).
    Camera mất kết nối / bị xoay → 'unknown' (không kết luận bừa).
    """

    def __init__(self, cameras):
        self.cams = cameras
        self.lock = threading.Lock()
        self.seats = self._load_seats()
        self.state = {s["id"]: self._blank() for s in self.seats}
        self.cam_mode = {cid: "offline" for cid in cameras}   # ok | offline | moved
        self.people = {cid: [] for cid in cameras}            # khung người gần nhất (toạ độ 0-1)
        self.model = None
        self.model_error = None
        # --- đánh giá ---
        self.raw_hit = {cid: set() for cid in cameras}       # ghế có người ở lần quét gần nhất (CHƯA qua 3s xác nhận)
        self.last_det = {cid: None for cid in cameras}       # (khung, people, thời điểm) của lần quét gần nhất
        self.frozen = {}                                     # cid -> khung đã "chụp" để chấm điểm
        self.infer_ms = deque(maxlen=1000)                   # thời gian suy luận YOLO gần đây
        self.cycle_s = {cid: deque(maxlen=200) for cid in cameras}   # khoảng cách giữa 2 lần quét 1 camera
        self._last_scan = {cid: None for cid in cameras}
        # --- đếm người ---
        self.count_hist = {cid: deque(maxlen=COUNT_SMOOTH_N) for cid in cameras}
        self.peak = {"day": None, "total": 0, "at": None}   # đông nhất trong ngày
        self._count_log_t = time.monotonic()

    # ---------- cấu hình ghế ----------
    @staticmethod
    def _blank():
        return {"status": "unknown", "first": None, "last": None, "seated_at": None}

    def _load_seats(self):
        if os.path.exists(SEATS_FILE):
            try:
                with open(SEATS_FILE, encoding="utf-8") as f:
                    seats = json.load(f)
                if isinstance(seats, list) and seats:
                    return seats
            except Exception as e:
                print(f"[seats] seats.json lỗi ({e}) — dùng sơ đồ mặc định")
        seats = [dict(s, id=f"s{i + 1}") for i, s in enumerate(DEFAULT_SEATS)]
        self._save(seats)
        return seats

    @staticmethod
    def _save(seats):
        try:
            with open(SEATS_FILE, "w", encoding="utf-8") as f:
                json.dump(seats, f, ensure_ascii=False, indent=1)
        except Exception as e:
            print(f"[seats] Không ghi được seats.json: {e}")

    def set_positions(self, cid, items):
        pos = {str(i["id"]): (float(i["x"]), float(i["y"])) for i in items}
        with self.lock:
            for s in self.seats:
                if s["cam"] == cid and s["id"] in pos:
                    x, y = pos[s["id"]]
                    s["x"] = round(min(max(x, 0.0), 1.0), 4)
                    s["y"] = round(min(max(y, 0.0), 1.0), 4)
                    self.state[s["id"]] = self._blank()   # tính lại từ đầu
            self._save(self.seats)

    # ---------- vòng quét ----------
    def start(self):
        threading.Thread(target=self._run, daemon=True, name="seat-yolo").start()

    def _run(self):
        try:
            from ultralytics import YOLO
            import torch
            torch.set_num_threads(YOLO_THREADS)
            print(f"[seats] Đang tải {YOLO_MODEL}…")
            self.model = YOLO(YOLO_MODEL)
            # chạy thử 1 lần cho nóng máy (lần dự đoán đầu thường chậm)
            self.model.predict(np.zeros((540, 960, 3), np.uint8), imgsz=YOLO_IMGSZ,
                               device=YOLO_DEVICE, verbose=False)
            print(f"[seats] YOLO sẵn sàng ({YOLO_MODEL}, imgsz={YOLO_IMGSZ})")
        except Exception as e:
            self.model_error = f"{type(e).__name__}: {e}"
            print(f"[seats] Không chạy được YOLO: {self.model_error}\n"
                  f"        → cài bằng: pip install -U ultralytics")
            return

        while True:
            for cam in self.cams.values():
                t0 = time.monotonic()
                try:
                    self._process(cam)
                except Exception as e:
                    print(f"[{cam.id}] Lỗi quét chỗ ngồi: {e}")
                    time.sleep(1)
                time.sleep(max(0.05, DETECT_PAUSE - (time.monotonic() - t0)))

    def _process(self, cam):
        frame, ts = cam.get_det_frame()
        if frame is None or time.time() - ts > 3.0:
            self._set_mode(cam.id, "offline")
            return
        moved = cam.view_moved     # bị xoay: vẫn chạy YOLO để ĐẾM NGƯỜI, chỉ dừng phần chỗ ngồi

        t_inf = time.perf_counter()
        res = self.model.predict(frame, classes=[0], conf=YOLO_CONF, imgsz=YOLO_IMGSZ,
                                 device=YOLO_DEVICE, verbose=False)[0]
        infer_ms = (time.perf_counter() - t_inf) * 1000
        age_ms = (time.time() - ts) * 1000          # khung đã "cũ" bao lâu khi YOLO xong
        h, w = frame.shape[:2]
        people = []
        if res.boxes is not None and len(res.boxes):
            xyxy = res.boxes.xyxy.cpu().numpy()
            conf = res.boxes.conf.cpu().numpy()
            for (x1, y1, x2, y2), c in zip(xyxy, conf):
                people.append((float(x1) / w, float(y1) / h, float(x2) / w, float(y2) / h, float(c)))
        if moved:
            self._set_mode(cam.id, "moved")          # ghế → "không rõ"
            with self.lock:
                self.people[cam.id] = people         # nhưng vẫn giữ khung người để đếm/hiển thị
        else:
            self._update(cam.id, people, h / w, time.monotonic())
        self._count(cam.id, len(people))
        self._after_detect(cam.id, frame, people, infer_ms, age_ms + infer_ms)

    # ---------- đếm người ----------
    def _smoothed(self, cid):
        h = self.count_hist[cid]
        return sorted(h)[len(h) // 2] if h else None     # trung vị → bỏ qua YOLO nháy 1-2 khung

    def _counts(self):
        """(số người từng camera, tổng). Gọi khi đang giữ self.lock."""
        per = {cid: self._smoothed(cid) for cid in self.cams}
        vals = [v for v in per.values() if v is not None]
        return per, (sum(vals) if vals else None)

    def _count(self, cid, n):
        now = datetime.now()
        with self.lock:
            self.count_hist[cid].append(n)
            per, total = self._counts()
            if self.peak["day"] != now.date():
                self.peak = {"day": now.date(), "total": 0, "at": None}
            if total is not None and total > self.peak["total"]:
                self.peak["total"], self.peak["at"] = total, now.strftime("%H:%M:%S")
        if COUNT_LOG_EVERY_S > 0 and time.monotonic() - self._count_log_t >= COUNT_LOG_EVERY_S:
            self._count_log_t = time.monotonic()
            _append_csv(COUNT_LOG_FILE,
                        ["Thời gian"] + [c.name for c in self.cams.values()] + ["Tổng"],
                        [[now.strftime("%Y-%m-%d %H:%M:%S")]
                         + ["" if per[c] is None else per[c] for c in self.cams]
                         + ["" if total is None else total]])

    # ---------- đánh giá: ghi log mỗi lần quét ----------
    def _after_detect(self, cid, frame, people, infer_ms, age_ms):
        now_m = time.monotonic()
        if self._last_scan[cid] is not None:
            self.cycle_s[cid].append(now_m - self._last_scan[cid])
        self._last_scan[cid] = now_m
        self.infer_ms.append(infer_ms)
        with self.lock:
            self.last_det[cid] = (frame, list(people), time.time())
            hit = sorted(self.raw_hit[cid])
        confs = [p[4] for p in people]
        _append_csv(DETECT_LOG_FILE, DETECT_LOG_HEADER, [[
            datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3], cid,
            round(infer_ms, 1), round(age_ms, 1), len(people),
            round(sum(confs) / len(confs), 3) if confs else "",
            round(min(confs), 3) if confs else "",
            " ".join(hit),
        ]])

    def freeze(self, cid):
        """Chụp lại khung + kết quả YOLO hiện tại để người dùng chấm đúng/sai trên CHÍNH khung đó."""
        with self.lock:
            if self.cam_mode.get(cid) != "ok" or self.last_det.get(cid) is None:
                return None
            frame, people, t = self.last_det[cid]
            seats = [s for s in self.seats if s["cam"] == cid]
            fz = {
                "id": f"{cid}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]}",
                "cid": cid, "frame": frame, "people": people, "t": t,
                "raw": set(self.raw_hit[cid]),
                "confirmed": {s["id"] for s in seats if self.state[s["id"]]["status"] == "seated"},
                "seats": [{"id": s["id"], "num": i + 1, "name": s["name"], "x": s["x"], "y": s["y"],
                           "r": float(s.get("r", SEAT_RADIUS))} for i, s in enumerate(seats)],
            }
            self.frozen[cid] = fz
        return fz

    def draw_frozen(self, cid, show_boxes):
        fz = self.frozen.get(cid)
        if fz is None:
            return None
        img = fz["frame"].copy()
        h, w = img.shape[:2]
        for s in fz["seats"]:
            cx, cy = int(s["x"] * w), int(s["y"] * h)
            cv2.circle(img, (cx, cy), int(s["r"] * w), (0, 200, 255), 1, cv2.LINE_AA)
            cv2.putText(img, str(s["num"]), (cx - 7, cy + 7), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(img, str(s["num"]), (cx - 7, cy + 7), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 230, 255), 2, cv2.LINE_AA)
        if show_boxes:
            for x1, y1, x2, y2, c in fz["people"]:
                p1, p2 = (int(x1 * w), int(y1 * h)), (int(x2 * w), int(y2 * h))
                cv2.rectangle(img, p1, p2, (80, 220, 80), 2)
                cv2.putText(img, f"{c:.2f}", (p1[0], max(12, p1[1] - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 220, 80), 1, cv2.LINE_AA)
        return img

    def record_truth(self, cid, freeze_id, occupied, people_true):
        """So sánh thực tế (người dùng nhập) với YOLO trên khung đã chụp, ghi vào ground_truth.csv."""
        fz = self.frozen.get(cid)
        if fz is None or fz["id"] != freeze_id:
            raise ValueError("Khung đã hết hạn — hãy chụp lại")
        occupied = {str(x) for x in occupied}
        ts = datetime.fromtimestamp(fz["t"]).strftime("%Y-%m-%d %H:%M:%S")
        n_det = len(fz["people"])
        rows, wrong = [], []
        for s in fz["seats"]:
            t, r, c = s["id"] in occupied, s["id"] in fz["raw"], s["id"] in fz["confirmed"]
            rows.append([ts, fz["id"], cid, s["id"], s["name"], int(t), int(r), int(c),
                         people_true, n_det])
            if t != r:
                wrong.append({"num": s["num"], "name": s["name"],
                              "kind": "Bỏ sót (FN)" if t else "Báo nhầm (FP)"})
        _append_csv(TRUTH_LOG_FILE, TRUTH_LOG_HEADER, rows)

        # Lưu ảnh + dự đoán để sau này vẽ nhãn khung người và chấm theo IoU (eval_boxes.py)
        try:
            cv2.imwrite(os.path.join(SAMPLE_IMG_DIR, fz["id"] + ".jpg"), fz["frame"],
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            with open(os.path.join(SAMPLE_PRED_DIR, fz["id"] + ".txt"), "w") as f:
                for x1, y1, x2, y2, c in fz["people"]:
                    f.write(f"0 {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} "
                            f"{x2 - x1:.6f} {y2 - y1:.6f} {c:.4f}\n")
        except Exception as e:
            print(f"[eval] Không lưu được ảnh mẫu: {e}")
        self.frozen.pop(cid, None)
        return {"people_true": people_true, "people_yolo": n_det, "wrong": wrong}

    def eval_report(self):
        rows = []
        if os.path.exists(TRUTH_LOG_FILE):
            with open(TRUTH_LOG_FILE, encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
        H = TRUTH_LOG_HEADER
        b = lambda r, k: r[k] == "1"
        raw = [(b(r, H[5]), b(r, H[6])) for r in rows]
        conf = [(b(r, H[5]), b(r, H[7])) for r in rows]
        per_cam = {}
        for r in rows:
            per_cam.setdefault(r[H[2]], []).append((b(r, H[5]), b(r, H[6])))

        # Đếm người theo từng lần chụp (mỗi lần có nhiều dòng ghế, chỉ lấy 1)
        snaps = {}
        for r in rows:
            snaps[r[H[1]]] = (int(r[H[8]]), int(r[H[9]]))
        tp = sum(min(t, d) for t, d in snaps.values())
        fp = sum(max(d - t, 0) for t, d in snaps.values())
        fn = sum(max(t - d, 0) for t, d in snaps.values())
        pr = tp / (tp + fp) if tp + fp else None
        rc = tp / (tp + fn) if tp + fn else None
        counting = {
            "snapshots": len(snaps), "people_true": sum(t for t, _ in snaps.values()),
            "people_yolo": sum(d for _, d in snaps.values()), "tp": tp, "fp": fp, "fn": fn,
            "precision": None if pr is None else round(pr, 4),
            "recall": None if rc is None else round(rc, 4),
            "f1": round(2 * pr * rc / (pr + rc), 4) if pr and rc else None,
            "mae": round(sum(abs(t - d) for t, d in snaps.values()) / len(snaps), 3) if snaps else None,
            "exact_match": round(sum(t == d for t, d in snaps.values()) / len(snaps), 4) if snaps else None,
        }

        def stats(vals, scale=1.0):
            if not vals:
                return None
            a = np.array(vals, dtype=float) * scale
            return {"n": len(a), "mean": round(float(a.mean()), 1),
                    "p50": round(float(np.percentile(a, 50)), 1),
                    "p95": round(float(np.percentile(a, 95)), 1), "max": round(float(a.max()), 1)}

        return {
            "seat_instant": _prf(raw), "seat_confirmed": _prf(conf),
            "seat_instant_per_cam": {k: _prf(v) for k, v in per_cam.items()},
            "people_count": counting,
            "latency": {
                "inference_ms": stats(list(self.infer_ms)),
                "scan_cycle_ms": {cid: stats(list(d), 1000) for cid, d in self.cycle_s.items()},
                "sit_confirm_s": SIT_CONFIRM_S, "leave_confirm_s": LEAVE_CONFIRM_S,
            },
            "config": {"model": YOLO_MODEL, "imgsz": YOLO_IMGSZ, "conf": YOLO_CONF,
                       "device": YOLO_DEVICE or "auto", "seat_radius": SEAT_RADIUS},
        }

    def _set_mode(self, cid, mode):
        with self.lock:
            self.cam_mode[cid] = mode
            self.people[cid] = []
            self.raw_hit[cid] = set()
            if mode == "offline":
                self.count_hist[cid].clear()       # mất hình → không đếm (không giữ số cũ)
            for s in self.seats:
                if s["cam"] == cid:
                    self.state[s["id"]] = self._blank()

    def _update(self, cid, people, aspect, now):
        with self.lock:
            self.cam_mode[cid] = "ok"
            self.people[cid] = people
            seats = [s for s in self.seats if s["cam"] == cid]

            # Ghép 1-1 người ↔ ghế theo khoảng cách (y nhân aspect để đo theo đơn vị bề ngang)
            cand = []
            for s in seats:
                r = float(s.get("r", SEAT_RADIUS))
                for j, (x1, y1, x2, y2, _c) in enumerate(people):
                    d = math.hypot((x1 + x2) / 2 - s["x"], ((y1 + y2) / 2 - s["y"]) * aspect) / r
                    if d <= 1.0:
                        cand.append((d, s["id"], j))
            cand.sort()
            taken_s, taken_p = set(), set()
            for _d, sid, j in cand:
                if sid not in taken_s and j not in taken_p:
                    taken_s.add(sid)
                    taken_p.add(j)
            self.raw_hit[cid] = set(taken_s)     # dùng cho đánh giá (kết quả tức thời, chưa qua 3s)

            for s in seats:
                st = self.state[s["id"]]
                if st["status"] == "unknown":
                    st["status"] = "empty"
                if s["id"] in taken_s:
                    st["last"] = now
                    if st["first"] is None:
                        st["first"] = now
                    if st["status"] != "seated" and now - st["first"] >= SIT_CONFIRM_S:
                        st["status"] = "seated"
                        st["seated_at"] = datetime.now()
                        self._log(s, "ngoi")
                else:
                    if st["status"] == "seated":
                        if now - st["last"] >= LEAVE_CONFIRM_S:
                            st["status"] = "empty"
                            st["first"] = None
                            self._log(s, "roi")
                    elif st["last"] is None or now - st["last"] > MISS_GRACE_S:
                        st["first"] = None

    @staticmethod
    def _log(seat, kind):
        label = "ĐÃ NGỒI" if kind == "ngoi" else "RỜI CHỖ"
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"[seat] {ts}  {seat['name']} (Dãy {seat['day']}) — {label}")
        try:
            new = not os.path.exists(EVENTS_FILE)
            with open(EVENTS_FILE, "a", newline="", encoding="utf-8-sig") as f:
                wr = csv.writer(f)
                if new:
                    wr.writerow(["Thời gian", "Tên", "Dãy", "Sự kiện"])
                wr.writerow([ts, seat["name"], seat["day"], label])
        except Exception as e:
            print(f"[seat] Không ghi được {EVENTS_FILE}: {e}")

    # ---------- dữ liệu cho web ----------
    def snapshot(self, with_people=True):
        with self.lock:
            seats = []
            for s in self.seats:
                st = self.state[s["id"]]
                seated_at = st["seated_at"]
                seats.append({
                    "id": s["id"], "name": s["name"], "day": s["day"], "cam": s["cam"],
                    "x": s["x"], "y": s["y"], "status": st["status"],
                    "seated_at": seated_at.strftime("%H:%M:%S")
                                 if (seated_at and st["status"] == "seated") else None,
                })
            per, total = self._counts()
            cams = {
                cid: {"mode": mode, "count": per[cid],
                      "people": ([[round(v, 4) for v in p] for p in self.people[cid]]
                                 if with_people else [])}
                for cid, mode in self.cam_mode.items()
            }
            today = self.peak["day"] == datetime.now().date()
            return {
                "model": {"name": YOLO_MODEL, "ready": self.model is not None,
                          "error": self.model_error},
                "cams": cams, "seats": seats,
                "count": {"total": total,
                          "peak": self.peak["total"] if today else 0,
                          "peak_at": self.peak["at"] if today else None},
            }


SEAT_MON = SeatMonitor(CAMERAS)
SEAT_MON.start()


# ==========================
# FLASK + AUTH
# ==========================
app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "change-me-in-production")
app.permanent_session_lifetime = timedelta(days=7)


def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if session.get("logged_in"):
            return f(*args, **kwargs)
        if request.path in ("/", "/eval"):
            return redirect(url_for("login_page", next=request.path))
        return jsonify({"status": "error", "message": "Chưa đăng nhập"}), 401
    return decorated


LOGIN_HTML = """<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Đăng nhập — Camera</title>
<style>
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
:root{--bg:#0d0f14;--card:#161a24;--border:#252c3d;--accent:#3b82f6;--accent-h:#2563eb;--text:#e2e8f0;--muted:#64748b;--err:#ef4444}
body{background:var(--bg);font-family:'Inter',system-ui,sans-serif;display:flex;align-items:center;justify-content:center;min-height:100vh;padding:16px}
.card{background:var(--card);border:1px solid var(--border);border-radius:14px;padding:40px 36px 36px;width:100%;max-width:380px}
.icon{width:52px;height:52px;border-radius:14px;background:linear-gradient(135deg,#1d4ed8,#3b82f6);display:flex;align-items:center;justify-content:center;font-size:24px;margin:0 auto 20px}
h1{color:var(--text);font-size:20px;font-weight:600;text-align:center;margin-bottom:6px}
.sub{color:var(--muted);font-size:13px;text-align:center;margin-bottom:28px}
label{display:block;color:var(--muted);font-size:12px;font-weight:500;letter-spacing:.04em;text-transform:uppercase;margin-bottom:6px}
input{width:100%;padding:11px 14px;background:#0d0f14;border:1px solid var(--border);border-radius:8px;color:var(--text);font-size:15px;outline:none;transition:border-color .15s;margin-bottom:16px}
input:focus{border-color:var(--accent)}
button[type=submit]{width:100%;padding:12px;background:var(--accent);border:none;border-radius:8px;color:#fff;font-size:15px;font-weight:600;cursor:pointer;transition:background .15s;margin-top:4px}
button[type=submit]:hover{background:var(--accent-h)}
.err{background:rgba(239,68,68,.12);border:1px solid rgba(239,68,68,.3);border-radius:8px;color:var(--err);font-size:13px;padding:10px 14px;margin-bottom:18px;text-align:center}
</style>
</head>
<body>
<div class="card">
  <div class="icon">📷</div>
  <h1>PTZ Camera</h1>
  <p class="sub">Nhập thông tin để truy cập hệ thống</p>
  __ERR__
  <form method="POST">
    <label>Tên đăng nhập</label>
    <input type="text" name="username" placeholder="admin" required autofocus>
    <label>Mật khẩu</label>
    <input type="password" name="password" placeholder="••••••••" required>
    <button type="submit">Đăng nhập</button>
  </form>
</div>
</body>
</html>"""


@app.route("/login", methods=["GET", "POST"])
def login_page():
    err = ""
    if request.method == "POST":
        if (request.form.get("username") == WEB_USERNAME and
                request.form.get("password") == WEB_PASSWORD):
            session.permanent = True
            session["logged_in"] = True
            nxt = request.args.get("next") or ""
            if not nxt.startswith("/") or nxt.startswith("//"):
                nxt = url_for("index")
            return redirect(nxt)
        err = '<div class="err">Sai tên đăng nhập hoặc mật khẩu</div>'
    return LOGIN_HTML.replace("__ERR__", err)


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login_page"))


# ==========================
# MAIN UI
# ==========================
MAIN_HTML = r"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>PTZ Camera</title>
<style>
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
:root{
  --bg:#0d0f14;--surface:#161a24;--s2:#1e2433;
  --border:#252c3d;--accent:#3b82f6;--accent-h:#2563eb;
  --green:#22c55e;--red:#ef4444;
  --text:#e2e8f0;--muted:#64748b;
}
body{background:var(--bg);color:var(--text);font-family:'Inter',system-ui,sans-serif;min-height:100vh;display:flex;flex-direction:column}
header{display:flex;align-items:center;justify-content:space-between;padding:10px 18px;background:var(--surface);border-bottom:1px solid var(--border);gap:10px;flex-wrap:wrap}
.brand{display:flex;align-items:center;gap:9px;font-weight:600;font-size:15px}
.brand-icon{width:34px;height:34px;border-radius:8px;background:linear-gradient(135deg,#1d4ed8,#3b82f6);display:flex;align-items:center;justify-content:center;font-size:17px}
.hbtn{background:var(--s2);border:1px solid var(--border);color:var(--text);border-radius:7px;padding:6px 12px;font-size:12px;cursor:pointer;white-space:nowrap}
.hbtn:hover{background:#2a3045}
.dot{width:8px;height:8px;border-radius:50%;background:var(--red);flex-shrink:0}
.dot.on{background:var(--green);box-shadow:0 0 5px var(--green)}

.layout{display:flex;flex:1;overflow:hidden}
.sidebar{width:260px;min-width:200px;background:var(--surface);border-right:1px solid var(--border);padding:14px;display:flex;flex-direction:column;gap:14px;overflow-y:auto}
.main-area{flex:1;padding:16px;overflow-y:auto}

/* VIDEO GRID */
.vgrid{display:grid;grid-template-columns:repeat(auto-fit,minmax(380px,1fr));gap:14px}
.tile{position:relative;border-radius:10px;overflow:hidden;border:2px solid var(--border);background:#000;cursor:pointer}
.tile.sel{border-color:var(--accent);box-shadow:0 0 0 1px var(--accent)}
.tile img{width:100%;display:block;aspect-ratio:16/9;object-fit:cover}
.tlabel{position:absolute;top:8px;left:8px;background:rgba(0,0,0,.6);border-radius:5px;padding:3px 9px;font-size:12px;display:flex;align-items:center;gap:7px;pointer-events:none}
.tstats{position:absolute;bottom:8px;left:8px;background:rgba(0,0,0,.55);border-radius:5px;padding:3px 9px;font-size:11px;color:#94a3b8;display:flex;gap:8px;pointer-events:none}
.trec{position:absolute;top:8px;right:8px;background:#991b1b;border-radius:5px;padding:3px 8px;font-size:11px;display:none;pointer-events:none}

/* SEAT OVERLAY (tên trên video) */
.ovl{position:absolute;inset:0;pointer-events:none;overflow:hidden}
.seat{position:absolute;transform:translate(-50%,-50%);display:flex;align-items:center;gap:4px;padding:2px 8px 2px 6px;border-radius:11px;font-size:11px;font-weight:600;background:rgba(15,23,42,.8);border:1px solid #475569;color:#cbd5e1;white-space:nowrap;touch-action:none;user-select:none}
.seat i{width:7px;height:7px;border-radius:50%;background:#64748b;flex-shrink:0}
.seat.seated{background:rgba(22,101,52,.92);border-color:#22c55e;color:#fff}
.seat.seated i{background:#4ade80;box-shadow:0 0 5px #4ade80}
.seat.unknown{opacity:.55}
.ovl.edit .seat{pointer-events:auto;cursor:grab;border:1px dashed #f59e0b;font-size:12px;padding:4px 10px 4px 8px}
.ovl.edit .seat:active{cursor:grabbing}
.tcount{margin-left:4px;padding:1px 7px;border-radius:9px;background:#0369a1;color:#fff;font-weight:700;font-size:12px}
.smcount.ppl{background:rgba(3,105,161,.35);border-color:#0ea5e9;color:#e0f2fe;font-weight:600}
.pbox{position:absolute;border:2px solid #38bdf8;border-radius:2px;pointer-events:none}
.pbox span{position:absolute;left:-2px;bottom:100%;background:#38bdf8;color:#0c1220;font-size:11px;font-weight:700;line-height:1;padding:2px 5px;border-radius:3px 3px 3px 0;white-space:nowrap}
.pbox span.in{bottom:auto;top:0;border-radius:0 0 3px 0}

/* SƠ ĐỒ LỚP */
.seatmap{margin-top:16px;background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:12px 14px}
.smhead{display:flex;align-items:center;gap:12px;flex-wrap:wrap;margin-bottom:10px}
.smhead h3{font-size:14px;font-weight:600}
.smcount{font-size:12px;background:var(--s2);border:1px solid var(--border);border-radius:12px;padding:2px 10px}
.smhead label{margin-left:auto;font-size:12px;color:var(--muted);display:flex;align-items:center;gap:5px;cursor:pointer}
.smwarn{display:flex;flex-direction:column;gap:5px;margin-bottom:10px}
.warn{background:rgba(245,158,11,.12);border:1px solid rgba(245,158,11,.4);color:#fbbf24;border-radius:7px;padding:6px 10px;font-size:12px}
.smgrid{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}
.dcard{background:var(--s2);border:1px solid var(--border);border-radius:9px;padding:8px}
.dtitle{font-size:11px;font-weight:600;text-transform:uppercase;letter-spacing:.06em;color:var(--muted);text-align:center;margin-bottom:6px}
.dseats{display:grid;grid-template-columns:1fr 1fr;gap:6px}
.cell{border-radius:7px;padding:6px 4px;text-align:center;background:var(--surface);border:1px solid var(--border);min-height:46px;display:flex;flex-direction:column;justify-content:center;gap:2px}
.cell b{font-size:12px;font-weight:600}
.cell span{font-size:10px;color:var(--muted)}
.cell.seated{background:rgba(22,101,52,.35);border-color:#22c55e}
.cell.seated span{color:#86efac}
.cell.unknown{opacity:.5}

.sec-title{font-size:10px;font-weight:600;letter-spacing:.07em;text-transform:uppercase;color:var(--muted);margin-bottom:7px}
.jstick-wrap{display:flex;justify-content:center}
.jzone{width:136px;height:136px;border-radius:50%;background:var(--s2);border:2px solid var(--border);position:relative;touch-action:none;cursor:crosshair;user-select:none}
.jknob{width:46px;height:46px;border-radius:50%;background:var(--accent);box-shadow:0 0 14px rgba(59,130,246,.5);position:absolute;left:45px;top:45px;pointer-events:none}
.jzone::before,.jzone::after{content:'';position:absolute;background:var(--border);border-radius:1px}
.jzone::before{width:1px;height:100%;left:50%;top:0;transform:translateX(-50%)}
.jzone::after{width:100%;height:1px;top:50%;left:0;transform:translateY(-50%)}

.zoom-row{display:flex;align-items:center;gap:7px}
.zbtn{width:34px;height:34px;border-radius:7px;background:var(--s2);border:1px solid var(--border);color:var(--text);font-size:18px;cursor:pointer;display:flex;align-items:center;justify-content:center;flex-shrink:0}
.zbtn:hover{background:#2a3045}
.ztrack{flex:1;height:5px;background:var(--s2);border-radius:3px;overflow:hidden}
.zfill{height:100%;background:var(--accent);border-radius:3px;width:0%;transition:width .15s}

input[type=range]{-webkit-appearance:none;width:100%;height:4px;background:var(--s2);border-radius:2px;outline:none}
input[type=range]::-webkit-slider-thumb{-webkit-appearance:none;width:15px;height:15px;border-radius:50%;background:var(--accent);cursor:pointer}

.btn{background:var(--s2);border:1px solid var(--border);color:var(--text);border-radius:7px;padding:8px 12px;font-size:13px;cursor:pointer;display:flex;align-items:center;gap:6px;transition:background .12s;width:100%}
.btn:hover{background:#2a3045}
.btn.rec{background:#991b1b;border-color:#ef4444}
.btn.rec:hover{background:#b91c1c}
.btn.editing{background:#92400e;border-color:#f59e0b}
@keyframes blink{0%,100%{opacity:1}50%{opacity:.5}}
.btn.recording{animation:blink 1.2s infinite}

.overlay{display:none;position:fixed;inset:0;background:rgba(0,0,0,.78);backdrop-filter:blur(3px);z-index:100;align-items:center;justify-content:center;padding:12px}
.overlay.open{display:flex}
.modal{background:var(--surface);border:1px solid var(--border);border-radius:13px;width:100%;max-width:1080px;max-height:92vh;display:flex;flex-direction:column;overflow:hidden}
.mhead{display:flex;align-items:center;justify-content:space-between;padding:14px 18px;border-bottom:1px solid var(--border)}
.mhead h2{font-size:16px;font-weight:600}
.mclose{background:none;border:none;color:var(--muted);font-size:22px;cursor:pointer;line-height:1;padding:2px 6px}
.mclose:hover{color:var(--text)}
.mtabs{display:flex;gap:3px;padding:10px 18px 0}
.tabbt{background:none;border:none;color:var(--muted);font-size:13px;padding:7px 14px;cursor:pointer;border-bottom:2px solid transparent;border-radius:6px 6px 0 0}
.tabbt.act{color:var(--text);border-bottom-color:var(--accent)}
.mbody{padding:14px 18px;overflow-y:auto;flex:1}
.ggrid{display:grid;grid-template-columns:repeat(auto-fill,minmax(170px,1fr));gap:10px}
.gitem{background:var(--s2);border:1px solid var(--border);border-radius:9px;overflow:hidden;display:flex;flex-direction:column}
.gthumb{width:100%;aspect-ratio:16/9;object-fit:cover;display:block;cursor:pointer;background:#000}
.gthumb:hover{opacity:.82}
.ginfo{padding:7px 9px}
.gname{font-size:10px;color:var(--muted);word-break:break-all;margin-bottom:5px}
.gacts{display:flex;gap:5px}
.gbtn{flex:1;font-size:10px;padding:4px;border-radius:5px;border:1px solid var(--border);background:var(--surface);color:var(--text);cursor:pointer}
.gbtn:hover{background:#2a3045}
.gbtn.del{background:rgba(127,29,29,.4);border-color:#991b1b}
.gbtn.del:hover{background:#991b1b}
.gempty{color:var(--muted);text-align:center;padding:36px}

.lbox{display:none;position:fixed;inset:0;background:rgba(0,0,0,.95);z-index:200;align-items:center;justify-content:center}
.lbox.open{display:flex}
.lclose{position:absolute;top:14px;right:16px;background:rgba(255,255,255,.1);border:none;color:#fff;font-size:20px;cursor:pointer;border-radius:7px;width:38px;height:38px;display:flex;align-items:center;justify-content:center}
.lnav{position:absolute;top:50%;transform:translateY(-50%);background:rgba(255,255,255,.1);border:none;color:#fff;font-size:20px;cursor:pointer;border-radius:7px;width:42px;height:56px;display:flex;align-items:center;justify-content:center}
#lbPrev{left:10px} #lbNext{right:10px}
.lctr{position:absolute;bottom:12px;left:50%;transform:translateX(-50%);color:rgba(255,255,255,.5);font-size:12px}

#toast{position:fixed;bottom:18px;left:50%;transform:translateX(-50%);padding:9px 18px;border-radius:9px;font-size:13px;color:#fff;z-index:999;opacity:0;transition:opacity .25s;pointer-events:none;white-space:nowrap}

@media(max-width:680px){
  .layout{flex-direction:column}
  .sidebar{width:100%;border-right:none;border-bottom:1px solid var(--border)}
  .vgrid{grid-template-columns:1fr}
  .smgrid{grid-template-columns:repeat(2,1fr)}
}
</style>
</head>
<body>

<header>
  <div class="brand"><div class="brand-icon">📷</div>PTZ Camera</div>
  <div style="display:flex;gap:7px">
    <button class="hbtn" onclick="location='/eval'">📊 Đánh giá YOLO</button>
    <button class="hbtn" onclick="openGallery()">🖼 Thư viện</button>
    <button class="hbtn" onclick="location='/logout'">⎋ Đăng xuất</button>
  </div>
</header>

<div class="layout">
  <aside class="sidebar">
    <div>
      <div class="sec-title">Đang điều khiển</div>
      <div id="selName" style="font-weight:600;font-size:14px">–</div>
    </div>

    <div>
      <div class="sec-title">Điều khiển PTZ</div>
      <div class="jstick-wrap">
        <div class="jzone" id="jZone"><div class="jknob" id="jKnob"></div></div>
      </div>
    </div>

    <div>
      <div class="sec-title">Zoom số &nbsp;<span id="zLbl" style="color:var(--text);text-transform:none;letter-spacing:0;font-weight:600">1.0×</span></div>
      <div class="zoom-row">
        <button class="zbtn" onclick="doZoom('out')">−</button>
        <div class="ztrack"><div class="zfill" id="zFill"></div></div>
        <button class="zbtn" onclick="doZoom('in')">+</button>
      </div>
      <div style="text-align:center;margin-top:5px">
        <button class="hbtn" onclick="doZoom('reset')">↺ Reset</button>
      </div>
    </div>

    <div>
      <div class="sec-title">Tốc độ PTZ &nbsp;<span id="spdLbl" style="color:var(--text);text-transform:none;letter-spacing:0;font-weight:600">0.50</span></div>
      <input type="range" min="0.05" max="1.0" step="0.05" value="0.5" id="spdSlider" oninput="onSpd(this.value)">
      <div style="display:flex;justify-content:space-between;font-size:10px;color:var(--muted);margin-top:3px"><span>Chậm</span><span>Nhanh</span></div>
    </div>

    <div>
      <div class="sec-title">Thao tác</div>
      <div style="display:flex;flex-direction:column;gap:7px">
        <button class="btn" onclick="doSnap()">📸 Chụp ảnh</button>
        <button class="btn" id="recBtn" onclick="doRecord()">⏺ Ghi hình</button>
        <button class="btn" onclick="doReconnect()">🔄 Kết nối lại</button>
        <button class="btn" onclick="doFullscreen()">⛶ Toàn màn hình</button>
      </div>
    </div>

    <div>
      <div class="sec-title">Chỗ ngồi · YOLO26</div>
      <div style="display:flex;flex-direction:column;gap:7px">
        <button class="btn" id="editBtn" onclick="toggleEdit()">🎯 Chỉnh vị trí ghế</button>
        <button class="btn" onclick="ackView()">✔ Xác nhận vị trí camera</button>
      </div>
      <div style="font-size:10px;color:var(--muted);margin-top:6px;line-height:1.4">
        Xoay camera bằng joystick sẽ tạm dừng theo dõi vì ghế bị lệch. Đưa camera về góc cũ rồi bấm “Xác nhận”.
      </div>
    </div>
  </aside>

  <main class="main-area">
    <div class="vgrid" id="vgrid"></div>

    <section class="seatmap">
      <div class="smhead">
        <h3>Sơ đồ lớp</h3>
        <span class="smcount" id="smCount">–</span>
        <span class="smcount ppl" id="pplCount" title="Đếm mọi người camera thấy, không cần ngồi đúng ghế">👤 –</span>
        <label><input type="checkbox" id="chkBox" onchange="_showBox=this.checked;pollSeats()"> Hiện khung người (debug)</label>
      </div>
      <div class="smwarn" id="smWarn"></div>
      <div class="smgrid" id="smGrid"></div>
    </section>
  </main>
</div>

<div class="overlay" id="galOverlay">
  <div class="modal">
    <div class="mhead">
      <h2>Thư viện</h2>
      <button class="mclose" onclick="closeGallery()">×</button>
    </div>
    <div class="mtabs">
      <button class="tabbt act" id="tabS" onclick="switchTab('snapshots')">📸 Ảnh chụp</button>
      <button class="tabbt" id="tabR" onclick="switchTab('recordings')">🎬 Video</button>
    </div>
    <div class="mbody"><div class="ggrid" id="gGrid"></div></div>
  </div>
</div>

<div class="lbox" id="lbox">
  <button class="lclose" onclick="closeLb()">×</button>
  <button class="lnav" id="lbPrev" onclick="lbNav(-1)">‹</button>
  <div id="lbCnt"></div>
  <button class="lnav" id="lbNext" onclick="lbNav(1)">›</button>
  <div class="lctr" id="lbCtr"></div>
</div>

<div id="toast"></div>

<script>
const CAMS = __CAMS__;          // [{id,name}, ...]
let CAM = CAMS[0].id;           // camera đang điều khiển
const api = p => '/api/' + CAM + p;
const $ = id => document.getElementById(id);
const _status = {};

// ═══ BUILD TILES ═══
CAMS.forEach(c=>{
  const t=document.createElement('div');
  t.className='tile'; t.id='tile-'+c.id;
  t.onclick=()=>selectCam(c.id);
  t.innerHTML=`<img id="img-${c.id}" src="/api/${c.id}/video_feed" alt="${c.name}">
    <div class="ovl" id="ovl-${c.id}"></div>
    <div class="tlabel"><span class="dot" id="dot-${c.id}"></span>${c.name}<span class="tcount" id="cnt-${c.id}">👤 –</span></div>
    <div class="trec" id="rec-${c.id}">● REC</div>
    <div class="tstats"><span id="fps-${c.id}">–</span><span>·</span><span id="lat-${c.id}">–</span><span>·</span><span id="zm-${c.id}">1.0×</span></div>`;
  $('vgrid').appendChild(t);
});

function selectCam(id){
  CAM=id;
  CAMS.forEach(c=>$('tile-'+c.id).classList.toggle('sel',c.id===id));
  $('selName').textContent=CAMS.find(c=>c.id===id).name;
  const s=_status[id];
  if(s) applyCamUI(s);
}
function applyCamUI(s){
  setZoomUI(s.zoom);
  $('spdSlider').value=s.speed; $('spdLbl').textContent=s.speed.toFixed(2);
  _setRecBtn(s.recording);
}

// ═══ STATUS ═══
function pollStatus(){
  fetch('/status').then(r=>r.json()).then(all=>{
    all.forEach(d=>{
      _status[d.id]=d;
      $('dot-'+d.id).className='dot'+(d.online?' on':'');
      $('fps-'+d.id).textContent=d.fps+'fps';
      $('lat-'+d.id).textContent=(d.frame_age_ms??'–')+'ms';
      $('zm-'+d.id).textContent=d.zoom.toFixed(1)+'×';
      $('rec-'+d.id).style.display=d.recording?'block':'none';
    });
    const s=_status[CAM];
    if(s){ setZoomUI(s.zoom); _setRecBtn(s.recording); }
  }).catch(()=>{ CAMS.forEach(c=>$('dot-'+c.id).className='dot'); });
}
setInterval(pollStatus,2000);
fetch('/status').then(r=>r.json()).then(all=>{all.forEach(d=>_status[d.id]=d);selectCam(CAM);});

// ═══ ACTIONS ═══
function doSnap(){
  fetch(api('/snapshot')).then(r=>r.json()).then(d=>{
    toast(d.status==='ok'?'📸 Đã lưu: '+d.filename:'Lỗi: '+d.message, d.status==='ok'?'ok':'err');
  });
}
function _setRecBtn(on){
  const btn=$('recBtn');
  btn.textContent=on?'⏹ Dừng ghi':'⏺ Ghi hình';
  btn.classList.toggle('rec',on); btn.classList.toggle('recording',on);
}
function doRecord(){
  const on=$('recBtn').classList.contains('rec');
  if(!on){
    fetch(api('/record/start')).then(r=>r.json()).then(d=>{
      if(d.status==='ok'){ _setRecBtn(true); toast('🎬 Đang ghi: '+d.filename,'ok'); }
      else toast('Lỗi: '+d.message,'err');
    });
  } else {
    fetch(api('/record/stop')).then(r=>r.json()).then(()=>{ _setRecBtn(false); toast('✅ Đã dừng ghi','ok'); });
  }
}
function doReconnect(){ fetch(api('/reconnect')).then(()=>toast('🔄 Đang kết nối lại…','ok')); }
function doFullscreen(){
  const el=$('img-'+CAM);
  (el.requestFullscreen||el.webkitRequestFullscreen).call(el);
}

// ═══ ZOOM / SPEED ═══
function doZoom(a){
  fetch(api('/zoom/'+a)).then(r=>r.json()).then(d=>{
    setZoomUI(d.zoom);
    if(_status[CAM]) _status[CAM].zoom=d.zoom;
    placeAll();
  });
}
function setZoomUI(z){
  $('zLbl').textContent=z.toFixed(1)+'×';
  $('zFill').style.width=((z-1)/(4-1)*100)+'%';
}
function onSpd(v){
  $('spdLbl').textContent=parseFloat(v).toFixed(2);
  fetch(api('/set_speed?value='+v));
}

// ═══ JOYSTICK ═══
const jZone=$('jZone'), jKnob=$('jKnob');
const R=68, KR=23, DEAD=0.05;
let _drag=false, _jx=0, _jy=0, _lx=null, _ly=null, _raf=null, _jcam=null;

function _jCenter(){ const r=jZone.getBoundingClientRect(); return {cx:r.left+r.width/2, cy:r.top+r.height/2}; }
function _jSetKnob(dx,dy){ jKnob.style.transform=`translate(${dx}px,${dy}px)`; }
function _jSend(x,y){
  if(_lx!==null && Math.abs(x-_lx)<DEAD && Math.abs(y-_ly)<DEAD) return;
  _lx=x; _ly=y;
  fetch('/api/'+_jcam+'/joystick?x='+x.toFixed(3)+'&y='+y.toFixed(3));
}
function _jMove(e){
  if(!_drag) return;
  const {cx,cy}=_jCenter();
  let dx=e.clientX-cx, dy=e.clientY-cy;
  const dist=Math.hypot(dx,dy), max=R-KR;
  if(dist>max){ const s=max/dist; dx*=s; dy*=s; }
  _jSetKnob(dx,dy);
  _jx=+(dx/max).toFixed(3);
  _jy=+(-(dy/max)).toFixed(3);
  if(_raf) cancelAnimationFrame(_raf);
  _raf=requestAnimationFrame(()=>_jSend(_jx,_jy));
}
function _jStop(){
  if(!_drag) return;
  _drag=false; _jSetKnob(0,0); _lx=null; _ly=null;
  fetch('/api/'+_jcam+'/stop');
}
jZone.addEventListener('pointerdown',e=>{
  _drag=true; _jcam=CAM;   // khoá camera trong suốt lần kéo
  jZone.setPointerCapture(e.pointerId); _jMove(e);
});
jZone.addEventListener('pointermove',_jMove);
jZone.addEventListener('pointerup',_jStop);
jZone.addEventListener('pointercancel',_jStop);

// ═══ SEATS (YOLO26) ═══
let SEATS=[], _prevSt={}, _edit=false, _editCam=null, _showBox=false;
const zoomOf=cid=>(_status[cid]&&_status[cid].zoom)||1;
// zoom số cắt giữa khung rồi phóng to → đổi toạ độ gốc ↔ toạ độ đang hiển thị
const toView=(v,z)=>(v-0.5)*z+0.5;
const fromView=(v,z)=>(v-0.5)/z+0.5;
const clamp01=v=>Math.min(1,Math.max(0,v));

function buildSeats(list){
  SEATS=list;
  const grid=$('smGrid'); grid.innerHTML='';
  [...new Set(list.map(s=>s.day))].sort((a,b)=>a-b).forEach(d=>{
    const card=document.createElement('div'); card.className='dcard';
    const title=document.createElement('div'); title.className='dtitle'; title.textContent='Dãy '+d;
    const box=document.createElement('div'); box.className='dseats';
    list.filter(s=>s.day===d).forEach(s=>{
      const c=document.createElement('div'); c.className='cell unknown'; c.id='cell-'+s.id;
      const b=document.createElement('b'); b.textContent=s.name;
      const sp=document.createElement('span'); sp.textContent='–';
      c.append(b,sp); box.appendChild(c);
    });
    card.append(title,box); grid.appendChild(card);
  });
  list.forEach(s=>{
    const host=$('ovl-'+s.cam); if(!host) return;
    const el=document.createElement('div'); el.className='seat unknown'; el.id='chip-'+s.id;
    el.title=s.name+' · Dãy '+s.day;
    const dot=document.createElement('i');
    const txt=document.createElement('span'); txt.textContent=s.name.split(' ').pop();
    el.append(dot,txt);
    _bindDrag(el,s); host.appendChild(el);
  });
  placeAll();
}

function placeChip(s){
  const el=$('chip-'+s.id); if(!el) return;
  const z=zoomOf(s.cam), vx=toView(s.x,z), vy=toView(s.y,z);
  el.style.left=(vx*100)+'%'; el.style.top=(vy*100)+'%';
  el.style.display=(vx<0||vx>1||vy<0||vy>1)?'none':'flex';   // ghế nằm ngoài vùng đang zoom
}
function placeAll(){ SEATS.forEach(placeChip); }

function _bindDrag(el,s){
  let on=false;
  el.addEventListener('pointerdown',e=>{
    if(!_edit) return;
    on=true; e.preventDefault(); e.stopPropagation(); el.setPointerCapture(e.pointerId);
  });
  el.addEventListener('pointermove',e=>{
    if(!on) return;
    const r=el.parentElement.getBoundingClientRect(), z=zoomOf(s.cam);
    s.x=clamp01(fromView((e.clientX-r.left)/r.width,z));
    s.y=clamp01(fromView((e.clientY-r.top)/r.height,z));
    placeChip(s);
  });
  const end=()=>{ on=false; };
  el.addEventListener('pointerup',end);
  el.addEventListener('pointercancel',end);
}

function toggleEdit(){
  const btn=$('editBtn');
  if(!_edit){
    if(!SEATS.length) return;
    if(zoomOf(CAM)!==1) doZoom('reset');          // chỉnh ghế ở zoom 1.0× cho chính xác
    _edit=true; _editCam=CAM;
    $('ovl-'+CAM).classList.add('edit');
    btn.textContent='💾 Lưu vị trí ghế'; btn.classList.add('editing');
    toast('Kéo từng tên đến đúng chỗ ngồi, rồi bấm Lưu','ok');
  } else {
    const cid=_editCam;
    const items=SEATS.filter(s=>s.cam===cid).map(s=>({id:s.id,x:+s.x.toFixed(4),y:+s.y.toFixed(4)}));
    fetch('/api/'+cid+'/seats/positions',{
      method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({seats:items})
    }).then(r=>r.json()).then(d=>{
      toast(d.status==='ok'?'💾 Đã lưu vị trí ghế':'Lỗi: '+(d.message||''), d.status==='ok'?'ok':'err');
    }).catch(()=>toast('Lỗi lưu vị trí ghế','err'));
    $('ovl-'+cid).classList.remove('edit');
    _edit=false; _editCam=null;
    btn.textContent='🎯 Chỉnh vị trí ghế'; btn.classList.remove('editing');
  }
}
function ackView(){
  fetch(api('/seats/ack'),{method:'POST'}).then(()=>toast('✔ Đã xác nhận — tiếp tục theo dõi','ok'));
}

function pollSeats(){
  fetch('/api/seats').then(r=>r.json()).then(d=>{
    if(!SEATS.length) buildSeats(d.seats);
    const byId={}; d.seats.forEach(s=>byId[s.id]=s);
    SEATS.forEach(s=>{
      const n=byId[s.id]; if(!n) return;
      s.status=n.status; s.seated_at=n.seated_at;
      if(!_edit){ s.x=n.x; s.y=n.y; }
      if(_prevSt[s.id]==='empty' && n.status==='seated') toast('✅ '+s.name+' đã ngồi','ok');
      _prevSt[s.id]=n.status;
    });
    renderSeats(d);
  }).catch(()=>{});
}
function renderSeats(d){
  let seated=0;
  SEATS.forEach(s=>{
    const st=s.status||'unknown';
    if(st==='seated') seated++;
    const chip=$('chip-'+s.id), cell=$('cell-'+s.id);
    if(chip) chip.className='seat '+st;
    if(cell){
      cell.className='cell '+st;
      cell.lastChild.textContent = st==='seated'
        ? '✔ Đã ngồi'+(s.seated_at?' · '+s.seated_at.slice(0,5):'')
        : st==='empty' ? 'Trống' : 'Không rõ';
    }
  });
  $('smCount').textContent=seated+' / '+SEATS.length+' đã ngồi';

  // Đếm người (không cần ngồi đúng ghế)
  CAMS.forEach(c=>{
    const n=(d.cams[c.id]||{}).count;
    $('cnt-'+c.id).textContent='👤 '+(n==null?'–':n);
  });
  const ct=d.count||{};
  $('pplCount').textContent = ct.total==null ? '👤 Chưa đếm được'
    : '👤 '+ct.total+' người trong lớp'+(ct.peak?' · đông nhất '+ct.peak+(ct.peak_at?' lúc '+ct.peak_at.slice(0,5):''):'');

  const warns=[];
  if(d.model.error) warns.push('⚠ YOLO chưa chạy được: '+d.model.error);
  else if(!d.model.ready) warns.push('⏳ Đang tải mô hình '+d.model.name+'…');
  CAMS.forEach(c=>{
    const m=d.cams[c.id]&&d.cams[c.id].mode;
    if(m==='offline') warns.push('⚠ '+c.name+' đang mất kết nối — chưa theo dõi được chỗ ngồi.');
    if(m==='moved') warns.push('⚠ '+c.name+' đã bị xoay — vị trí ghế có thể lệch. Đưa camera về góc cũ (hoặc chỉnh lại vị trí ghế) rồi bấm “Xác nhận vị trí camera”. (Vẫn đang đếm người bình thường.)');
  });
  const wbox=$('smWarn'); wbox.innerHTML='';
  warns.forEach(t=>{ const w=document.createElement('div'); w.className='warn'; w.textContent=t; wbox.appendChild(w); });

  CAMS.forEach(c=>{
    const host=$('ovl-'+c.id);
    host.querySelectorAll('.pbox').forEach(e=>e.remove());
    if(!_showBox) return;
    const z=zoomOf(c.id);
    ((d.cams[c.id]||{}).people||[]).forEach(p=>{
      const x1=toView(p[0],z), y1=toView(p[1],z), x2=toView(p[2],z), y2=toView(p[3],z);
      const b=document.createElement('div'); b.className='pbox';
      b.style.cssText='left:'+(x1*100)+'%;top:'+(y1*100)+'%;width:'+((x2-x1)*100)+'%;height:'+((y2-y1)*100)+'%';
      // số độ tin cậy (confidence) của YOLO trên đầu khung; khung sát mép trên thì đặt vào trong
      const lb=document.createElement('span');
      lb.textContent='người '+Math.round(p[4]*100)+'%';
      if(y1<0.06) lb.classList.add('in');
      b.appendChild(lb);
      host.appendChild(b);
    });
  });
  if(!_edit) placeAll();
}
setInterval(pollSeats,1000);
pollSeats();

// ═══ GALLERY ═══
let _curTab='snapshots', _gFiles=[], _lbIdx=0;
function openGallery(){ $('galOverlay').classList.add('open'); loadGallery(_curTab); }
function closeGallery(){ $('galOverlay').classList.remove('open'); }
function switchTab(t){
  _curTab=t;
  $('tabS').classList.toggle('act',t==='snapshots');
  $('tabR').classList.toggle('act',t==='recordings');
  loadGallery(t);
}
function loadGallery(tab){
  const g=$('gGrid');
  g.innerHTML='<div class="gempty">Đang tải…</div>';
  fetch('/'+tab).then(r=>r.json()).then(files=>{
    _gFiles=files;
    if(!files.length){g.innerHTML='<div class="gempty">Chưa có dữ liệu nào</div>';return;}
    g.innerHTML='';
    files.forEach((name,i)=>{
      const url='/'+tab+'/'+encodeURIComponent(name), isV=tab==='recordings';
      const el=document.createElement('div'); el.className='gitem';
      const th=isV
        ?`<video class="gthumb" src="${url}#t=0.1" muted preload="metadata" onclick="openLb(${i})"></video>`
        :`<img class="gthumb" src="${url}" loading="lazy" onclick="openLb(${i})">`;
      el.innerHTML=th+`<div class="ginfo"><div class="gname">${name}</div><div class="gacts">
        <button class="gbtn" onclick="window.open('${url}','_blank')">↗</button>
        <button class="gbtn" onclick="dlFile('${url}','${name}')">⬇</button>
        <button class="gbtn del" onclick="delFile('${tab}','${name}')">✕</button>
      </div></div>`;
      g.appendChild(el);
    });
  }).catch(()=>{g.innerHTML='<div class="gempty">Lỗi tải danh sách</div>';});
}
function dlFile(url,name){ const a=document.createElement('a');a.href=url;a.download=name;a.click(); }
function delFile(tab,name){
  if(!confirm('Xoá '+name+'?')) return;
  fetch('/'+tab+'/'+encodeURIComponent(name)+'/delete',{method:'DELETE'}).then(()=>loadGallery(tab));
}

// ═══ LIGHTBOX ═══
function openLb(i){ _lbIdx=i; _renderLb(); $('lbox').classList.add('open'); }
function closeLb(){ $('lbox').classList.remove('open'); $('lbCnt').innerHTML=''; }
function lbNav(d){ _lbIdx=(_lbIdx+d+_gFiles.length)%_gFiles.length; _renderLb(); }
function _renderLb(){
  const name=_gFiles[_lbIdx], url='/'+_curTab+'/'+encodeURIComponent(name), isV=_curTab==='recordings';
  $('lbCnt').innerHTML=isV
    ?`<video src="${url}" controls autoplay style="max-width:92vw;max-height:86vh;border-radius:7px"></video>`
    :`<img src="${url}" style="max-width:92vw;max-height:86vh;border-radius:7px;object-fit:contain">`;
  $('lbCtr').textContent=(_lbIdx+1)+' / '+_gFiles.length;
  const multi=_gFiles.length>1;
  $('lbPrev').style.display=multi?'flex':'none';
  $('lbNext').style.display=multi?'flex':'none';
}
$('lbox').addEventListener('click',e=>{if(e.target.id==='lbox')closeLb();});
document.addEventListener('keydown',e=>{
  if(!$('lbox').classList.contains('open')) return;
  if(e.key==='ArrowLeft') lbNav(-1);
  if(e.key==='ArrowRight') lbNav(1);
  if(e.key==='Escape') closeLb();
});

// ═══ TOAST ═══
let _toastTimer;
function toast(msg,type){
  const el=$('toast');
  el.textContent=msg;
  el.style.background=type==='ok'?'#166534':'#7f1d1d';
  el.style.opacity='1';
  clearTimeout(_toastTimer);
  _toastTimer=setTimeout(()=>el.style.opacity='0',3000);
}
</script>
</body>
</html>"""


@app.route("/")
@login_required
def index():
    cams = json.dumps([{"id": c.id, "name": c.name} for c in CAMERAS.values()])
    return MAIN_HTML.replace("__CAMS__", cams)


# ==========================
# PER-CAMERA API
# ==========================
@app.route("/api/<cid>/video_feed")
@login_required
def video_feed(cid):
    cam = get_cam(cid)
    resp = Response(cam.generate(), mimetype="multipart/x-mixed-replace; boundary=frame")
    resp.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
    resp.headers["Pragma"] = "no-cache"
    resp.headers["X-Accel-Buffering"] = "no"
    return resp


@app.route("/status")
@login_required
def status_all():
    return jsonify([c.status() for c in CAMERAS.values()])


@app.route("/api/<cid>/reconnect")
@login_required
def reconnect(cid):
    get_cam(cid).reconnect()
    return jsonify({"status": "reconnecting"})


@app.route("/api/<cid>/snapshot")
@login_required
def snapshot(cid):
    cam = get_cam(cid)
    img = cam.get_frame()
    if img is None:
        return jsonify({"status": "error", "message": "Chưa có frame"}), 503
    filename = f"{cam.id}_snapshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
    cv2.imwrite(os.path.join(SNAPSHOT_DIR, filename), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return jsonify({"status": "ok", "filename": filename})


@app.route("/api/<cid>/record/start")
@login_required
def record_start(cid):
    cam = get_cam(cid)
    img = cam.get_frame()
    if img is None:
        return jsonify({"status": "error", "message": "Chưa có frame"}), 503
    h, w = img.shape[:2]
    filename = f"{cam.id}_record_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
    with cam.state_lock:
        if cam.recording:
            return jsonify({"status": "error", "message": "Đang ghi rồi"}), 400
        cam.video_writer = cv2.VideoWriter(
            os.path.join(RECORD_DIR, filename),
            cv2.VideoWriter_fourcc(*"mp4v"), TARGET_FPS, (w, h))
        cam.recording = True
    return jsonify({"status": "ok", "filename": filename})


@app.route("/api/<cid>/record/stop")
@login_required
def record_stop(cid):
    cam = get_cam(cid)
    with cam.state_lock:
        cam.recording = False
        vw, cam.video_writer = cam.video_writer, None
    if vw:
        vw.release()
    return jsonify({"status": "ok"})


@app.route("/api/<cid>/zoom/<action>")
@login_required
def zoom(cid, action):
    cam = get_cam(cid)
    with cam.state_lock:
        if action == "in":
            cam.zoom_level = min(round(cam.zoom_level + ZOOM_STEP, 2), MAX_ZOOM)
        elif action == "out":
            cam.zoom_level = max(round(cam.zoom_level - ZOOM_STEP, 2), 1.0)
        elif action == "reset":
            cam.zoom_level = 1.0
        else:
            abort(404)
        zl = cam.zoom_level
    return jsonify({"zoom": zl})


@app.route("/api/<cid>/set_speed")
@login_required
def set_speed(cid):
    cam = get_cam(cid)
    try:
        v = float(request.args.get("value", SPEED))
    except ValueError:
        v = SPEED
    v = max(0.05, min(v, 1.0))
    with cam.state_lock:
        cam.speed = v
    return jsonify({"speed": v})


@app.route("/api/<cid>/joystick")
@login_required
def joystick(cid):
    cam = get_cam(cid)
    try:
        x = max(-1.0, min(1.0, float(request.args.get("x", 0))))
        y = max(-1.0, min(1.0, float(request.args.get("y", 0))))
    except ValueError:
        x = y = 0.0
    with cam.state_lock:
        spd = cam.speed
    cam.ptz_set(x * spd, y * spd)
    return "", 204


@app.route("/api/<cid>/stop")
@login_required
def stop_route(cid):
    get_cam(cid).ptz_set(0.0, 0.0)
    return "", 204


# ==========================
# SEATS API (giao diện điều khiển — cần đăng nhập)
# ==========================
@app.route("/api/seats")
@login_required
def seats_state():
    return jsonify(SEAT_MON.snapshot())


@app.route("/api/<cid>/seats/positions", methods=["POST"])
@login_required
def seats_positions(cid):
    cam = get_cam(cid)
    data = request.get_json(silent=True) or {}
    try:
        SEAT_MON.set_positions(cid, data.get("seats", []))
    except (KeyError, TypeError, ValueError):
        return jsonify({"status": "error", "message": "Dữ liệu không hợp lệ"}), 400
    cam.view_moved = False      # vừa chỉnh ghế theo góc nhìn hiện tại → coi như đã chuẩn
    return jsonify({"status": "ok"})


@app.route("/api/<cid>/seats/ack", methods=["POST"])
@login_required
def seats_ack(cid):
    get_cam(cid).view_moved = False
    return jsonify({"status": "ok"})


# ==========================
# PUBLIC API cho web điểm danh (Vercel) — có CORS + khoá API
# ==========================
@app.after_request
def add_cors(resp):
    """Chỉ cho phép các domain trong ALLOWED_ORIGINS gọi /api/public/*.
    Gắn cho mọi phản hồi (kể cả 401/404) để trình duyệt đọc được mã lỗi thật."""
    origin = request.headers.get("Origin", "")
    if request.path.startswith("/api/public/") and origin in ALLOWED_ORIGINS:
        resp.headers["Access-Control-Allow-Origin"] = origin
        resp.headers["Vary"] = "Origin"
        resp.headers["Access-Control-Allow-Methods"] = "GET, OPTIONS"
        resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
        resp.headers["Access-Control-Max-Age"] = "600"
    return resp


@app.route("/api/public/seats", methods=["GET", "OPTIONS"])
def public_seats():
    if request.method == "OPTIONS":          # preflight
        return "", 204
    if SEAT_API_KEY:
        sent = request.args.get("key", "")
        # encode() để compare_digest không lỗi khi khoá có ký tự tiếng Việt
        if not hmac.compare_digest(sent.encode("utf-8"), SEAT_API_KEY.encode("utf-8")):
            return jsonify({"status": "error", "message": "Sai khoá API"}), 401
    snap = SEAT_MON.snapshot(with_people=False)
    resp = jsonify({
        "model_ready": snap["model"]["ready"],
        "model_error": snap["model"]["error"],
        "cams": {cid: c["mode"] for cid, c in snap["cams"].items()},   # "ok" | "offline" | "moved"
        "seats": snap["seats"],
        # đếm người (không cần ngồi đúng ghế); None = camera mất kết nối
        "people_count": {cid: c["count"] for cid, c in snap["cams"].items()},
        "people_total": snap["count"]["total"],
        "people_peak": snap["count"]["peak"], "people_peak_at": snap["count"]["peak_at"],
    })
    resp.headers["Cache-Control"] = "no-store"
    return resp


# ==========================
# ĐÁNH GIÁ ĐỘ CHÍNH XÁC NHẬN DIỆN NGƯỜI (trang /eval)
# ==========================
EVAL_HTML = r"""<!DOCTYPE html>
<html lang="vi"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Đánh giá YOLO</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{background:#0d0f14;color:#e2e8f0;font-family:system-ui,sans-serif;padding:16px;max-width:1200px;margin:0 auto}
h1{font-size:18px;margin-bottom:4px} .sub{color:#64748b;font-size:13px;margin-bottom:14px;line-height:1.5}
.bar{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-bottom:12px}
button,select,input{background:#1e2433;border:1px solid #252c3d;color:#e2e8f0;border-radius:7px;padding:8px 12px;font-size:13px}
button{cursor:pointer} button:hover{background:#2a3045} button.pri{background:#2563eb;border-color:#3b82f6}
.wrap{display:grid;grid-template-columns:minmax(0,1fr) 300px;gap:16px}
@media(max-width:800px){.wrap{grid-template-columns:1fr}}
img{width:100%;border-radius:8px;border:1px solid #252c3d;background:#000;display:block}
.card{background:#161a24;border:1px solid #252c3d;border-radius:10px;padding:12px}
.seats label{display:flex;gap:8px;align-items:center;padding:5px 0;font-size:13px;cursor:pointer}
.seats input{width:16px;height:16px}
.res{font-size:13px;margin-top:10px;line-height:1.6}
table{width:100%;border-collapse:collapse;font-size:13px;margin-top:8px}
td,th{border-bottom:1px solid #252c3d;padding:6px 8px;text-align:left} th{color:#64748b;font-weight:500}
.num{text-align:right;font-variant-numeric:tabular-nums}
.ok{color:#4ade80}.bad{color:#f87171}.mut{color:#64748b}
h2{font-size:15px;margin:18px 0 6px}
</style></head><body>
<h1>📊 Đánh giá độ chính xác nhận diện người</h1>
<p class="sub">1) Chọn camera, bấm <b>Chụp khung</b>. 2) Nhìn ảnh, tích các ghế THỰC TẾ có người và đếm tổng số người thật trong ảnh.
3) Bấm <b>Ghi nhận</b>, hệ thống so với YOLO trên đúng khung đó. Khung YOLO bị ẩn khi bạn chấm để không bị ảnh hưởng. Nên chấm ≥ 50 lần ở nhiều tình huống (đủ/vắng người, sáng/tối, người đứng che nhau).</p>
<div class="bar">
  <select id="cam"></select>
  <button class="pri" onclick="freeze()">📸 Chụp khung</button>
  <label class="mut" style="font-size:13px"><input type="checkbox" id="showBox" onchange="loadImg()"> Hiện khung YOLO</label>
  <a href="/" style="margin-left:auto"><button>← Về trang camera</button></a>
</div>
<div class="wrap">
  <div><img id="img" alt="Chưa chụp khung"></div>
  <div class="card">
    <div class="mut" style="font-size:12px;margin-bottom:6px">Ghế THỰC TẾ có người</div>
    <div class="seats" id="seats"><span class="mut">Bấm “Chụp khung” trước.</span></div>
    <div style="margin:10px 0 6px;font-size:13px">Tổng số người thật trong ảnh</div>
    <input type="number" id="ppl" min="0" value="0" style="width:100%">
    <button class="pri" style="width:100%;margin-top:10px" onclick="submitTruth()">✔ Ghi nhận</button>
    <div class="res" id="res"></div>
  </div>
</div>
<h2>Kết quả tổng hợp <button onclick="loadReport()" style="padding:4px 10px;font-size:12px">↻</button></h2>
<div id="report" class="card"><span class="mut">Đang tải…</span></div>
<script>
const CAMS = __CAMS__;
const $ = id => document.getElementById(id);
let FZ = null;
CAMS.forEach(c => $('cam').add(new Option(c.name, c.id)));
const pct = v => v == null ? '–' : (v * 100).toFixed(1) + '%';
const esc = s => String(s).replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));

function loadImg(){
  if (!FZ) return;
  $('img').src = `/api/${FZ.cid}/eval/frame.jpg?boxes=${$('showBox').checked ? 1 : 0}&t=${Date.now()}`;
}
async function freeze(){
  const r = await fetch(`/api/${$('cam').value}/eval/freeze`, {method:'POST'});
  const d = await r.json();
  if (!r.ok) { $('res').innerHTML = `<span class="bad">${esc(d.message)}</span>`; return; }
  FZ = d; $('showBox').checked = false; $('res').innerHTML = ''; $('ppl').value = 0;
  $('seats').innerHTML = d.seats.map(s =>
    `<label><input type="checkbox" value="${esc(s.id)}"> <b>${s.num}.</b> ${esc(s.name)}</label>`).join('');
  loadImg();
}
async function submitTruth(){
  if (!FZ) return;
  const occupied = [...document.querySelectorAll('#seats input:checked')].map(i => i.value);
  const r = await fetch(`/api/${FZ.cid}/eval/truth`, {method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({freeze_id: FZ.id, occupied, people: parseInt($('ppl').value || '0', 10)})});
  const d = await r.json();
  if (!r.ok) { $('res').innerHTML = `<span class="bad">${esc(d.message)}</span>`; return; }
  const diff = d.people_yolo - d.people_true;
  $('res').innerHTML = `Người thật: <b>${d.people_true}</b> · YOLO thấy: <b>${d.people_yolo}</b> `
    + (diff === 0 ? '<span class="ok">✔ khớp</span>' : `<span class="bad">(${diff > 0 ? '+' : ''}${diff})</span>`)
    + '<br>' + (d.wrong.length ? d.wrong.map(w => `<span class="bad">Ghế ${w.num} ${esc(w.name)}: ${w.kind}</span>`).join('<br>')
                               : '<span class="ok">✔ Tất cả ghế đúng</span>');
  $('showBox').checked = true; loadImg();      // chấm xong mới cho xem YOLO
  FZ = null; loadReport();
}
function prfRow(name, m){
  return `<tr><td>${name}</td><td class="num">${m.n}</td><td class="num">${m.tp}</td><td class="num">${m.fp}</td>
    <td class="num">${m.fn}</td><td class="num">${pct(m.precision)}</td><td class="num">${pct(m.recall)}</td>
    <td class="num"><b>${pct(m.f1)}</b></td><td class="num">${pct(m.accuracy)}</td></tr>`;
}
function latRow(name, s){
  return s ? `<tr><td>${name}</td><td class="num">${s.n}</td><td class="num">${s.mean}</td><td class="num">${s.p50}</td>
    <td class="num">${s.p95}</td><td class="num">${s.max}</td></tr>` : `<tr><td>${name}</td><td colspan="5" class="mut">chưa có</td></tr>`;
}
async function loadReport(){
  const d = await (await fetch('/api/eval/report')).json();
  const c = d.people_count, L = d.latency;
  let h = `<div class="mut" style="font-size:12px">Model ${esc(d.config.model)} · imgsz ${d.config.imgsz} · conf ${d.config.conf} · device ${esc(d.config.device)}</div>
  <table><tr><th>Theo ghế</th><th class="num">Số mẫu</th><th class="num">TP</th><th class="num">FP</th><th class="num">FN</th>
  <th class="num">Precision</th><th class="num">Recall</th><th class="num">F1</th><th class="num">Accuracy</th></tr>
  ${prfRow('YOLO tức thời (mọi camera)', d.seat_instant)}
  ${Object.entries(d.seat_instant_per_cam).map(([k, m]) => prfRow('&nbsp;&nbsp;↳ ' + esc(k), m)).join('')}
  ${prfRow('Sau xác nhận 3s', d.seat_confirmed)}</table>
  <table><tr><th>Đếm người (cả khung)</th><th class="num">Số lần</th><th class="num">Thật</th><th class="num">YOLO</th>
  <th class="num">Precision*</th><th class="num">Recall*</th><th class="num">F1*</th><th class="num">MAE</th><th class="num">Đếm đúng</th></tr>
  <tr><td>Tổng</td><td class="num">${c.snapshots}</td><td class="num">${c.people_true}</td><td class="num">${c.people_yolo}</td>
  <td class="num">${pct(c.precision)}</td><td class="num">${pct(c.recall)}</td><td class="num"><b>${pct(c.f1)}</b></td>
  <td class="num">${c.mae ?? '–'}</td><td class="num">${pct(c.exact_match)}</td></tr></table>
  <div class="mut" style="font-size:11px;margin-top:4px">* ước lượng theo số lượng, không xét vị trí. Chấm chính xác theo khung người ở bảng dưới.</div>
  <div id="boxRep"></div>
  <table><tr><th>Độ trễ (ms)</th><th class="num">Số mẫu</th><th class="num">TB</th><th class="num">p50</th><th class="num">p95</th><th class="num">Max</th></tr>
  ${latRow('Suy luận YOLO / khung', L.inference_ms)}
  ${Object.entries(L.scan_cycle_ms).map(([k, s]) => latRow('Chu kỳ quét ' + esc(k), s)).join('')}</table>
  <div class="mut" style="font-size:11px;margin-top:4px">Cộng thêm thời gian xác nhận cố ý: ngồi ${L.sit_confirm_s}s, rời ${L.leave_confirm_s}s.</div>`;
  $('report').innerHTML = h;
  loadBoxes();
}
async function loadBoxes(){
  const d = await (await fetch('/api/eval/boxes?iou=0.5')).json();
  const box = $('boxRep');
  if (!d.ready) {
    box.innerHTML = `<div class="mut" style="font-size:12px;margin-top:12px">Theo khung người (IoU): chưa có nhãn. Vẽ khung người thật cho ảnh trong
      <code>eval/samples/images</code> bằng CVAT/labelImg, xuất định dạng YOLO vào <code>eval/samples/labels</code> rồi bấm ↻.</div>`;
    return;
  }
  const best = d.sweep.reduce((a, b) => b.f1 > a.f1 ? b : a, d.sweep[0]);
  box.innerHTML = `<table><tr><th>Theo khung người (IoU ≥ ${d.iou})</th><th class="num">Ảnh</th><th class="num">Thật</th><th class="num">YOLO</th>
    <th class="num">TP</th><th class="num">FP</th><th class="num">FN</th><th class="num">Precision</th><th class="num">Recall</th>
    <th class="num">F1</th><th class="num">AP50</th></tr>
    <tr><td>Tổng</td><td class="num">${d.images}</td><td class="num">${d.gt}</td><td class="num">${d.pred}</td><td class="num">${d.tp}</td>
    <td class="num">${d.fp}</td><td class="num">${d.fn}</td><td class="num">${pct(d.precision)}</td><td class="num">${pct(d.recall)}</td>
    <td class="num"><b>${pct(d.f1)}</b></td><td class="num">${pct(d.ap)}</td></tr></table>
    <table><tr><th>Ngưỡng conf</th>${d.sweep.map(s => `<th class="num">${s.conf.toFixed(2)}</th>`).join('')}</tr>
    <tr><td>Precision</td>${d.sweep.map(s => `<td class="num">${pct(s.precision)}</td>`).join('')}</tr>
    <tr><td>Recall</td>${d.sweep.map(s => `<td class="num">${pct(s.recall)}</td>`).join('')}</tr>
    <tr><td>F1</td>${d.sweep.map(s => `<td class="num"${s === best ? ' style="color:#4ade80;font-weight:600"' : ''}>${pct(s.f1)}</td>`).join('')}</tr></table>
    <div class="mut" style="font-size:11px;margin-top:4px">F1 cao nhất ở conf ${best.conf.toFixed(2)} (xanh). AP chỉ tính trên các khung có conf ≥ YOLO_CONF lúc chạy.</div>`;
}
loadReport();
</script></body></html>"""


@app.route("/eval")
@login_required
def eval_page():
    cams = json.dumps([{"id": c.id, "name": c.name} for c in CAMERAS.values()])
    return EVAL_HTML.replace("__CAMS__", cams)


@app.route("/api/<cid>/eval/freeze", methods=["POST"])
@login_required
def eval_freeze(cid):
    get_cam(cid)
    if SEAT_MON.model is None:
        return jsonify({"status": "error", "message": "YOLO chưa sẵn sàng"}), 503
    fz = SEAT_MON.freeze(cid)
    if fz is None:
        return jsonify({"status": "error",
                        "message": "Camera chưa theo dõi được (mất kết nối hoặc đã bị xoay)"}), 503
    return jsonify({"id": fz["id"], "cid": cid,
                    "seats": [{"id": s["id"], "num": s["num"], "name": s["name"]} for s in fz["seats"]]})


@app.route("/api/<cid>/eval/frame.jpg")
@login_required
def eval_frame(cid):
    get_cam(cid)
    img = SEAT_MON.draw_frozen(cid, request.args.get("boxes") == "1")
    if img is None:
        abort(404)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    resp = Response(buf.tobytes(), mimetype="image/jpeg")
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.route("/api/<cid>/eval/truth", methods=["POST"])
@login_required
def eval_truth(cid):
    get_cam(cid)
    data = request.get_json(silent=True) or {}
    try:
        people = max(0, int(data.get("people", 0)))
        out = SEAT_MON.record_truth(cid, str(data.get("freeze_id", "")),
                                    data.get("occupied", []), people)
    except (TypeError, ValueError) as e:
        return jsonify({"status": "error", "message": str(e)}), 400
    return jsonify(out)


@app.route("/api/eval/boxes")
@login_required
def eval_boxes_api():
    try:
        thr = min(max(float(request.args.get("iou", 0.5)), 0.05), 0.95)
    except ValueError:
        thr = 0.5
    r = evaluate_boxes(thr)
    return jsonify({"ready": False} if r is None else dict(r, ready=True))


@app.route("/api/eval/report")
@login_required
def eval_report():
    return jsonify(SEAT_MON.eval_report())


# ==========================
# GALLERY (dùng chung, tên file có tiền tố cam1_/cam2_)
# ==========================
@app.route("/snapshots")
@login_required
def list_snapshots():
    return jsonify(sorted(os.listdir(SNAPSHOT_DIR), reverse=True))

@app.route("/snapshots/<filename>")
@login_required
def get_snapshot(filename):
    return send_from_directory(SNAPSHOT_DIR, filename)

@app.route("/snapshots/<filename>/delete", methods=["DELETE"])
@login_required
def delete_snapshot(filename):
    path = os.path.join(SNAPSHOT_DIR, os.path.basename(filename))
    if os.path.exists(path):
        os.remove(path)
        return jsonify({"status": "ok"})
    return jsonify({"status": "error", "message": "Không tìm thấy"}), 404

@app.route("/recordings")
@login_required
def list_recordings():
    return jsonify(sorted(os.listdir(RECORD_DIR), reverse=True))

@app.route("/recordings/<filename>")
@login_required
def get_recording(filename):
    return send_from_directory(RECORD_DIR, filename)

@app.route("/recordings/<filename>/delete", methods=["DELETE"])
@login_required
def delete_recording(filename):
    path = os.path.join(RECORD_DIR, os.path.basename(filename))
    if os.path.exists(path):
        os.remove(path)
        return jsonify({"status": "ok"})
    return jsonify({"status": "error", "message": "Không tìm thấy"}), 404


# ==========================
# MAIN
# ==========================
if __name__ == "__main__":
    if not SEAT_API_KEY:
        print("[config] ⚠ SEAT_API_KEY chưa đặt — /api/public/seats đang mở cho bất kỳ ai biết địa chỉ tunnel")
    print(f"[config] CORS cho phép: {', '.join(sorted(ALLOWED_ORIGINS)) or '(không có)'}")
    try:
        from waitress import serve
        print("[SERVER] Chạy với waitress trên port 5000…")
        # Mỗi tab trình duyệt giữ 2 luồng MJPEG → cần nhiều thread hơn
        serve(app, host="0.0.0.0", port=5000, threads=16,
              channel_timeout=300, cleanup_interval=30)
    except ImportError:
        print("[SERVER] waitress chưa cài — chạy Flask dev server (pip install waitress để mượt hơn)")
        app.run(host="0.0.0.0", port=5000, threaded=True)
