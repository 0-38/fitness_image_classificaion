"""FitVision AI – Z4 전용 Streamlit 분석 앱.
실행: uv run streamlit run app.py
z4/와 results_z4/best.pt를 앱 옆에 배치. 학습은 앱에서 하지 않습니다.
데이터는 Z4 학습 노트북 경로를 우선 탐색하며, 사이드바에서 폴더/ZIP 경로를 직접 지정할 수 있습니다.
관절 및 자세 조건은 분석용이며 분류 모델 입력은 RGB 이미지입니다.
"""


import hashlib
import json
import os
import zipfile
import io
import re
import sys
import time
import calendar as pycalendar
from datetime import date, datetime
from uuid import uuid4
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageEnhance, ImageFont, ImageOps

# =============================================================================
# 1. 경로 설정  ← 폴더 구조가 다르면 여기만 고치기
# =============================================================================
APP_DIR = Path(__file__).resolve().parent
USER_PROJECT = Path(r"G:\내 드라이브\Project\Project_2_CV\Project_organize")

# app.py를 z4_modular 또는 그 하위 폴더에서 실행해도 Z4 모듈을 찾습니다.
Z4_ROOTS = (APP_DIR, APP_DIR.parent, APP_DIR / "z4_modular",
            APP_DIR.parent / "z4_modular", USER_PROJECT / "z4_modular")
Z4_DIR = next((p for p in Z4_ROOTS if (p / "z4" / "config.py").is_file()), APP_DIR)
if str(Z4_DIR) not in sys.path:
    sys.path.insert(0, str(Z4_DIR))
from z4.config import Z4, CLASS_NAMES, IMAGENET_MEAN, IMAGENET_STD, PAD_RGB

Z4_OUT = Z4_DIR / "results_z4"
Z4_WEIGHTS = Z4_OUT / "best.pt"
APP_OUT = Z4_DIR / "outputs_app"
YOLO_POSE = "yolov8n-pose.pt"

# run_z4.ipynb에서 사용하는 ../Project_2.1_CV/fitness_re_dataset 우선.
# 데이터셋이 실제로 다른 곳에 있으면 사이드바에서 직접 지정할 수 있습니다.
DATASET_NAMES = ("fitness_re_dataset", "fitness_re_dataset.zip")


def data_candidates():
    roots = (Z4_DIR.parent / "Project_2.1_CV", USER_PROJECT / "Project_2.1_CV",
             USER_PROJECT.parent / "Project_2.1_CV", Z4_DIR.parent.parent / "Project_2.1_CV",
             Z4_DIR, APP_DIR, Z4_DIR.parent, APP_DIR.parent, USER_PROJECT,
             USER_PROJECT.parent, Z4_DIR.parent.parent, Path.cwd())
    return list(dict.fromkeys(root / name for root in roots for name in DATASET_NAMES))


def find_data_path():
    override = os.environ.get("FITNESS_DATA_PATH", "").strip().strip('"')
    if override:
        return Path(override).expanduser()
    candidates = data_candidates()
    for p in candidates:
        if p.is_dir() and (p / "metadata.csv").is_file():
            return p
        if p.is_file() and p.suffix.lower() == ".zip":
            try:
                with zipfile.ZipFile(p) as z:
                    if any(n.rsplit("/", 1)[-1] == "metadata.csv" for n in z.namelist()):
                        return p
            except (OSError, zipfile.BadZipFile):
                continue
    return candidates[0]


DATA_PATH = find_data_path()


def active_data_path():
    return Path(st.session_state.get("fitness_data_path", str(DATA_PATH))).expanduser()


try:
    import plotly.express as px
    import plotly.graph_objects as go
    px.defaults.color_discrete_sequence = ["#2455A6", "#7D9DC7", "#364C68", "#4D91E8", "#8291A6", "#173459", "#B0C6E5", "#346CB8", "#A6AFBC", "#496583", "#629DC8", "#203E73"]
    px.defaults.color_continuous_scale = ["#F1F5F9", "#A6C5EE", "#477FC7", "#153B78"]
except ImportError:
    px = go = None

# =============================================================================
# 2. 관절 정의 (keypoints.csv의 24개 관절. 앞 17개는 COCO 순서 = YOLO Pose와 같음)
# =============================================================================
JOINTS = ["Nose", "Left Eye", "Right Eye", "Left Ear", "Right Ear",
          "Left Shoulder", "Right Shoulder", "Left Elbow", "Right Elbow", "Left Wrist", "Right Wrist",
          "Left Hip", "Right Hip", "Left Knee", "Right Knee", "Left Ankle", "Right Ankle",
          "Neck", "Left Palm", "Right Palm", "Back", "Waist", "Left Foot", "Right Foot"]
J = {n: i for i, n in enumerate(JOINTS)}
JOINT_KO = {"Nose": "코", "Left Eye": "왼눈", "Right Eye": "오른눈", "Left Ear": "왼귀", "Right Ear": "오른귀",
            "Left Shoulder": "왼어깨", "Right Shoulder": "오른어깨", "Left Elbow": "왼팔꿈치", "Right Elbow": "오른팔꿈치",
            "Left Wrist": "왼손목", "Right Wrist": "오른손목", "Left Hip": "왼골반", "Right Hip": "오른골반",
            "Left Knee": "왼무릎", "Right Knee": "오른무릎", "Left Ankle": "왼발목", "Right Ankle": "오른발목",
            "Neck": "목", "Left Palm": "왼손바닥", "Right Palm": "오른손바닥", "Back": "등", "Waist": "허리",
            "Left Foot": "왼발", "Right Foot": "오른발"}
PART_JOINTS = {
    "머리": ["Nose", "Left Eye", "Right Eye", "Left Ear", "Right Ear"],
    "상체": ["Neck", "Left Shoulder", "Right Shoulder"],
    "팔": ["Left Elbow", "Right Elbow", "Left Wrist", "Right Wrist", "Left Palm", "Right Palm"],
    "몸통": ["Back", "Waist"],
    "골반": ["Left Hip", "Right Hip"],
    "하체": ["Left Knee", "Right Knee", "Left Ankle", "Right Ankle", "Left Foot", "Right Foot"],
}
PART_OF = {j: p for p, js in PART_JOINTS.items() for j in js}
PART_COLOR = {"머리": "#CBD5E1", "상체": "#60A5FA", "팔": "#2563EB", "몸통": "#93C5FD", "골반": "#64748B", "하체": "#1E40AF"}
EDGES = [("Nose", "Left Eye"), ("Nose", "Right Eye"), ("Left Eye", "Left Ear"), ("Right Eye", "Right Ear"),
         ("Nose", "Neck"), ("Neck", "Left Shoulder"), ("Neck", "Right Shoulder"),
         ("Left Shoulder", "Left Elbow"), ("Left Elbow", "Left Wrist"), ("Left Wrist", "Left Palm"),
         ("Right Shoulder", "Right Elbow"), ("Right Elbow", "Right Wrist"), ("Right Wrist", "Right Palm"),
         ("Neck", "Back"), ("Back", "Waist"), ("Left Shoulder", "Left Hip"), ("Right Shoulder", "Right Hip"),
         ("Waist", "Left Hip"), ("Waist", "Right Hip"), ("Left Hip", "Right Hip"),
         ("Left Hip", "Left Knee"), ("Left Knee", "Left Ankle"), ("Left Ankle", "Left Foot"),
         ("Right Hip", "Right Knee"), ("Right Knee", "Right Ankle"), ("Right Ankle", "Right Foot")]

# 관절 각도: (끝점, 꼭짓점, 끝점)
ANGLES = {
    "왼쪽 팔꿈치": ("Left Shoulder", "Left Elbow", "Left Wrist"),
    "오른쪽 팔꿈치": ("Right Shoulder", "Right Elbow", "Right Wrist"),
    "왼쪽 무릎": ("Left Hip", "Left Knee", "Left Ankle"),
    "오른쪽 무릎": ("Right Hip", "Right Knee", "Right Ankle"),
    "왼쪽 골반": ("Left Shoulder", "Left Hip", "Left Knee"),
    "오른쪽 골반": ("Right Shoulder", "Right Hip", "Right Knee"),
    "왼쪽 어깨": ("Left Elbow", "Left Shoulder", "Left Hip"),
    "오른쪽 어깨": ("Right Elbow", "Right Shoulder", "Right Hip"),
}
# 운동별 관절 특징 (Page 5). 거리는 몸통 길이(어깨 중심~골반 중심)로 나눠 사람 크기 영향을 줄인다
FEATURES = {
    "elbow_angle": "팔꿈치 각도 (좌우 평균, °)",
    "knee_angle": "무릎 각도 (좌우 평균, °)",
    "hip_angle": "골반 각도 (좌우 평균, °)",
    "shoulder_angle": "어깨 각도 (좌우 평균, °)",
    "trunk_tilt": "몸통 기울기 (0°=수직, 90°=수평)",
    "wrist_dist": "양 손목 거리 (÷몸통)",
    "ankle_dist": "양 발목 거리 (÷몸통)",
    "wrist_hip_dist": "손목–골반 거리 (좌우 평균, ÷몸통)",
    "wrist_rel_y": "손목 높이 − 어깨 높이 (÷몸통, +면 손목이 아래)",
}
# 관절 기반 ROI (Page 4)
ROI_JOINTS = {
    "손목": ["Left Wrist", "Right Wrist", "Left Elbow", "Right Elbow", "Left Palm", "Right Palm"],
    "허리": ["Waist", "Back", "Left Hip", "Right Hip"],
    "무릎": ["Left Hip", "Right Hip", "Left Knee", "Right Knee", "Left Ankle", "Right Ankle"],
    "상체": ["Left Shoulder", "Right Shoulder", "Left Elbow", "Right Elbow", "Left Wrist", "Right Wrist",
             "Left Hip", "Right Hip"],
    "전신 (관절 전체)": JOINTS,
    "전신 (사람 박스: Faster R-CNN)": None,
}
PAD_FILL = PAD_RGB
UNSURE_GAP = 0.2       # Top-1과 Top-2 차이가 이보다 작으면 주의 (임시값)
MIN_BOX = 16

# 운동 기록용: 운동명을 주요 자극 부위로 단순 매핑
REGION_LABELS = ["어깨", "팔", "등", "코어", "하체"]
EXERCISE_REGION_WEIGHTS = {
    "Y - Exercise": {"어깨": 1.0, "팔": 0.4},
    "니푸쉬업": {"어깨": 0.9, "팔": 0.7, "코어": 0.2},
    "덤벨 벤트오버 로우": {"등": 1.0, "어깨": 0.6, "팔": 0.4},
    "딥스": {"어깨": 0.9, "팔": 0.8, "코어": 0.2},
    "라잉 레그 레이즈": {"코어": 1.0, "하체": 0.5},
    "랫풀 다운": {"등": 1.0, "어깨": 0.8, "팔": 0.5},
    "로잉머신": {"등": 0.9, "하체": 0.6, "팔": 0.4},
    "바벨 데드리프트": {"하체": 1.0, "등": 0.8, "코어": 0.4},
    "바벨 런지": {"하체": 1.0, "코어": 0.3},
    "바벨 로우": {"등": 1.0, "어깨": 0.7, "팔": 0.4},
    "바이시클 크런치": {"코어": 1.0, "하체": 0.3},
    "케이블 크런치": {"코어": 1.0},
}

EXERCISE_LOG_COLUMNS = ["log_id", "date", "exercise", "body_focus", "source", "image_id", "confidence", "memo", "created_at"]
LOG_FILE = APP_OUT / "exercise_calendar_log.csv"
PAGE_HELP = {
    "1. 홈": "앱 전체 기능과 데이터 상태를 한눈에 보는 시작 화면",
    "2. 운동 분류 & 기록": "이미지를 분류하고 날짜별 운동 기록을 달력에 저장",
    "3. 스켈레톤 보기": "관절 좌표와 스켈레톤을 확인",
    "4. ROI 실험": "크롭과 밝기/회전 변화에 대한 예측 반응 확인",
    "5. 자세 특징": "각도·거리 기반 특징 분포 비교",
    "6. 자세 조건": "조건별 정분류/오분류 경향 확인",
    "7. Grad-CAM": "모델이 집중한 이미지 영역 확인",
    "8. 성능 보기": "학습 성능과 혼동행렬 확인",
}

# =============================================================================
# 3. 데이터 불러오기 (Z4 독립 로더)
# =============================================================================
class DataSource:
    """Z4 데이터 폴더 또는 ZIP (최상위 폴더가 감싸는 구조도 지원)."""
    def __init__(self, path):
        self.path = path
        self.zip = zipfile.ZipFile(path) if path.is_file() else None
        self.prefix = ""
        if self.zip:
            names = self.zip.namelist()
            matches = [n for n in names if n.rsplit("/", 1)[-1] == "metadata.csv"]
            if len(matches) != 1:
                raise ValueError("ZIP에 metadata.csv가 하나 있어야 합니다.")
            self.prefix = matches[0][:-len("metadata.csv")]
            self.names = set(names)

    def exists(self, name):
        return self.prefix + name in self.names if self.zip else (self.path / name).is_file()

    def read(self, name):
        return self.zip.read(self.prefix + name) if self.zip else (self.path / name).read_bytes()

    def open_image(self, name):
        with Image.open(io.BytesIO(self.read(name))) as im:
            return im.convert("RGB")


def read_table(src, name):
    if src is not None and src.exists(name):
        return pd.read_csv(io.BytesIO(src.read(name)), encoding="utf-8-sig")
    if name == "metadata.csv":
        raise FileNotFoundError("선택한 데이터셋에 metadata.csv가 없습니다.")
    for root in (Z4_DIR, APP_DIR):
        if (root / name).is_file():
            return pd.read_csv(root / name, encoding="utf-8-sig")
    raise FileNotFoundError(f"{name}: 데이터셋 또는 {Z4_DIR}에 없음")


def load_data():
    return _load_data(str(active_data_path()))


@st.cache_resource(show_spinner="데이터와 관절 정보 불러오는 중…")
def _load_data(data_path):
    path = Path(data_path)
    D = dict(src=None, meta=None, class_names=list(CLASS_NAMES), kps={}, kp_raw=None, kp_status={}, cond=None, msgs=[])
    try:
        if not path.exists():
            raise FileNotFoundError(f"데이터 경로가 없습니다: {path}")
        src = DataSource(path)
        meta = read_table(src, "metadata.csv")
        meta["target_id"] = pd.to_numeric(meta["target_id"], errors="raise").astype(int)
        if not meta["target_id"].isin(range(len(CLASS_NAMES))).all():
            raise ValueError("metadata의 target_id가 Z4 클래스 범위를 벗어납니다.")
        if not meta["exercise"].eq(meta["target_id"].map(dict(enumerate(CLASS_NAMES)))).all():
            raise ValueError("metadata의 운동 이름/번호가 Z4 클래스 순서와 다릅니다.")
        meta["rel_path"] = meta["image_path"].astype(str).str.replace("\\", "/", regex=False)
        exists = meta["rel_path"].map(src.exists)
        if not exists.all():
            D["msgs"].append(f"이미지 파일이 없는 {int((~exists).sum())}행 제외")
        meta = meta[exists].reset_index(drop=True)
        if meta.empty:
            raise ValueError("metadata.csv에 연결된 이미지가 없습니다. image_path와 실제 images 폴더 위치를 확인하세요.")
        for key in ("person_id", "clip_id"):
            if (meta.groupby(key)["split"].nunique() > 1).any():
                raise ValueError(f"{key} 분할 누수 발견")
        D.update(src=src, meta=meta)
    except Exception as e:
        D["msgs"].append(f"데이터셋을 사용할 수 없음: {e}")
    src = D["src"]
    try:
        cm = read_table(src, "class_mapping.csv").sort_values("target_id")
        if cm["target_id"].tolist() != list(range(len(CLASS_NAMES))) or cm["exercise"].tolist() != list(CLASS_NAMES):
            D["msgs"].append("class_mapping.csv 불일치: 모델 표시에는 Z4의 고정 클래스 순서를 사용합니다.")
    except Exception as e:
        D["msgs"].append(f"class_mapping.csv 확인 불가: {e} (Z4 클래스 순서 사용)")
    try:
        raw = read_table(src, "keypoints.csv")
        D["kp_raw"] = raw
        valid = raw[raw["point_status"].eq("ok")] if "point_status" in raw else raw
        for iid, group in valid.groupby("image_id", sort=False):
            xy = group.drop_duplicates("joint_name").set_index("joint_name").reindex(JOINTS)[["x_resized_estimate", "y_resized_estimate"]].to_numpy(dtype=float)
            xy[~np.isfinite(xy).all(axis=1)] = np.nan
            D["kps"][iid] = xy if np.isfinite(xy).any() else None
        if "coordinate_status" in raw:
            D["kp_status"] = raw.groupby("image_id")["coordinate_status"].agg(lambda x: ", ".join(sorted(set(x.dropna().astype(str))))).to_dict()
    except Exception as e:
        D["msgs"].append(f"keypoints.csv 읽기 실패: {e}")
    try:
        cond = read_table(src, "pose_conditions.csv")
        values = cond["condition_value_bool"].astype(str).str.strip().str.lower()
        cond = cond[values.isin(["true", "1", "1.0", "false", "0", "0.0"])].copy()
        cond["condition_true"] = values.loc[cond.index].isin(["true", "1", "1.0"])
        D["cond"] = cond
    except Exception as e:
        D["msgs"].append(f"pose_conditions.csv 읽기 실패: {e}")
    return D


def cname(i):
    names = load_data()["class_names"]
    return f"{int(i)} {names[int(i)]}" if names and 0 <= int(i) < len(names) else str(i)


def open_dataset_image(rel_path):
    return load_data()["src"].open_image(rel_path).convert("RGB")


# =============================================================================
# 4. 모델 목록 · 불러오기 · 전처리 · 추론
# =============================================================================
def read_summary():
    p = Z4_OUT / "summary.json"
    return json.loads(p.read_text(encoding="utf-8-sig")) if p.exists() else {}


def fixed_model():
    """모든 분석에서 동일한 Z4 가중치만 사용."""
    return dict(key="z4", name="Z4", path=Z4_WEIGHTS, out=Z4_OUT,
                size=Z4.img_size, short="Z4", label="Z4 · ResNet18 Full Fine-tuning (EMA)")


def model_registry():
    return {"z4": fixed_model()} if Z4_WEIGHTS.is_file() else {}


@st.cache_resource(show_spinner=False)
def get_device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@st.cache_resource(show_spinner="Z4 모델 가중치 불러오는 중…")
def load_model(key, weight_mtime=None):
    from z4.model import load_plain_resnet18
    if key != "z4" or not Z4_WEIGHTS.is_file():
        raise FileNotFoundError(f"Z4 가중치 필요: {Z4_WEIGHTS}")
    return load_plain_resnet18(Z4_WEIGHTS, get_device())


@st.cache_resource(show_spinner="사람 검출 모델(Faster R-CNN) 불러오는 중… (처음엔 다운로드)")
def load_frcnn():
    from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights, fasterrcnn_resnet50_fpn
    return fasterrcnn_resnet50_fpn(weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT).to(get_device()).eval()


def detect_person(img, score=Z4.person_score):
    """Faster R-CNN으로 가장 큰 사람 박스 (팀원 Z4·R0와 같은 기준: 점수 0.7 초과)"""
    import torch
    from torchvision.transforms.functional import to_tensor
    with torch.no_grad():
        o = load_frcnn()([to_tensor(img).to(get_device())])[0]
    keep = (o["labels"] == 1) & (o["scores"] > score)
    b = o["boxes"][keep].cpu().numpy()
    if not len(b):
        return None
    j = int(((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])).argmax())
    return tuple(float(v) for v in b[j])


@st.cache_resource(show_spinner="YOLO Pose 불러오는 중… (처음엔 다운로드)")
def load_yolo():
    try:
        from ultralytics import YOLO
    except ImportError:
        return None
    return YOLO(YOLO_POSE)


def yolo_keypoints(img, conf=0.3):
    """YOLO Pose(COCO 17점) → 24점 배열. 목·허리·등은 주변 관절로 추정한 값(est)이고 손바닥·발은 없음"""
    yolo = load_yolo()
    if yolo is None:
        return None, set(), "ultralytics 미설치"
    r = yolo(img, verbose=False)[0]
    if r.keypoints is None or len(r.boxes) == 0:
        return None, set(), "사람을 못 찾음"
    b = r.boxes.xyxy.cpu().numpy()
    j = int(((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])).argmax())
    xy = r.keypoints.xy[j].cpu().numpy().astype(float)
    c = r.keypoints.conf[j].cpu().numpy() if r.keypoints.conf is not None else np.ones(17)
    xy[c < conf] = np.nan
    kp = np.full((24, 2), np.nan)
    kp[:17] = xy
    est = set()
    for name, a, b2 in (("Neck", "Left Shoulder", "Right Shoulder"), ("Waist", "Left Hip", "Right Hip")):
        m = _mid(kp, a, b2)
        if not np.isnan(m).any():
            kp[J[name]] = m
            est.add(name)
    if {"Neck", "Waist"} <= est:
        kp[J["Back"]] = (kp[J["Neck"]] + kp[J["Waist"]]) / 2
        est.add("Back")
    return kp, est, "YOLO Pose"


def person_box(e, ctx):
    """학습 당시 저장된 박스 우선. 미검출(None)도 원본 사용으로 유지."""
    if ctx["mode"] == "dataset":
        boxes = saved_person_boxes()
        if ctx["image_id"] in boxes:
            box = boxes[ctx["image_id"]]
            return box, "Z4 person_boxes.csv" if box is not None else "Z4 저장 미검출 → 원본 전체"
    box = detect_person(ctx["img"])
    return box, "Faster R-CNN 실시간 검출" if box is not None else "사람 미검출 → 원본 전체"


@st.cache_resource(show_spinner=False)
def saved_person_boxes():
    p = Z4_OUT / "person_boxes.csv"
    if not p.exists():
        return {}
    from z4.person_boxes import load_boxes
    return load_boxes(p)


def crop_region(size, box, margin):
    """Z4 crop_person과 같은 계산으로 잘라낼 영역 (L, T, R, B)"""
    W, H = size
    if box is None:
        return 0, 0, W, H
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    return (max(0, round(x1 - w * margin)), max(0, round(y1 - h * margin)),
            min(W, round(x2 + w * margin)), min(H, round(y2 + h * margin)))


def letterbox_geom(region, S):
    L, T, R, B = region
    cw, ch = R - L, B - T
    s = S / max(cw, ch)
    nw, nh = round(cw * s), round(ch * s)
    return L, T, np.array([nw / cw, nh / ch]), (S - nw) // 2, (S - nh) // 2


def to_input_coords(pts, geom):
    """원본 좌표 → 모델 입력 이미지 좌표"""
    if pts is None:
        return None
    L, T, s, ox, oy = geom
    return (np.asarray(pts, float) - [L, T]) * s + [ox, oy]


def denorm_to_pil(x):
    a = x.detach().cpu().numpy().transpose(1, 2, 0) * IMAGENET_STD + IMAGENET_MEAN
    return Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))


@st.cache_resource(show_spinner=False)
def z4_eval_transform():
    from z4.data import build_transforms
    return build_transforms(Z4)[0]


def final_transform(e):
    return z4_eval_transform()


def prepare_input(e, img, box):
    from z4.data import crop_person, Letterbox
    region = crop_region(img.size, box, Z4.person_margin)
    crop = crop_person(img, box, Z4.person_margin)
    x = final_transform(e)(crop)
    shown = Letterbox(Z4.img_size)(crop)
    return x, shown, letterbox_geom(region, Z4.img_size), False


def infer(e, x):
    """softmax 확률(12,)과 추론 시간(ms)"""
    import torch
    model, dev = load_model(e["key"], Z4_WEIGHTS.stat().st_mtime_ns), get_device()
    with torch.no_grad():
        xb = x.unsqueeze(0).to(dev)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        logits = model(xb)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000
    return torch.softmax(logits.float(), 1)[0].cpu().numpy(), ms


def run_model(e, ctx):
    """선택한 이미지 한 장을 모델의 원래 전처리로 추론 (결과는 session_state에 캐시)"""
    cache = st.session_state.setdefault("pred_cache", {})
    k = (e["key"], ctx["key"], Z4_WEIGHTS.stat().st_mtime_ns, str(active_data_path()))
    if k not in cache:
        box, how = person_box(e, ctx)
        x, shown, geom, approx = prepare_input(e, ctx["img"], box)
        prob, ms = infer(e, x)
        cache[k] = dict(prob=prob, ms=ms, x=x, shown=shown, geom=geom, approx=approx, box=box, how=how)
    return cache[k]


def gradcam(e, x, cls):
    """Grad-CAM: layer4 출력의 기울기 평균을 가중치로 써서 활성화 지도를 만든다 (0~1, 입력 크기)"""
    import torch
    import torch.nn.functional as F
    model, dev = load_model(e["key"], Z4_WEIGHTS.stat().st_mtime_ns), get_device()
    store = {}

    def hook(_m, _i, out):
        out.retain_grad()
        store["a"] = out

    h = model.layer4.register_forward_hook(hook)
    try:
        with torch.enable_grad():
            xb = x.unsqueeze(0).to(dev).requires_grad_(True)   # FE 모델처럼 백본이 고정돼도 기울기가 흐르게
            model.zero_grad(set_to_none=True)
            logits = model(xb)
            logits[0, cls].backward()
    finally:
        h.remove()
    a, g = store["a"], store["a"].grad
    cam = F.relu((g.mean((2, 3), keepdim=True) * a).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = cam - cam.min()
    cam = (cam / cam.max()).detach().cpu().numpy() if cam.max() > 0 else cam.detach().cpu().numpy()
    model.zero_grad(set_to_none=True)
    return cam, torch.softmax(logits.detach().float(), 1)[0].cpu().numpy()


def heat_overlay(base, cam, alpha=0.45):
    from matplotlib import colormaps
    heat = Image.fromarray((colormaps["coolwarm"](cam)[..., :3] * 255).astype(np.uint8)).resize(base.size)
    return heat, Image.blend(base.convert("RGB"), heat, alpha)


# =============================================================================
# 5. val 예측 파일 (오분류 분석용)
# =============================================================================
def _slug(s):
    return re.sub(r"[^0-9A-Za-z_.+-]", "_", s)


def generated_preds_path():
    token = hashlib.sha256(str(active_data_path().resolve()).encode("utf-8")).hexdigest()[:12]
    return APP_OUT / "preds" / f"z4_val_{token}.csv"


def preds_file(e):
    p = generated_preds_path()
    if p.exists() and (not Z4_WEIGHTS.exists() or p.stat().st_mtime >= Z4_WEIGHTS.stat().st_mtime):
        return p
    p = Z4_OUT / "val_predictions.csv"
    return p if p.exists() else None


@st.cache_data(show_spinner=False)
def _read_preds(path, mtime):
    d = pd.read_csv(path).rename(columns={"pred_id": "pred", "confidence": "prob_pred"})
    d["correct"] = d["pred"].eq(d["target_id"])
    if "prob_true" not in d:
        d["prob_true"] = np.nan
        correct = d["correct"]
        d.loc[correct, "prob_true"] = d.loc[correct, "prob_pred"]
    return d


def load_preds(e):
    p = preds_file(e)
    return None if p is None else _read_preds(str(p), p.stat().st_mtime)


def make_val_preds(e):
    """val 전체를 이 모델의 원래 전처리로 추론해 outputs_app/preds에 저장 (결과 파일이 없는 모델용)"""
    D = load_data()
    val = D["meta"][D["meta"]["split"] == "val"].reset_index(drop=True)
    if val.empty:
        st.warning("val 이미지가 없습니다.")
        return None
    bar = st.progress(0.0, text="val 예측 만드는 중…")
    rows = []
    for i, r in enumerate(val.itertuples()):
        ctx = dict(mode="dataset", key=f"ds:{r.image_id}", image_id=r.image_id,
                   img=open_dataset_image(r.rel_path), kp=D["kps"].get(r.image_id))
        box, _ = person_box(e, ctx)
        x, _, _, _ = prepare_input(e, ctx["img"], box)
        prob, _ = infer(e, x)
        rows.append(dict(image_id=r.image_id, target_id=r.target_id, pred=int(prob.argmax()),
                         prob_pred=float(prob.max()), prob_true=float(prob[r.target_id])))
        if i % 20 == 0:
            bar.progress((i + 1) / len(val), text=f"val 예측 만드는 중… {i + 1}/{len(val)}")
    bar.empty()
    out = val.merge(pd.DataFrame(rows), on=["image_id", "target_id"])
    out["correct"] = out["pred"] == out["target_id"]
    (APP_OUT / "preds").mkdir(parents=True, exist_ok=True)
    out.to_csv(generated_preds_path(), index=False, encoding="utf-8-sig")
    _read_preds.clear()
    return out


def preds_or_button(e, where):
    p = load_preds(e)
    if p is not None:
        if p["prob_true"].isna().any():
            st.caption("Z4 저장 예측에는 오분류 이미지의 정답 클래스 확률이 없습니다. 해당 값을 포함한 분석은 재추론 후 가능합니다.")
            if Z4_WEIGHTS.exists() and load_data()["meta"] is not None and st.button("정답 확률 포함 val 재추론", key=f"refresh_{where}"):
                return make_val_preds(e)
        return p
    st.info("results_z4/val_predictions.csv가 없습니다.")
    if Z4_WEIGHTS.exists() and load_data()["meta"] is not None:
        if st.button("val 예측 만들기", key=f"mk_{where}"):
            return make_val_preds(e)
    else:
        st.caption("val 예측 생성에는 데이터셋과 best.pt가 필요합니다.")
    return None


def unsure_threshold(e):
    """val 예측 기준 불확실성 임계값: 확률이 t 미만인 val 사진(20장 이상)의 정확도가 80% 미만이 되는 가장 큰 t"""
    p = load_preds(e)
    if p is None or "prob_pred" not in p:
        return 0.6, "임시값 0.60 (val 예측 파일 없음)"
    best = None
    for t in np.round(np.arange(0.30, 0.96, 0.05), 2):
        sub = p[p["prob_pred"] < t]
        if len(sub) >= 20 and sub["correct"].mean() < 0.8:
            best = (t, len(sub), sub["correct"].mean())
    if best is None:
        return 0.5, "0.50 (val에서 정확도 80% 미만인 저확률 구간이 없음)"
    t, n, acc = best
    return float(t), f"val 기준 {t:.2f} (확률 {t:.2f} 미만 val {n}장의 정확도 {acc:.0%})"


# =============================================================================
# 6. 관절 계산 (각도 · 거리 · 특징)
# =============================================================================
def _pt(kp, name):
    return kp[J[name]] if kp is not None else np.array([np.nan, np.nan])


def _mid(kp, a, b):
    pa, pb = _pt(kp, a), _pt(kp, b)
    if np.isnan(pa).any():
        return pb
    if np.isnan(pb).any():
        return pa
    return (pa + pb) / 2


def angle3(a, b, c):
    """세 점 a-b-c에서 b의 2D 각도(°). 벡터 내적 이용, 점이 없으면 NaN"""
    v1, v2 = np.asarray(a) - b, np.asarray(c) - b
    n = np.linalg.norm(v1) * np.linalg.norm(v2)
    if np.isnan(n) or n < 1e-6:
        return np.nan
    return float(np.degrees(np.arccos(np.clip(np.dot(v1, v2) / n, -1, 1))))


def trunk_tilt(kp):
    """골반 중심→어깨 중심 벡터가 수직(위쪽)과 이루는 각 (0°=서 있음, 90°=수평)"""
    sh = _mid(kp, "Left Shoulder", "Right Shoulder")
    if np.isnan(sh).any():
        sh = _pt(kp, "Neck")
    hp = _mid(kp, "Left Hip", "Right Hip")
    if np.isnan(hp).any():
        hp = _pt(kp, "Waist")
    v = sh - hp
    if np.isnan(v).any() or np.linalg.norm(v) < 1e-6:
        return np.nan
    return float(np.degrees(np.arctan2(abs(v[0]), -v[1])))


def torso_len(kp):
    sh = _mid(kp, "Left Shoulder", "Right Shoulder")
    hp = _mid(kp, "Left Hip", "Right Hip")
    d = float(np.linalg.norm(sh - hp))
    return d if d > 1 else np.nan


def joint_angles(kp):
    out = {k: angle3(_pt(kp, a), _pt(kp, b), _pt(kp, c)) for k, (a, b, c) in ANGLES.items()}
    out["몸통 기울기"] = trunk_tilt(kp)
    return out


def _dist(kp, a, b):
    return float(np.linalg.norm(_pt(kp, a) - _pt(kp, b)))


def body_features(kp):
    """한 장의 관절(24,2)로 Page 5 특징 계산"""
    ang = joint_angles(kp)
    t = torso_len(kp)
    with np.errstate(all="ignore"):
        wr = np.nanmean([_pt(kp, "Left Wrist")[1], _pt(kp, "Right Wrist")[1]])
        sh = np.nanmean([_pt(kp, "Left Shoulder")[1], _pt(kp, "Right Shoulder")[1]])
        return {
            "elbow_angle": np.nanmean([ang["왼쪽 팔꿈치"], ang["오른쪽 팔꿈치"]]),
            "knee_angle": np.nanmean([ang["왼쪽 무릎"], ang["오른쪽 무릎"]]),
            "hip_angle": np.nanmean([ang["왼쪽 골반"], ang["오른쪽 골반"]]),
            "shoulder_angle": np.nanmean([ang["왼쪽 어깨"], ang["오른쪽 어깨"]]),
            "trunk_tilt": ang["몸통 기울기"],
            "wrist_dist": _dist(kp, "Left Wrist", "Right Wrist") / t,
            "ankle_dist": _dist(kp, "Left Ankle", "Right Ankle") / t,
            "wrist_hip_dist": np.nanmean([_dist(kp, "Left Wrist", "Left Hip"), _dist(kp, "Right Wrist", "Right Hip")]) / t,
            "wrist_rel_y": (wr - sh) / t,
        }


@st.cache_data(show_spinner="전체 이미지의 관절 특징 계산 중…")
def feature_table(n_images, data_path):
    import warnings
    D = _load_data(data_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        rows = [dict(image_id=i, **body_features(a)) for i, a in D["kps"].items() if a is not None]
    f = pd.DataFrame(rows)
    keep = [c for c in ("image_id", "split", "target_id", "exercise", "camera", "frame_no", "clip_id") if c in D["meta"]]
    return D["meta"][keep].merge(f, on="image_id", how="inner")


def distance_table(kp):
    t = torso_len(kp)
    pairs = [("양 손목", "Left Wrist", "Right Wrist"), ("양 발목", "Left Ankle", "Right Ankle"),
             ("어깨 너비", "Left Shoulder", "Right Shoulder"), ("골반 너비", "Left Hip", "Right Hip"),
             ("왼손목–왼골반", "Left Wrist", "Left Hip"), ("오른손목–오른골반", "Right Wrist", "Right Hip"),
             ("왼손목–왼어깨", "Left Wrist", "Left Shoulder"), ("오른손목–오른어깨", "Right Wrist", "Right Shoulder")]
    rows = [dict(구간=n, 거리_px=round(_dist(kp, a, b), 1), 몸통대비=round(_dist(kp, a, b) / t, 2)) for n, a, b in pairs]
    rows.append(dict(구간="몸통 길이 (어깨 중심–골반 중심, 기준)", 거리_px=round(t, 1) if not np.isnan(t) else np.nan, 몸통대비=1.0))
    return pd.DataFrame(rows)


# =============================================================================
# 7. 그리기 (Skeleton · 박스)
# =============================================================================
def _font(size=13):
    for f in ("malgun.ttf", "C:/Windows/Fonts/malgun.ttf", "NanumGothic.ttf", "AppleGothic.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_pose(img, kp=None, parts=None, names=False, est=(), boxes=(), width=760, show_kp=True, show_skel=True):
    """이미지 위에 관절점 · Skeleton · 박스를 그린다. est(추정 관절)는 속이 빈 원으로 표시"""
    img = img.convert("RGB")
    sc = width / img.width
    canvas = img.resize((width, max(1, round(img.height * sc))), Image.Resampling.BILINEAR)
    d = ImageDraw.Draw(canvas)
    parts = set(PART_JOINTS if parts is None else parts)
    if kp is not None:
        p = np.asarray(kp, float) * sc
        ok = {n: (PART_OF[n] in parts and not np.isnan(p[J[n]]).any()) for n in JOINTS}
        if show_skel:
            for a, b in EDGES:
                if ok[a] and ok[b]:
                    d.line([tuple(p[J[a]]), tuple(p[J[b]])], fill=PART_COLOR[PART_OF[a]], width=3)
        if show_kp:
            f = _font(13)
            for n in JOINTS:
                if not ok[n]:
                    continue
                x, y = p[J[n]]
                col = PART_COLOR[PART_OF[n]]
                if n in est:
                    d.ellipse([x - 5, y - 5, x + 5, y + 5], outline=col, width=2)
                else:
                    d.ellipse([x - 4, y - 4, x + 4, y + 4], fill=col, outline="white")
                if names:
                    d.text((x + 6, y - 7), JOINT_KO[n] + ("*" if n in est else ""), fill="white", font=f,
                           stroke_width=2, stroke_fill="black")
    for box, col, label in boxes:
        if box is None:
            continue
        x1, y1, x2, y2 = [v * sc for v in box]
        d.rectangle([x1, y1, x2, y2], outline=col, width=3)
        if label:
            d.text((x1 + 4, y1 + 3), label, fill="white", font=_font(14), stroke_width=2, stroke_fill=col)
    return canvas


# =============================================================================
# 8. 이미지 선택 (Dataset Mode / Upload Mode) — 페이지를 옮겨도 선택 유지
# =============================================================================
def _random_pick(widget_key, options):
    st.session_state[widget_key] = options[np.random.randint(len(options))]


def image_picker(page):
    """이미지 하나를 골라 ctx(dict)로 반환. 데이터셋이면 정답·관절·자세 조건이 붙는다"""
    D, S = load_data(), st.session_state
    P = S.setdefault("pick", dict(mode="dataset" if D["meta"] is not None else "upload", split="val", cls=-1, wrong=False, image_id=None))
    modes = {"dataset": "📂 데이터셋 이미지", "upload": "⬆️ 새 이미지 업로드"}
    c0, c1, c2, c3 = st.columns([1.3, 0.8, 1.4, 1])
    mode = c0.radio("입력 방식", list(modes), format_func=modes.get, index=list(modes).index(P["mode"]),
                    key=f"{page}_mode", horizontal=False)
    P["mode"] = mode

    if mode == "dataset":
        if D["meta"] is None:
            st.error("데이터셋을 못 불러와서 Dataset Mode를 쓸 수 없어요. 사이드바의 '파일 상태'를 확인하세요.")
            return None
        meta = D["meta"]
        splits = [s for s in ("val", "train", "test") if s in set(meta["split"])]
        split = c1.selectbox("분할", splits, index=splits.index(P["split"]) if P["split"] in splits else 0,
                             key=f"{page}_split", help="모델 분석은 val로. test는 시연 확인용으로만 보세요.")
        cls_opts = [-1] + list(range(len(D["class_names"])))
        cls = c2.selectbox("운동", cls_opts, index=cls_opts.index(P["cls"]) if P["cls"] in cls_opts else 0,
                           format_func=lambda i: "전체" if i < 0 else cname(i), key=f"{page}_cls")
        sub = meta[meta["split"] == split]
        if cls >= 0:
            sub = sub[sub["target_id"] == cls]
        base = "z4"
        wrong = False
        if split == "val" and base in model_registry() and load_preds(model_registry()[base]) is not None:
            wrong = c3.toggle("Z4 오답만", value=P["wrong"], key=f"{page}_wrong")
            if wrong:
                pr = load_preds(model_registry()[base])
                sub = sub[sub["image_id"].isin(pr.loc[~pr["correct"], "image_id"])]
        P.update(split=split, cls=cls, wrong=wrong)
        if not len(sub):
            st.warning("조건에 맞는 이미지가 없어요.")
            return None
        ids = sub["image_id"].tolist()
        info = sub.set_index("image_id")
        wkey = f"{page}_img_{split}_{cls}_{wrong}"
        if wkey not in S and P["image_id"] in ids:
            S[wkey] = P["image_id"]

        def fmt(i):
            r = info.loc[i]
            extra = " · ".join(f"{c} {r[c]}" for c in ("camera", "frame_no") if c in info.columns)
            return f"{i} · {D['class_names'][int(r['target_id'])]} · {extra}"

        cc1, cc2 = st.columns([5, 1])
        image_id = cc1.selectbox(f"이미지 ({len(ids):,}장)", ids, key=wkey, format_func=fmt)
        cc2.button("🎲 랜덤", key=f"{page}_rand", on_click=_random_pick, args=(wkey, ids), width="stretch")
        P["image_id"] = image_id
        r = info.loc[image_id]
        kp = D["kps"].get(image_id)
        return dict(mode="dataset", key=f"ds:{image_id}", image_id=image_id, img=open_dataset_image(r["rel_path"]),
                    true_id=int(r["target_id"]), row=r, kp=kp, kp_src="keypoints.csv" if kp is not None else None,
                    kp_est=set(), kp_status=D["kp_status"].get(image_id, ""))

    # Upload Mode
    f = c1.file_uploader("운동 사진 (jpg/png)", type=["jpg", "jpeg", "png"], key=f"{page}_up")
    if f is not None:
        raw = f.getvalue()
        S["upload"] = dict(raw=raw, name=f.name, md5=hashlib.md5(raw).hexdigest())
    up = S.get("upload")
    if not up:
        st.info("사진을 올려 주세요. 정답과 자세 조건 정보는 새 사진에 없으므로 표시하지 않아요.")
        return None
    if f is None:
        c2.caption(f"이전에 올린 사진 사용 중: {up['name']}")
    ctxs = S.setdefault("upload_ctx", {})
    if up["md5"] not in ctxs:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(up["raw"]))).convert("RGB")
        img.thumbnail((1280, 1280))
        with st.spinner("YOLO Pose로 관절 찾는 중…"):
            try:
                kp, est, how = yolo_keypoints(img)
            except Exception as ex:
                kp, est, how = None, set(), f"YOLO Pose 실패: {ex}"
        ctxs[up["md5"]] = dict(mode="upload", key=f"up:{up['md5']}", image_id=None, img=img, true_id=None, row=None,
                               kp=kp, kp_src=how if kp is not None else None, kp_est=est, kp_status="", kp_msg=how)
    ctx = ctxs[up["md5"]]
    if ctx["kp"] is None:
        st.caption(f"관절 추출 안 됨 ({ctx['kp_msg']}). 분류는 RGB만으로 계속할 수 있어요."
                   + (" `uv add ultralytics`로 설치하면 관절 기능이 켜져요." if ctx["kp_msg"] == "ultralytics 미설치" else ""))
    return ctx


def ctx_caption(ctx):
    if ctx["mode"] == "dataset":
        r = ctx["row"]
        bits = [f"정답 **{cname(ctx['true_id'])}**"] + [f"{c} {r[c]}" for c in ("person_id", "clip_id", "camera", "frame_no")
                                                       if c in r.index]
        if ctx["kp_status"] and "unverified" in ctx["kp_status"]:
            bits.append(f"⚠️ 좌표 상태: {ctx['kp_status']} (이미지와 좌표가 맞는지 눈으로 확인)")
        return " · ".join(bits)
    return f"업로드 사진 · 관절: {ctx['kp_src'] or '없음'}" + (" (* = 주변 관절로 추정)" if ctx["kp_est"] else "")


# =============================================================================
# 9. 화면 공통
# =============================================================================


def page_intro(title, desc, tips=None):
    st.title(title)
    st.markdown(f"<div class='page-intro'><b>이 기능은?</b> {desc}</div>", unsafe_allow_html=True)
    if tips:
        st.caption(tips)


def empty_log_df():
    return pd.DataFrame(columns=EXERCISE_LOG_COLUMNS)


# 달력 기록: 한 행은 사용자가 저장한 운동 이미지 1건입니다.
# 기존 exercise_calendar_log.csv와 호환됩니다.
def load_exercise_log():
    if not LOG_FILE.exists():
        return empty_log_df()
    df = pd.read_csv(LOG_FILE, encoding="utf-8-sig", dtype={"log_id": str, "date": str})
    if not {"date", "exercise"}.issubset(df.columns):
        raise ValueError("운동 기록 CSV에 date 또는 exercise 열이 없습니다.")
    for col in EXERCISE_LOG_COLUMNS:
        if col not in df:
            df[col] = ""
    return df[EXERCISE_LOG_COLUMNS].copy()


def save_exercise_log(df):
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = LOG_FILE.with_name(f".{LOG_FILE.stem}-{uuid4().hex}.tmp")
    try:
        df.to_csv(tmp, index=False, encoding="utf-8-sig")
        tmp.replace(LOG_FILE)
    finally:
        tmp.unlink(missing_ok=True)


def exercise_to_region_weights(exercise_name):
    return EXERCISE_REGION_WEIGHTS.get(exercise_name, {})


def dominant_region(exercise_name):
    weights = exercise_to_region_weights(exercise_name)
    return max(weights, key=weights.get) if weights else "미분류"


def aggregate_region_weights(exercises):
    totals = dict.fromkeys(REGION_LABELS, 0.0)
    for exercise in exercises:
        for region, weight in exercise_to_region_weights(str(exercise)).items():
            totals[region] += weight
    return totals


# 달력 미리보기와 360° 상세 화면은 같은 3D 표면을 사용합니다.
from baymax_3d import armor_color, render_png, figure as baymax_figure, STOPS as ARMOR_STOPS


@st.cache_data(show_spinner=False, max_entries=256)
def skeleton_png(scores, size=640, angle=0):
    return render_png(scores, size, angle)


def build_daily_log_summary(df):
    summary = {}
    for day, sub in df.groupby("date"):
        weights = aggregate_region_weights(sub["exercise"].tolist())
        focus = max(weights, key=weights.get) if any(weights.values()) else "미분류"
        summary[str(day)] = {"count": len(sub), "weights": weights, "dominant": focus}
    return summary


def select_calendar_day(day):
    st.session_state["selected_calendar_date"] = day
    st.session_state["calendar_day"] = day


def remember_calendar_day():
    st.session_state["selected_calendar_date"] = st.session_state["calendar_day"]


def open_record_view(day):
    st.session_state["selected_calendar_date"] = day
    st.session_state["log_date"] = day
    st.session_state["record_view"] = "운동 분류 · 저장"


def open_calendar_view():
    st.session_state["record_view"] = "운동 달력"


def show_heat_legend():
    swatches = "".join(f'<i style="background:{color};border:1px solid #D6E0EB"></i>' for _,color in ARMOR_STOPS)
    st.markdown(f'<div class="heat-legend"><span>흰색 기본 상태</span>{swatches}<span>갑옷 강화</span></div>', unsafe_allow_html=True)
    st.caption("운동 종류별 부위 가중치 합으로 갑옷을 표시합니다. 실제 근육 활성도나 운동 강도, 반복 횟수를 측정한 값은 아닙니다. 4점 이상은 가장 진한 빨강입니다.")


def render_exercise_calendar(log_df, selected):
    year, month = selected.year, selected.month
    st.subheader(f"{year}년 {month}월 운동 달력")
    summary = build_daily_log_summary(log_df)
    monthly = {k:v for k,v in summary.items() if k.startswith(f"{year:04d}-{month:02d}-")}
    c1,c2 = st.columns(2)
    c1.metric("운동 기록이 있는 날", f"{len(monthly)}일")
    c2.metric("이번 달 저장 기록", f"{sum(v['count'] for v in monthly.values())}건")
    show_heat_legend()
    for col, name in zip(st.columns(7), ["월", "화", "수", "목", "금", "토", "일"]):
        col.markdown(f"<div class='cal-head'>{name}</div>", unsafe_allow_html=True)
    for week in pycalendar.Calendar(firstweekday=0).monthdayscalendar(year, month):
        for col, day in zip(st.columns(7), week):
            with col:
                if not day:
                    continue
                dt = date(year, month, day)
                info = summary.get(dt.isoformat(), {"count":0,"weights":{},"dominant":"기록 없음"})
                with st.container(border=True):
                    st.button(str(day), key=f"day_{dt.isoformat()}", type="primary" if dt == selected else "secondary",
                              on_click=select_calendar_day, args=(dt,), width="stretch")
                    scores = tuple(round(info["weights"].get(k,0),4) for k in REGION_LABELS)
                    st.image(skeleton_png(scores,640), width="stretch")
                    st.markdown(f"<div class='cal-sub'>{info['dominant']} · {info['count']}건</div>",unsafe_allow_html=True)


def render_log_details(log_df, selected):
    st.subheader(f"{selected:%Y-%m-%d} 상세 기록")
    sub = log_df[log_df["date"].astype(str) == selected.isoformat()].copy()
    scores = aggregate_region_weights(sub["exercise"].tolist())
    a,b = st.columns([1.35,1])
    with a:
        st.markdown("**베이맥스 · 360° 갑옷 보기**")
        st.caption("마우스로 캐릭터를 드래그하면 자유롭게 회전할 수 있습니다. 확대·축소도 가능합니다.")
        angles = {"앞":0, "오른쪽":90, "뒤":180, "왼쪽":270}
        view = st.radio("보기 방향", list(angles), horizontal=True, key="baymax_direction")
        angle = angles[view]
        values = tuple(round(scores[k],4) for k in REGION_LABELS)
        if go is not None:
            st.plotly_chart(baymax_figure(values, angle), width="stretch",
                config={"displaylogo":False,"scrollZoom":True,"displayModeBar":True},
                key="baymax_360_"+selected.isoformat())
        else:
            st.image(skeleton_png(values,1024,angle), width="stretch")
            st.info("360° 자유 회전은 plotly 설치 후 사용할 수 있습니다.")
        st.caption("뒤쪽 등 갑옷은 '뒤'에서, 허벅지와 어깨의 측면은 '오른쪽/왼쪽'에서 확인하세요.")
    with b:
        st.markdown("**부위별 누적 기록 점수**")
        for region,score in scores.items():
            color = "#%02x%02x%02x" % armor_color(score)
            st.markdown(f"<div class='score-row'><span>{region}</span><div class='score-track'><div style='width:{min(score/4,1)*100:.1f}%;background:{color}'></div></div><b>{score:.1f}</b></div>",unsafe_allow_html=True)
        if sub.empty:
            st.info("이 날짜에는 아직 운동 기록이 없습니다.")
        else:
            st.dataframe(sub[["exercise","body_focus","confidence","memo"]].rename(columns={"exercise":"운동","body_focus":"주요 부위","confidence":"모델 점수","memo":"메모"}),hide_index=True,width="stretch")
        st.button("이 날짜에 운동 기록 추가", type="primary", on_click=open_record_view, args=(selected,),width="stretch")
    if not log_df.empty:
        st.download_button("전체 운동 기록 CSV 다운로드", log_df.to_csv(index=False).encode("utf-8-sig"),file_name=LOG_FILE.name)


def page_calendar():
    try:
        log_df = load_exercise_log()
    except Exception as ex:
        st.error(f"운동 기록 파일을 읽지 못했습니다: {ex}")
        return
    st.caption("날짜를 직접 입력하거나 달력의 날짜 버튼을 누르면 해당 날짜의 운동 기록과 360° 베이맥스 갑옷을 확인할 수 있습니다.")
    st.session_state.setdefault("calendar_day",st.session_state.get("selected_calendar_date",date.today()))
    selected = st.date_input("조회 날짜", key="calendar_day",on_change=remember_calendar_day,min_value=date(1900,1,1),max_value=date(2100,12,31),format="YYYY-MM-DD")
    if selected is None:
        return
    render_exercise_calendar(log_df,selected)
    st.divider()
    render_log_details(log_df,selected)


def style():
    st.markdown("""
<style>
:root {--navy:#142B4A; --blue:#2863B8; --slate:#52677F; --bg:#F2F5F9; --line:#D6E0EB;}
.stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {background:#F2F5F9; color:#142B4A;}
.block-container {padding-top:2rem; padding-bottom:3rem; max-width:1480px;}
[data-testid="stSidebar"] {background:#E4EAF2;border-right:1px solid #CCD7E5;}
[data-testid="stSidebar"] h3 {color:#142B4A;}
h1,h2,h3,h4,[data-testid="stMetricValue"] {color:#142B4A !important;}
[data-testid="stCaptionContainer"] {color:#52677F;}
[data-testid="stVerticalBlockBorderWrapper"], [data-testid="stExpander"] {border-color:#D6E0EB;}
[data-testid="stMetric"] {background:#FFFFFF;border:1px solid #D6E0EB;border-radius:14px;padding:12px;}
.mcard {border:1px solid #D6E0EB;background:#FFFFFF;border-radius:14px;padding:14px 16px;margin-bottom:10px;}
.mcard .t {font-size:12px;color:#52677F;font-weight:600;}
.mcard .v {font-size:22px;font-weight:800;color:#142B4A;}
.ok {color:#2863B8;font-weight:700;} .ng {color:#52677F;font-weight:700;}
.note {font-size:13px;color:#52677F;}
.page-intro {padding:12px 15px;border-radius:12px;background:#E2EAF5;border:1px solid #CCD9E9;color:#142B4A;margin-bottom:8px;}
.cal-head {font-weight:700;text-align:center;color:#F8FAFC;background:#263F61;border-radius:9px;padding:7px 0;}
.cal-sub {font-size:11px;color:#52677F;text-align:center;white-space:nowrap;}
.heat-legend {display:flex;align-items:center;gap:5px;flex-wrap:wrap;color:#52677F;font-size:12px;margin:8px 0;}
.heat-legend i {width:24px;height:12px;border-radius:3px;display:inline-block;}
.score-row {display:grid;grid-template-columns:42px 1fr 36px;align-items:center;gap:10px;margin:11px 0;font-size:14px;color:#142B4A;}
.score-track {background:#DCE5EF;border-radius:12px;height:12px;overflow:hidden;}
.score-track div {height:100%;border-radius:12px;}
.stButton button,.stDownloadButton button,[data-testid="stFormSubmitButton"] button {border-radius:9px;border:1px solid #BACBDF;}
.stButton button[kind="primary"],[data-testid="stFormSubmitButton"] button[kind="primary"] {background:#2863B8;color:#FFFFFF;border-color:#2863B8;}
.stButton button[kind="secondary"],.stDownloadButton button {background:#FFFFFF;color:#142B4A;}
.stButton button:hover,.stDownloadButton button:hover {border-color:#2863B8;color:#2863B8;}
.stButton button[kind="primary"]:hover {background:#1B4B92;color:white;}
[data-baseweb="select"] > div,[data-baseweb="input"] > div,[data-baseweb="textarea"] > div {background:#FFFFFF;border-color:#C9D5E4;color:#142B4A;}
[data-testid="stFileUploaderDropzone"] {background:#E2EAF5;border:1px dashed #91A8C5;}
[data-testid="stAlert"] {background:#E2EAF5;color:#142B4A;border:1px solid #C3D3E8;border-radius:10px;}
[data-testid="stRadio"] label,[data-testid="stCheckbox"] label {color:#142B4A;}
</style>""",unsafe_allow_html=True)


def mcard(title, value, sub=""):
    st.markdown(f'<div class="mcard"><div class="t">{title}</div><div class="v">{value}</div>'
                f'<div class="note">{sub}</div></div>', unsafe_allow_html=True)


def need(ok, what):
    """필요한 파일이 없으면 이유를 보여 주고 False"""
    if not ok:
        st.warning(f"이 기능을 쓰려면 다음이 필요해요: {what}")
    return ok


def chosen_models():
    return [fixed_model()] if Z4_WEIGHTS.exists() else []


def base_model():
    return fixed_model() if Z4_WEIGHTS.exists() else None


def show_plot(fig, h=None):
    if h:
        fig.update_layout(height=h)
    fig.update_layout(template="plotly_white",margin=dict(l=12,r=12,t=40,b=12),
                      paper_bgcolor="#F2F5F9",plot_bgcolor="#FFFFFF",font_color="#142B4A",
                      legend=dict(bgcolor="#F2F5F9"))
    fig.update_xaxes(gridcolor="#E1E8F0",linecolor="#B8C7D9")
    fig.update_yaxes(gridcolor="#E1E8F0",linecolor="#B8C7D9")
    st.plotly_chart(fig,width="stretch",theme=None)


# =============================================================================
# Page 1. Overview
# =============================================================================
def page_overview():
    D = load_data()
    page_intro("🏠 홈", "앱의 주요 기능과 데이터 연결 상태를 빠르게 확인하는 시작 화면입니다.",
               "권장 사용 순서: ② 운동 분류 & 기록 → ③ 스켈레톤 보기 → ⑦ Grad-CAM")
    if not need(D["meta"] is not None, f"데이터 `{active_data_path()}` (사이드바 데이터 경로 설정에서 변경 가능)"):
        for msg in D["msgs"]:
            st.caption(msg)
        return
    meta = D["meta"]
    c = st.columns(4)
    with c[0]:
        mcard("전체 이미지", f"{len(meta):,}장")
    with c[1]:
        mcard("운동 클래스", f"{meta['target_id'].nunique()}개")
    with c[2]:
        mcard("관절 좌표", f"{sum(v is not None for v in D['kps'].values()):,}장")
    with c[3]:
        mcard("고정 모델", "Z4", "ResNet18 · ImageNet")

    st.subheader("무슨 기능이 있나요?")
    cards = [
        ("운동 분류 & 기록", "이미지를 분류하고 날짜별 운동 기록을 달력에 저장"),
        ("스켈레톤 보기", "관절과 스켈레톤을 바로 확인"),
        ("ROI 실험", "크롭/밝기/회전에 따라 예측이 어떻게 달라지는지 확인"),
        ("Grad-CAM", "모델이 어디를 보고 판단했는지 시각화"),
    ]
    cols = st.columns(2)
    for i, (title, desc) in enumerate(cards):
        with cols[i % 2]:
            st.markdown(f"<div class='mcard'><div class='v' style='font-size:18px'>{title}</div><div class='note'>{desc}</div></div>", unsafe_allow_html=True)

    if px is not None:
        cnt = meta.groupby(["target_id", "split"]).size().reset_index(name="n")
        cnt["운동"] = cnt["target_id"].map(cname)
        show_plot(px.bar(cnt, x="n", y="운동", color="split", orientation="h", title="클래스별 이미지 수",
                         category_orders={"split": ["train", "val", "test"]}), 430)

    summary = read_summary()
    a, b = st.columns([1.2, 1.3])
    with a:
        st.markdown("**Z4 핵심 성능**")
        if summary:
            st.metric("Validation Accuracy", f"{summary.get('val_accuracy', 0):.4f}")
            st.metric("Validation Macro F1", f"{summary.get('val_macro_f1', 0):.4f}")
            st.caption(f"Best epoch: {summary.get('best_epoch', '-')}")
        else:
            st.info("results_z4/summary.json이 없어요.")
    with b:
        st.markdown("**파일 연결 상태**")
        checks = pd.DataFrame([
            ["metadata", D["meta"] is not None],
            ["keypoints", bool(D["kps"])],
            ["pose_conditions", D["cond"] is not None],
            ["best.pt", Z4_WEIGHTS.exists()],
        ], columns=["파일", "연결 여부"])
        checks["연결 여부"] = checks["연결 여부"].map(lambda x: "✅" if x else "❌")
        st.dataframe(checks, hide_index=True, width="stretch")

    st.subheader("모델 파이프라인")
    st.graphviz_chart("""
digraph { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#EAF2FF", fontname="Malgun Gothic"];
 a [label="RGB 이미지"]; b [label="사람 검출 + 크롭"]; c [label="320×320 정규화"]; d [label="Z4 ResNet18"]; e [label="운동 분류 결과"]; f [label="달력 기록 · 스켈레톤 · Grad-CAM", fillcolor="#DBEAFE"];
 a -> b -> c -> d -> e -> f; }""")


# =============================================================================
# Page 2. Exercise Classification
# =============================================================================
def page_classify():
    page_intro("운동 분류 & 기록", "날짜별 운동 기록을 귀여운 스켈레톤으로 확인하고, 운동 사진을 분류해 기록을 추가합니다.")
    view = st.radio("보기", ["운동 달력", "운동 분류 · 저장"], key="record_view", horizontal=True, label_visibility="collapsed")
    if view == "운동 달력":
        page_calendar()
    else:
        classify_and_record()


def classify_and_record():
    e = base_model()
    if not need(e is not None, "results_z4/best.pt"):
        return
    st.session_state.setdefault("log_date",st.session_state.get("selected_calendar_date",date.today()))
    log_date = st.date_input("운동 기록 날짜",key="log_date",min_value=date(1900,1,1),max_value=date(2100,12,31),format="YYYY-MM-DD")
    ctx = image_picker("cls")
    if ctx is None or log_date is None:
        return
    st.caption(ctx_caption(ctx))
    try:
        with st.spinner("Z4 운동 분류 중…"):
            result = run_model(e, ctx)
    except Exception as ex:
        st.error(f"Z4 추론 실패: {ex}")
        return
    prob = result["prob"]
    top = prob.argsort()[::-1][:3]
    pred_idx = int(top[0])
    pred_name = CLASS_NAMES[pred_idx]
    left,right = st.columns([1,1.2])
    left.image(ctx["img"],caption="입력 이미지",width="stretch")
    with right:
        mcard("예측 운동",pred_name,f"모델 점수 {prob[pred_idx]:.1%} · 주요 부위 {dominant_region(pred_name)}")
        st.dataframe(pd.DataFrame({"운동":[CLASS_NAMES[int(i)] for i in top],"모델 점수":[f"{prob[i]:.1%}" for i in top]}),hide_index=True,width="stretch")
        if ctx["true_id"] is not None:
            st.caption("정답 일치" if pred_idx == ctx["true_id"] else f"정답: {cname(ctx['true_id'])}")
    st.subheader("기록 확인 및 저장")
    # 오분류 시 사용자가 기록할 운동을 정정할 수 있습니다.
    exercise = st.selectbox("기록할 운동 (필요하면 수정)",list(CLASS_NAMES),index=pred_idx,key=f"record_ex_{ctx['key']}_{pred_idx}")
    memo = st.text_input("메모 (선택)",key="log_memo")
    st.caption(f"저장 날짜: {log_date.isoformat()} · 주요 부위: {dominant_region(exercise)} · 저장 1건으로 집계")
    if ctx["mode"] == "dataset":
        st.caption("데이터셋 이미지는 시연용으로만 기록하세요. 실제 운동을 수행했다는 의미는 아닙니다.")
    if st.button("선택한 날짜에 기록 저장",type="primary",width="stretch"):
        try:
            log_df = load_exercise_log()
            row = pd.DataFrame([{"log_id":uuid4().hex,"date":log_date.isoformat(),"exercise":exercise,
                "body_focus":dominant_region(exercise),"source":ctx["mode"],"image_id":ctx.get("image_id"),
                "confidence":round(float(prob[list(CLASS_NAMES).index(exercise)]),4),"memo":memo,
                "created_at":datetime.now().isoformat(timespec="seconds")}])
            save_exercise_log(pd.concat([log_df,row],ignore_index=True))
            st.session_state["selected_calendar_date"] = log_date
            st.session_state["calendar_day"] = log_date
            st.success(f"{log_date.isoformat()}에 {exercise} 기록을 저장했습니다.")
        except Exception as ex:
            st.error(f"운동 기록을 저장하지 못했습니다: {ex}")
    st.button("운동 달력으로 이동",on_click=open_calendar_view,width="stretch")
    with st.expander("상세 분류 결과 및 모델 입력"):
        if px is not None:
            show_plot(px.bar(pd.DataFrame({"운동":list(CLASS_NAMES),"모델 점수":prob}),x="운동",y="모델 점수"),340)
        st.image(result["shown"],caption=f"실제 모델 입력 · {result['how']}",width="stretch")
    st.caption("모델 점수는 정답일 확률을 보장하지 않습니다.")


# =============================================================================
# Page 3. Skeleton & Joint Analysis
# =============================================================================
def page_skeleton():
    page_intro("🦴 스켈레톤 보기", "선택한 이미지의 관절 좌표와 스켈레톤을 확인하는 페이지입니다.")
    ctx = image_picker("skel")
    if ctx is None:
        return
    st.caption(ctx_caption(ctx))
    if ctx["kp"] is None:
        st.warning("이 이미지에는 관절 좌표가 없어요 (keypoints.csv에 없음 또는 YOLO Pose 검출 실패/미설치).")
        st.image(ctx["img"], width=600)
        return
    c1, c2, c3, c4 = st.columns([2.5, 1, 1, 1])
    parts = c1.multiselect("표시할 신체 부위", list(PART_JOINTS), default=list(PART_JOINTS), key="skel_parts")
    names = c2.toggle("관절 이름", value=False, key="skel_names")
    show_kp = c3.toggle("Keypoint", value=True, key="skel_kp")
    show_sk = c4.toggle("Skeleton", value=True, key="skel_sk")
    a, b = st.columns(2)
    a.image(ctx["img"], caption="원본", width="stretch")
    b.image(draw_pose(ctx["img"], ctx["kp"], parts, names, ctx["kp_est"], show_kp=show_kp, show_skel=show_sk),
            caption="Keypoint · Skeleton Overlay" + (" (빈 원 = 추정 관절)" if ctx["kp_est"] else ""), width="stretch")

    ang = joint_angles(ctx["kp"])
    st.subheader("관절 각도 (2D)")
    cols = st.columns(5)
    for k, (n, v) in enumerate(ang.items()):
        with cols[k % 5]:
            mcard(n, "-" if np.isnan(v) else f"{v:.0f}°")
    st.caption("이미지 평면에 투영된 2D 각도예요. 실제 3D 관절 각도나 자세의 정확성을 뜻하지 않아요.")

    t1, t2 = st.columns(2)
    with t1:
        st.markdown("**관절 좌표**")
        kp = ctx["kp"]
        tab = pd.DataFrame(dict(관절=[JOINT_KO[n] for n in JOINTS], 부위=[PART_OF[n] for n in JOINTS],
                                x=np.round(kp[:, 0], 1), y=np.round(kp[:, 1], 1),
                                출처=[("추정" if n in ctx["kp_est"] else ctx["kp_src"]) for n in JOINTS]))
        if ctx["mode"] == "dataset" and load_data()["kp_raw"] is not None:
            raw = load_data()["kp_raw"]
            raw = raw[raw["image_id"] == ctx["image_id"]]
            extra = [c for c in ("x_original", "y_original", "coordinate_status") if c in raw.columns]
            if extra and "joint_name" in raw.columns:
                tab = tab.merge(raw.assign(관절=raw["joint_name"].map(JOINT_KO))[["관절"] + extra], on="관절", how="left")
        st.dataframe(tab, hide_index=True, width="stretch", height=420)
    with t2:
        st.markdown("**신체 부위 간 거리** (몸통 길이로 나눈 값은 사람 크기 영향이 적음)")
        st.dataframe(distance_table(ctx["kp"]), hide_index=True, width="stretch")
        st.download_button("좌표 CSV 다운로드", tab.to_csv(index=False).encode("utf-8-sig"),
                           file_name=f"keypoints_{ctx['image_id'] or 'upload'}.csv")


# =============================================================================
# Page 4. ROI & Augmentation Lab
# =============================================================================
LAB_DEFAULT = dict(lab_region="전신 (관절 전체)", lab_margin=0.3, lab_flip=False, lab_bright=1.0, lab_rot=0)


def _lab_reset():
    for k, v in LAB_DEFAULT.items():
        st.session_state[k] = v


def apply_ops(img, kp, flip, bright, rot):
    """좌우반전 → 회전 → 밝기. 관절 좌표도 같은 기하 변환을 적용"""
    W, H = img.size
    out, k = img, None if kp is None else kp.copy()
    if flip:
        out = ImageOps.mirror(out)
        if k is not None:
            k[:, 0] = W - 1 - k[:, 0]
            for name in JOINTS:
                if name.startswith("Left ") and "Right " + name[5:] in J:
                    a, b = J[name], J["Right " + name[5:]]
                    k[[a, b]] = k[[b, a]]
    if rot:
        out = out.rotate(rot, resample=Image.Resampling.BILINEAR, fillcolor=PAD_FILL)   # 반시계 방향, 중심 기준
        if k is not None:
            t = np.radians(rot)
            cx, cy = W / 2, H / 2
            dx, dy = k[:, 0] - cx, k[:, 1] - cy
            k = np.stack([cx + dx * np.cos(t) + dy * np.sin(t), cy - dx * np.sin(t) + dy * np.cos(t)], 1)
    if bright != 1.0:
        out = ImageEnhance.Brightness(out).enhance(bright)
    return out, k


def roi_region(kp, names, size, margin):
    """선택한 관절들을 감싸는 상자 + 여백 (preprocess_team과 같은 여백 방식)"""
    if kp is None:
        return None
    pts = kp[[J[n] for n in names]]
    pts = pts[~np.isnan(pts).any(1)]
    if len(pts) < 2:
        return None
    (x1, y1), (x2, y2) = pts.min(0), pts.max(0)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    w, h = max(x2 - x1, MIN_BOX), max(y2 - y1, MIN_BOX)
    return crop_region(size, (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2), margin)


def page_lab():
    page_intro("🧪 ROI 실험", "크롭 영역과 간단한 증강을 바꿨을 때 예측이 어떻게 달라지는지 보는 페이지입니다.")
    e = base_model()
    if not need(e is not None, "results_z4/best.pt"):
        return
    ctx = image_picker("lab")
    if ctx is None:
        return
    st.caption(ctx_caption(ctx) + f" · 실험 모델: **{e['label']}**")
    for k, v in LAB_DEFAULT.items():
        st.session_state.setdefault(k, v)
    c = st.columns([1.6, 1.2, 0.8, 1.2, 1.2, 0.8])
    region = c[0].selectbox("Crop 영역", list(ROI_JOINTS), key="lab_region")
    margin = c[1].slider("Crop Margin", 0.0, 0.6, step=0.05, key="lab_margin")
    flip = c[2].toggle("좌우반전", key="lab_flip")
    bright = c[3].slider("밝기", 0.4, 1.6, step=0.05, key="lab_bright")
    rot = c[4].slider("회전(°)", -30, 30, step=1, key="lab_rot")
    c[5].button("초기화", on_click=_lab_reset, width="stretch")

    img2, kp2 = apply_ops(ctx["img"], ctx["kp"], flip, bright, rot)
    if ROI_JOINTS[region] is None:
        with st.spinner("Faster R-CNN으로 사람 찾는 중…"):
            box = detect_person(img2)
        src_label = "Faster R-CNN 박스"
        reg = crop_region(img2.size, box, margin) if box is not None else None
    else:
        reg = roi_region(kp2, ROI_JOINTS[region], img2.size, margin)
        src_label = f"관절 ROI: {region}"
    if reg is None:
        st.warning("이 영역의 관절이 부족하거나 사람을 못 찾아 Crop할 수 없어요. 원본 전체로 실험합니다.")
        reg = (0, 0, img2.width, img2.height)
    crop = img2.crop(reg)
    try:
        x = final_transform(e)(crop)
    except Exception as ex:  # noqa: BLE001
        st.error(f"전처리 실패: {ex}")
        return
    shown = denorm_to_pil(x)

    cols = st.columns(5)
    cols[0].image(ctx["img"], caption="① 원본", width="stretch")
    cols[1].image(draw_pose(img2, kp2, est=ctx["kp_est"], width=600), caption="② 변환 + Skeleton", width="stretch")
    cols[2].image(draw_pose(img2, kp2, est=ctx["kp_est"], boxes=[(reg, "#2563EB", region.split(" ")[0])], width=600,
                            show_skel=False), caption=f"③ ROI 박스 ({src_label})", width="stretch")
    cols[3].image(crop, caption=f"④ Crop {crop.width}×{crop.height}", width="stretch")
    cols[4].image(shown, caption=f"⑤ Resize + Padding ({shown.width}) = 모델 입력", width="stretch")

    try:
        base = run_model(e, ctx)
        prob, ms = infer(e, x)
    except Exception as ex:  # noqa: BLE001
        st.error(f"추론 실패: {ex}")
        return
    p0 = base["prob"]
    t0, t1 = int(p0.argmax()), int(prob.argmax())
    top3 = lambda p: " / ".join(f"{cname(i)} {p[i]:.0%}" for i in p.argsort()[::-1][:3])  # noqa: E731
    rows = [("예측 운동", cname(t0), cname(t1), "변경됨 ⚠️" if t0 != t1 else "같음"),
            ("Top-1 확률", f"{p0[t0]:.1%}", f"{prob[t1]:.1%}", f"{prob[t1] - p0[t0]:+.1%}"),
            (f"원래 1등({cname(t0)}) 확률", f"{p0[t0]:.1%}", f"{prob[t0]:.1%}", f"{prob[t0] - p0[t0]:+.1%}"),
            ("Top-3", top3(p0), top3(prob), "")]
    if ctx["true_id"] is not None:
        tid = ctx["true_id"]
        rows.append((f"정답({cname(tid)}) 확률", f"{p0[tid]:.1%}", f"{prob[tid]:.1%}", f"{prob[tid] - p0[tid]:+.1%}"))
    st.subheader("예측 비교")
    st.dataframe(pd.DataFrame(rows, columns=["항목", "원본 (모델 기본 전처리)", "실험 입력", "변화"]),
                 hide_index=True, width="stretch")
    if px is not None:
        d = pd.DataFrame(dict(운동=[cname(i) for i in range(len(p0))] * 2, 확률=np.r_[p0, prob],
                              입력=["원본"] * len(p0) + ["실험"] * len(p0)))
        show_plot(px.bar(d, x="운동", y="확률", color="입력", barmode="group", title="원본 vs 실험 입력"), 320)
    st.caption(f"원본은 모델의 원래 전처리({base['how']})를 썼어요. 실험 입력은 위에서 고른 변환과 Crop만 적용한 뒤 "
               "모델의 리사이즈·패딩·정규화를 거쳐요. 부분 Crop처럼 학습 때 보지 않은 입력에 대한 결과는 "
               "'입력 변화에 따른 반응 실험'이지 성능 평가가 아니에요.")


# =============================================================================
# Page 5. Pose Feature Analysis
# =============================================================================
def page_features():
    page_intro("📐 자세 특징", "관절 각도와 거리 특징을 클래스별로 비교하는 페이지입니다.")
    D = load_data()
    if not need(bool(D["kps"]) and D["meta"] is not None, "keypoints.csv와 메타데이터") or \
            not need(px is not None, "plotly (`uv add plotly`)"):
        return
    ft = feature_table(len(D["kps"]), str(active_data_path()))
    ft["운동"] = ft["target_id"].map(cname)
    c1, c2, c3 = st.columns([2.5, 1, 1.5])
    default = [i for i in (9, 7, 2) if i < len(D["class_names"])]
    classes = c1.multiselect("비교할 운동", list(range(len(D["class_names"]))), default=default, format_func=cname,
                             key="ft_cls")
    split = c2.selectbox("분할", ["train", "val", "전체"], key="ft_split")
    feat = c3.selectbox("특징", list(FEATURES), format_func=FEATURES.get, key="ft_feat")
    d = ft if split == "전체" else ft[ft["split"] == split]
    d = d[d["target_id"].isin(classes)] if classes else d
    if not len(d):
        st.warning("선택한 조건의 데이터가 없어요.")
        return
    kind = st.radio("그래프", ["Box", "Violin", "Histogram"], horizontal=True, key="ft_kind")
    if kind == "Box":
        fig = px.box(d, x="운동", y=feat, color="운동", points=False)
    elif kind == "Violin":
        fig = px.violin(d, x="운동", y=feat, color="운동", box=True)
    else:
        fig = px.histogram(d, x=feat, color="운동", barmode="overlay", opacity=0.55, nbins=40)
    fig.update_layout(title=FEATURES[feat], showlegend=kind == "Histogram")
    show_plot(fig, 420)

    a, b = st.columns(2)
    with a:
        fx = st.selectbox("Scatter X", list(FEATURES), index=4, format_func=FEATURES.get, key="ft_x")
        fy = st.selectbox("Scatter Y", list(FEATURES), index=0, format_func=FEATURES.get, key="ft_y")
        s = d.sample(min(len(d), 4000), random_state=0)
        show_plot(px.scatter(s, x=fx, y=fy, color="운동", opacity=0.5, hover_data=["image_id"],
                             labels={fx: FEATURES[fx], fy: FEATURES[fy]}), 420)
    with b:
        corr = d[list(FEATURES)].corr().round(2)
        corr.index = corr.columns = [FEATURES[c].split(" (")[0] for c in corr.columns]
        show_plot(px.imshow(corr, text_auto=True, color_continuous_scale=["#64748B", "#F1F5F9", "#1D4ED8"], zmin=-1, zmax=1,
                            title="특징 간 상관 (선택한 운동 전체)"), 460)

    st.markdown("**운동별 중앙값 (n = 관절이 있는 이미지 수)**")
    med = d.groupby("운동")[list(FEATURES)].median().round(2)
    med.columns = [FEATURES[c].split(" (")[0] for c in med.columns]
    med.insert(0, "n", d.groupby("운동").size())
    st.dataframe(med, width="stretch")

    st.subheader("정분류 vs 오분류의 관절 특징 (val)")
    e = fixed_model()
    pr = preds_or_button(e, "ft")
    if pr is None:
        return
    v = ft.merge(pr[["image_id", "pred", "correct"]], on="image_id")
    v = v[v["target_id"].isin(classes)] if classes else v
    v["결과"] = np.where(v["correct"], "정분류", "오분류")
    show_plot(px.box(v, x="운동", y=feat, color="결과", title=f"{FEATURES[feat]} · {e['short']}",
                     category_orders={"결과": ["정분류", "오분류"]}), 400)
    st.caption(f"오분류 {int((~v['correct']).sum())}장 / 전체 {len(v)}장. 같은 영상의 프레임은 서로 독립이 아니고, val의 표본 구성이 제한적일 수 있어 "
               "분포 차이를 일반화하거나 분류에 효과적이라고 단정하지 않아요. 각도는 2D 투영값이에요.")


# =============================================================================
# Page 6. Pose Condition Analysis
# =============================================================================
def page_conditions():
    page_intro("🧾 자세 조건", "pose_conditions.csv 기준으로 조건별 오분류 경향을 확인하는 페이지입니다.")
    D = load_data()
    if not need(D["cond"] is not None and D["meta"] is not None, "pose_conditions.csv 및 metadata.csv"):
        return
    e = fixed_model()
    pr = preds_or_button(e, "pc")
    if pr is None:
        return
    d = pr[["image_id", "target_id", "pred", "correct", "prob_pred", "prob_true"]].merge(
        D["cond"][["image_id", "condition_name", "condition_true"]], on="image_id", how="inner")
    if not len(d):
        st.warning("예측 결과와 pose_conditions.csv의 image_id가 하나도 안 맞아요.")
        return
    classes = sorted(d["target_id"].unique())
    c1, c2 = st.columns([1.5, 2])
    cls = c1.selectbox("운동 (정답 클래스)", classes, format_func=cname, key="pc_cls")
    sub = d[d["target_id"] == cls]

    t = (sub.groupby(["condition_name", "condition_true"])
         .agg(n=("correct", "size"), 정확도=("correct", "mean"), 정답확률평균=("prob_true", "mean"),
              예측확률평균=("prob_pred", "mean")).reset_index())
    if sub["prob_true"].isna().any():
        t["정답확률평균"] = np.nan
    t["오분류율"] = 1 - t["정확도"]
    t["조건"] = np.where(t["condition_true"], "True", "False")
    wide = t.pivot_table(index="condition_name", columns="조건", values=["n", "정확도"])
    wide.columns = [f"{a} ({b})" for a, b in wide.columns]
    if {"정확도 (True)", "정확도 (False)"} <= set(wide.columns):
        wide["정확도 차이 (False−True)"] = wide["정확도 (False)"] - wide["정확도 (True)"]
    st.markdown(f"**{cname(cls)} · 자세 조건별 성능** ({e['short']}, val) — 이 운동에 있는 조건만 표시")
    st.dataframe(wide.round(3), width="stretch")
    if px is not None:
        show_plot(px.bar(t, x="condition_name", y="정확도", color="조건", barmode="group", text="n",
                         title="조건별 정확도 (막대 위 숫자 = 이미지 수)",
                         labels={"condition_name": "자세 조건"}), 380)

    st.subheader("조건으로 이미지 찾기")
    a, b, c = st.columns([2, 1, 1])
    conds = sorted(sub["condition_name"].unique())
    cond = a.selectbox("자세 조건", conds, key="pc_cond")
    val = b.radio("조건 값", ["전체", "True", "False"], horizontal=True, key="pc_val")
    res = c.radio("결과", ["전체", "정분류", "오분류"], horizontal=True, key="pc_res")
    f = sub[sub["condition_name"] == cond]
    if val != "전체":
        f = f[f["condition_true"] == (val == "True")]
    if res != "전체":
        f = f[f["correct"] == (res == "정분류")]
    f = f.merge(D["meta"], on=["image_id", "target_id"], how="inner")
    f["예측"] = f["pred"].map(cname)
    st.caption(f"{len(f)}장 · 정확도 {f['correct'].mean():.1%}" if len(f) else "해당 이미지 없음")
    if len(f):
        pd_ = f["예측"].value_counts().rename("이미지 수")
        x1, x2 = st.columns([1, 2])
        x1.markdown("**예측 클래스 분포**")
        x1.dataframe(pd_, width="stretch")
        show_cols = [c for c in ("image_id", "condition_true", "예측", "prob_pred", "prob_true", "correct", "person_id",
                                 "clip_id", "camera", "frame_no") if c in f.columns]
        x2.dataframe(f[show_cols], hide_index=True, width="stretch", height=260)
        x2.download_button("CSV 다운로드", f[show_cols].to_csv(index=False).encode("utf-8-sig"),
                           file_name=f"condition_{cls}_{_slug(cond)}.csv")
        g = f.sort_values("prob_pred", ascending=False).head(8)
        cols = st.columns(4)
        for k, r in enumerate(g.itertuples()):
            cols[k % 4].image(open_dataset_image(r.rel_path), caption=f"{r.image_id} → {r.예측} ({r.prob_pred:.0%})",
                              width="stretch")
    st.caption("자세 조건은 원본 영상(클립) 단위 정보라 정지 사진의 자세 정답이 아니에요. 같은 영상의 프레임은 독립 표본이 아니고 "
               "val의 표본 구성이 제한적일 수 있어, 조건과 오분류의 관계는 연관성으로만 보고 인과관계로 단정하지 않아요.")


# =============================================================================
# Page 7. Grad-CAM
# =============================================================================
def page_gradcam():
    page_intro("🔥 Grad-CAM", "모델이 이미지의 어디를 보고 판단했는지 보여 주는 페이지입니다.")
    models = chosen_models()
    if not need(models, "results_z4/best.pt"):
        return
    ctx = image_picker("cam")
    if ctx is None:
        return
    st.caption(ctx_caption(ctx))
    opts = ["예측 클래스"] + (["정답 클래스"] if ctx["true_id"] is not None else []) + ["직접 선택"]
    c1, c2, c3, c4 = st.columns([1.2, 1.5, 1, 1])
    target = c1.radio("Grad-CAM 대상", opts, horizontal=True, key="cam_target")
    manual = c2.selectbox("직접 선택 클래스", range(len(load_data()["class_names"] or range(12))), format_func=cname,
                          key="cam_manual", disabled=target != "직접 선택")
    alpha = c3.slider("Overlay 투명도", 0.1, 0.9, 0.45, 0.05, key="cam_alpha")
    sk = c4.toggle("Skeleton·박스 겹치기", value=True, key="cam_sk")
    for e in models:
        try:
            r = run_model(e, ctx)
            cls = (int(r["prob"].argmax()) if target == "예측 클래스" else ctx["true_id"] if target == "정답 클래스"
                   else int(manual))
            cam, _ = gradcam(e, r["x"], cls)
        except Exception as ex:  # noqa: BLE001
            st.error(f"{e['label']} Grad-CAM 실패: {ex}")
            continue
        base = r["shown"]
        heat, over = heat_overlay(base, cam, alpha)
        pred = int(r["prob"].argmax())
        st.markdown(f"**{e['short']}** · 예측 {cname(pred)} ({r['prob'][pred]:.0%}) · Grad-CAM 대상: **{cname(cls)}**"
                    + (" · ✔" if ctx["true_id"] == pred else " · ✘" if ctx["true_id"] is not None else ""))
        cols = st.columns(4)
        cols[0].image(base, caption="모델 입력", width="stretch")
        cols[1].image(heat, caption="Heatmap", width="stretch")
        cols[2].image(over, caption="Overlay", width="stretch")
        if sk:
            kp_in = to_input_coords(ctx["kp"], r["geom"])
            box_in = None if r["box"] is None else tuple(to_input_coords([r["box"][:2], r["box"][2:]], r["geom"]).ravel())
            cols[3].image(draw_pose(over, kp_in, est=ctx["kp_est"], boxes=[(box_in, "#FFFFFF", "사람 상자")],
                                    width=over.width * 2),
                          caption="Overlay + Skeleton + 사람 상자" + (" (좌표 근사)" if r["approx"] else ""), width="stretch")
    st.caption("Grad-CAM은 마지막 합성곱 층(layer4)의 기울기로 모델이 반응한 공간 영역을 보는 보조 시각화예요. "
               "모델 판단의 원인을 증명하지는 않아요. 히트맵은 모델 입력(크롭·패딩된 이미지) 기준이에요.")


# =============================================================================
# Page 8. Model Performance
# =============================================================================
def page_performance():
    page_intro("📊 성능 보기", "학습 곡선, 혼동행렬, 추론 시간을 확인하는 페이지입니다.")
    e = fixed_model()
    summary = read_summary()
    if summary:
        c = st.columns(4)
        for col, key, label in zip(c, ["best_epoch", "val_accuracy", "val_macro_f1", "overfit_gap"],
                                   ["Best epoch", "Val Accuracy", "Val Macro F1", "Train−Val F1 gap"]):
            v = summary.get(key)
            col.metric(label, "—" if v is None else str(v) if key == "best_epoch" else f"{v:.4f}")
        with st.expander("Z4 학습 설정 및 요약"):
            st.json(summary)
    else:
        st.info("results_z4/summary.json 없음")
    hpath = Z4_OUT / "history.csv"
    if hpath.exists():
        h = pd.read_csv(hpath)
        if px is not None:
            a, b = st.columns(2)
            with a:
                show_plot(px.line(h, x="epoch", y=[c for c in ("train_loss", "train_clean_loss", "val_loss") if c in h],
                                  title="Train / Val Loss", markers=True), 340)
            with b:
                show_plot(px.line(h, x="epoch", y=[c for c in ("train_clean_macro_f1", "val_macro_f1", "val_macro_f1_raw") if c in h],
                                  title="Macro F1 (EMA / Raw)", markers=True), 340)
            if {"train_clean_macro_f1", "val_macro_f1"} <= set(h):
                h["gap"] = h["train_clean_macro_f1"] - h["val_macro_f1"]
                show_plot(px.line(h, x="epoch", y="gap", title="과적합 격차 (Train clean F1 − Val F1)", markers=True), 300)
        st.dataframe(h, hide_index=True, width="stretch")
        st.download_button("학습 기록 CSV", h.to_csv(index=False).encode("utf-8-sig"), file_name="z4_history.csv")
    else:
        st.info("results_z4/history.csv 없음")
    st.subheader("검증 데이터 성능 (val)")
    pr = preds_or_button(e, "perf")
    if pr is not None and len(pr):
        from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
        labels = list(range(len(CLASS_NAMES)))
        report = pd.DataFrame(classification_report(pr["target_id"], pr["pred"], labels=labels,
                            target_names=CLASS_NAMES, output_dict=True, zero_division=0)).T
        macro = report.loc["macro avg"]
        c = st.columns(4)
        for col, label, v in zip(c, ["Accuracy", "Macro Precision", "Macro Recall", "Macro F1"],
                                 [accuracy_score(pr["target_id"], pr["pred"]), macro["precision"], macro["recall"], macro["f1-score"]]):
            col.metric(label, f"{v:.4f}")
        cm = confusion_matrix(pr["target_id"], pr["pred"], labels=labels)
        if px is not None:
            norm = st.toggle("행 기준 정규화 (Recall)", value=True, key="perf_norm")
            z = cm / cm.sum(1, keepdims=True).clip(min=1) if norm else cm
            lab = [cname(i) for i in labels]
            show_plot(px.imshow(np.round(z, 2), x=lab, y=lab, text_auto=True, color_continuous_scale="Blues",
                                labels=dict(x="예측", y="정답"), title="Confusion Matrix (val)"), 620)
        st.dataframe(report.loc[CLASS_NAMES, ["precision", "recall", "f1-score", "support"]].round(3), width="stretch")
        st.download_button("검증 예측 CSV", pr.to_csv(index=False).encode("utf-8-sig"), file_name="z4_val_predictions.csv")
    if Z4_WEIGHTS.exists() and load_data()["meta"] is not None:
        _perf_timing()


def _perf_timing():
    st.subheader("추론 시간 측정")
    st.caption("Z4로 val 최대 20장을 실제로 추론해 1장당 시간을 재요 (사람 크롭·전처리 포함 / 모델 순전파만 따로).")
    if st.button("측정 시작", key="perf_time"):
        D = load_data()
        val = D["meta"][D["meta"]["split"] == "val"]
        if len(val) < 3:
            st.warning("추론 시간 측정에는 val 이미지가 3장 이상 필요합니다.")
            return
        sample = val.sample(min(20, len(val)), random_state=0)
        rows = []
        for m in chosen_models():
            tot, fw = [], []
            for r in sample.itertuples():
                ctx = dict(mode="dataset", key=f"t:{r.image_id}", image_id=r.image_id,
                           img=open_dataset_image(r.rel_path), kp=D["kps"].get(r.image_id))
                t0 = time.perf_counter()
                box, _ = person_box(m, ctx)
                x, _, _, _ = prepare_input(m, ctx["img"], box)
                _, ms = infer(m, x)
                tot.append((time.perf_counter() - t0) * 1000)
                fw.append(ms)
            rows.append(dict(모델=m["label"], **{"전체 ms/장": np.mean(tot[2:]), "순전파 ms/장": np.mean(fw[2:])}))
        st.dataframe(pd.DataFrame(rows).round(1), hide_index=True, width="stretch")
        st.caption(f"장치: {get_device()} · 처음 2장은 준비 시간이라 제외했어요.")


# =============================================================================
# 10. 사이드바 · 시작
# =============================================================================
PAGES = {
    "1. 홈": page_overview,
    "2. 운동 분류 & 기록": page_classify,
    "3. 스켈레톤 보기": page_skeleton,
    "4. ROI 실험": page_lab,
    "5. 자세 특징": page_features,
    "6. 자세 조건": page_conditions,
    "7. Grad-CAM": page_gradcam,
    "8. 성능 보기": page_performance,
}


def sidebar():
    with st.sidebar:
        st.markdown("### FitVision AI — Z4")
        st.caption("운동 분류 · 달력 기록 · 모델 분석")
        page = st.radio("페이지", list(PAGES), key="page", label_visibility="collapsed")
        st.caption("현재 기능: " + PAGE_HELP.get(page, ""))
        with st.expander("페이지별 기능 설명"):
            for name, desc in PAGE_HELP.items():
                st.markdown(f"- **{name}**: {desc}")
        st.divider()
        st.markdown("**고정 모델: Z4**")
        st.caption("ResNet18 · ImageNet Full Fine-tuning · EMA")
        st.caption("Faster R-CNN · Margin 30% · 320×320")
        if not Z4_WEIGHTS.exists():
            st.warning("results_z4/best.pt가 없습니다.")
        with st.expander("데이터 경로 설정", expanded=not active_data_path().exists()):
            with st.form("dataset_path_form"):
                new_path = st.text_input("데이터셋 폴더 또는 ZIP의 전체 경로",
                                         value=str(active_data_path()), key="fitness_path_input")
                st.caption("metadata.csv와 images/가 있는 폴더 또는 ZIP 파일을 지정하세요.")
                if st.form_submit_button("경로 적용 / 다시 읽기"):
                    clean_path = new_path.strip().strip('"').strip("'")
                    if clean_path:
                        st.session_state["fitness_data_path"] = clean_path
                        _load_data.clear()
                        feature_table.clear()
                        st.session_state.pop("pred_cache", None)
                        st.session_state.pop("pick", None)
                    else:
                        st.error("경로를 입력하세요.")
        D = load_data()
        with st.expander("파일 상태", expanded=D["meta"] is None):
            st.caption(f"데이터 경로: {active_data_path()}")
            st.caption(f"가중치 경로: {Z4_WEIGHTS}")
            st.caption(f"기록 경로: {LOG_FILE}")
            ok = lambda b: "✅" if b else "❌"
            for label, exists in [("데이터셋", D["meta"] is not None), ("keypoints.csv", bool(D["kps"])),
                                  ("pose_conditions.csv", D["cond"] is not None),
                                  *[(n, (Z4_OUT / n).exists()) for n in ("best.pt", "person_boxes.csv", "history.csv", "summary.json", "val_predictions.csv")],
                                  ("운동 기록 CSV", LOG_FILE.exists()), ("plotly", px is not None), ("ultralytics (선택)", _has("ultralytics"))]:
                st.caption(f"{ok(exists)} {label}")
            for msg in D["msgs"]:
                st.caption(msg)
    return page


def _has(mod):
    import importlib.util
    return importlib.util.find_spec(mod) is not None


def main():
    st.set_page_config(page_title="FitVision AI", page_icon="🏋️", layout="wide")
    style()
    page = sidebar()
    PAGES[page]()


if __name__ == "__main__":
    main()
