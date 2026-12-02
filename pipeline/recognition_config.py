"""影像识别（六类目标 + CLRNet 车道线）配置。

本模块与现有车载/正射/点云流水线完全独立，只服务于“影像识别”页面。
模型均为 ONNX，运行时不依赖 torch。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"

# YOLOv5s_road.pt 的 35 类中，本业务只保留这 6 类。
# 顺序即界面/日志中的固定展示顺序。
TARGET_CLASSES: dict[int, dict] = {
    8: {"name": "D60", "cn": "抛洒物", "color": (0, 140, 255)},
    10: {"name": "guard", "cn": "护栏", "color": (0, 200, 120)},
    11: {"name": "sign", "cn": "标志牌", "color": (255, 170, 0)},
    12: {"name": "fence", "cn": "栅栏", "color": (180, 90, 255)},
    13: {"name": "light", "cn": "信号灯", "color": (0, 0, 255)},
    14: {"name": "zt", "cn": "锥桶", "color": (0, 215, 255)},
}
CLASS_ORDER = [8, 10, 11, 12, 13, 14]
CLASS_CN = {k: v["cn"] for k, v in TARGET_CLASSES.items()}
CLASS_COLOR = {k: v["color"] for k, v in TARGET_CLASSES.items()}

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


# 两套官方 CLRNet R18 权重。样例数据是高速公路场景，TuSimple 权重的
# 车道线召回明显高于 CULane；默认用 TuSimple，CULane 保留为可切换预设。
#
# 与已有 CULane 部署（clr_resnet18_culane.py 派生配置）核对：
# num_points=72、n_strips=71、n_priors=192、输入 800x320、
# conf=0.40、nms=50、top_k=4、prior_ys=linspace(1,0,72) 均一致。
# 对方 ori_img_h=691、CUT_H=300 来自其相机取景（1080-389=691，
# 底部约 389px 为车头），属于数据专用裁剪，不能直接套用到任意分辨率；
# 本管线按比例裁剪。对 1920x1080 行车影像实测：CULane 官方 270/590
# 裁剪仅 6/100 张出线，裁剪比例约 0.30 时 96/100；默认仍用 TuSimple
# （99/100）。如需切换 CULane，建议同时把 lane_cut_ratio 调到约 0.30。
#
# TuSimple 运行时参数说明（2026-12 武汉 6755 张 1920x1080 抽样调优）：
# - 官方预处理 cut=160/720≈0.222；实测 1920x1080 行车影像用 0.25 能多召回
#   远处/贴边的车道边界（100 张随机样本：多车道图 78→84 张），且不影响近处
#   拟合，故默认 0.25。
# - conf 0.55 会漏掉与主车道相邻、被车辆或阴影遮挡的边界；0.35 + 后处理
#   （低分候选做标线支持度复核）在同样 100 张上把“至少一条线”从 92→99 张、
#   “≥2 条线”从 69→82 张，同时用支持度过滤掉护栏/绿化带伪线。
CLRNET_PRESETS = {
    "tusimple_r18": {
        "model": MODELS_DIR / "clrnet" / "clrnet_r18_tusimple.onnx",
        "cut_ratio": 0.25,
        "conf": 0.35,
        "topk": 6,
    },
    "culane_r18": {
        "model": MODELS_DIR / "clrnet" / "clrnet_r18_culane.onnx",
        "cut_ratio": 270.0 / 590.0,
        "conf": 0.40,
        "topk": 4,
    },
}


@dataclass
class RecognitionConfig:
    # ---- 模型 ----
    yolo_model: Path = MODELS_DIR / "yolov5s_road.onnx"
    # 默认 TuSimple；如需 CULane，改成 CLRNET_PRESETS["culane_r18"] 的对应值。
    clrnet_model: Path = CLRNET_PRESETS["tusimple_r18"]["model"]

    # ---- 车辆遮挡（仅用于绘制，不进 JSON） ----
    # YOLO11n COCO 车辆类：2 car / 3 motorcycle / 5 bus / 7 truck。
    # CLRNet 会在被车辆遮住的路段之外继续预测，直接连线会出现“车道线盖住车”的
    # 观感；这里用车辆框把折线断开，JSON 几何仍保留完整车道线。
    vehicle_model: Path = MODELS_DIR / "yolo11n.onnx"
    vehicle_imgsz: int = 640
    vehicle_conf: float = 0.30
    vehicle_iou: float = 0.45
    vehicle_class_ids: list[int] = field(default_factory=lambda: [2, 3, 5, 7])

    # ---- YOLOv5 ----
    yolo_imgsz: int = 1280
    yolo_conf: float = 0.25
    yolo_iou: float = 0.50
    yolo_class_ids: list[int] = field(default_factory=lambda: list(CLASS_ORDER))

    # ---- CLRNet (R18) ----
    # 结构参数必须与导出的 ONNX 一致，不能改。
    lane_input_w: int = 800
    lane_input_h: int = 320
    lane_num_points: int = 72
    lane_n_strips: int = 71
    lane_num_priors: int = 192

    # 运行时参数（默认按 TuSimple 预设；CULane 用 0.40/4/270:590）
    lane_conf: float = 0.35
    lane_nms_thres: float = 50.0  # 800 宽模型输入上的平均横向距离，不是 IoU
    lane_topk: int = 6

    # 预处理：默认裁掉画面下方 25%（越靠近车头，车道线越宽、越难拟合完整）。
    lane_cut_ratio: float = 0.25

    # 其他
    max_images: int | None = None  # None / 0 = 不限
    jpeg_quality: int = 92
