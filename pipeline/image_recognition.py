"""独立的影像识别流水线：YOLOv5 六类检测 + CLRNet 车道线。

运行时不依赖 torch：
- YOLOv5s_road.onnx（35 类，后处理只保留 6 类）
- clrnet_r18_culane.onnx（输出 192×78 原始预测，在本模块解码）

本模块只处理“图片目录 -> 同尺寸标注图 + 每图 JSON”，不涉及 CRS、SHP、
点云或现有车载/正射/比对流水线。
"""
from __future__ import annotations

import json
import os
import shutil
import time
from collections import Counter
from dataclasses import dataclass
from functools import cmp_to_key
from pathlib import Path
from typing import Callable

import numpy as np

from .imgio import imwrite_unicode
from .recognition_config import (
    CLASS_CN,
    CLASS_COLOR,
    IMAGE_EXTS,
    TARGET_CLASSES,
    RecognitionConfig,
)


class OutputExistsError(RuntimeError):
    """目标输出目录已存在，且调用方没有确认覆盖。"""

    def __init__(self, output_dir: Path):
        super().__init__(f"输出目录已存在：{output_dir}")
        self.output_dir = str(output_dir)


@dataclass
class Detection:
    class_id: int
    class_name: str
    class_cn: str
    score: float
    bbox: tuple[float, float, float, float]


@dataclass
class Lane:
    score: float
    points: list[tuple[float, float]]
    # 外侧补线：由白线掩膜 + Hough 追加的路缘实线，绘制时按道路边缘处理。
    edge: bool = False
    # 绘制/JSON 用的语义类别："edge"（道路边缘）或 "center"（中心/分隔线）。
    kind: str = ""


# ---------------------------------------------------------------------------
# 目录 / 文件
# ---------------------------------------------------------------------------

def scan_images(input_dir: str | os.PathLike) -> list[Path]:
    """扫描目录第一层的图片，按文件名排序。

    只处理第一层，不递归；隐藏文件忽略。
    """
    root = Path(input_dir).expanduser()
    if not root.is_dir():
        raise ValueError(f"图片目录不存在或不是目录：{root}")
    files = [
        p for p in root.iterdir()
        if p.is_file() and not p.name.startswith(".")
        and p.suffix.casefold() in IMAGE_EXTS
    ]
    files.sort(key=lambda p: p.name.casefold())
    return files


def derive_output_dir(input_dir: str | os.PathLike) -> Path:
    """`/path/foo` -> `/path/foo_direct`。"""
    root = Path(input_dir).expanduser().resolve()
    if root.parent == root:
        raise ValueError("不能对根目录执行影像识别")
    return root.parent / f"{root.name}_direct"


def prepare_output_dir(
    input_dir: str | os.PathLike,
    output_dir: str | os.PathLike,
    *,
    overwrite: bool = False,
) -> Path:
    """校验并准备输出目录。

    覆盖时只允许删除“输入目录同级、名称为 <输入目录名>_direct”的目录，
    防止前端传入任意路径造成误删。
    """
    inp = Path(input_dir).expanduser().resolve()
    # 这里不能用 resolve()：它会跟随符号链接，导致下面的临链接检查失效，
    # 覆盖时可能误删链接指向的真实目录。
    out = Path(output_dir).expanduser().absolute()
    expected = inp.parent / f"{inp.name}_direct"
    if out != expected:
        raise ValueError(f"输出目录必须是 {expected}，收到 {out}")
    if out == inp or out.parent != inp.parent:
        raise ValueError("输出目录必须是输入目录的同级 _direct 目录")
    if out.is_symlink():
        raise ValueError("输出目录是符号链接，拒绝清空")
    if out.exists():
        if not out.is_dir():
            raise ValueError(f"输出路径已存在但不是目录：{out}")
        if not overwrite:
            raise OutputExistsError(out)
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    return out


def _output_stems(images: list[Path]) -> dict[Path, str]:
    """生成互不冲突的输出主名；同名不同扩展时追加原扩展。"""
    counts = Counter(p.stem for p in images)
    stems: dict[Path, str] = {}
    for p in images:
        stem = p.stem
        if counts[p.stem] > 1:
            stem = f"{p.stem}_{p.suffix.lstrip('.').casefold()}"
        stems[p] = stem
    return stems


def load_image_bgr(path: str | os.PathLike) -> np.ndarray | None:
    """读取图片并处理 EXIF 方向，返回 BGR ndarray。"""
    try:
        from PIL import Image, ImageOps
        import cv2
    except Exception:
        return None
    try:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im)
            rgb = np.asarray(im.convert("RGB"))
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# ONNX Runtime
# ---------------------------------------------------------------------------

def available_providers() -> list[str]:
    try:
        import onnxruntime as ort
        return list(ort.get_available_providers())
    except Exception:
        return []


def select_providers() -> list[str]:
    """按平台优先级选择执行器；没有加速器时回退 CPU。"""
    avail = set(available_providers())
    preferred = [
        "CUDAExecutionProvider",      # Windows/Linux + onnxruntime-gpu
        "DmlExecutionProvider",       # Windows + onnxruntime-directml（任意 DX12 GPU）
        "CoreMLExecutionProvider",    # macOS
        "CPUExecutionProvider",
    ]
    chosen = [p for p in preferred if p in avail]
    return chosen or ["CPUExecutionProvider"]


def _new_session(model_path: str | os.PathLike, log_fn: Callable[[str], None] | None = None):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    providers = select_providers()
    try:
        sess = ort.InferenceSession(str(model_path), sess_options=so, providers=providers)
    except Exception:
        # CoreML/CUDA 对个别算子不支持时，退回 CPU，保证功能可用。
        sess = ort.InferenceSession(
            str(model_path), sess_options=so, providers=["CPUExecutionProvider"]
        )
    if log_fn:
        log_fn(f"ONNX 执行设备：{', '.join(sess.get_providers())}（{Path(model_path).name}）")
    return sess


# ---------------------------------------------------------------------------
# YOLOv5
# ---------------------------------------------------------------------------

class YoloV5OnnxDetector:
    """YOLOv5 ONNX 推理与六类后处理。"""

    def __init__(
        self,
        model_path: str | os.PathLike,
        *,
        imgsz: int = 1280,
        conf: float = 0.25,
        iou: float = 0.50,
        class_ids: list[int] | None = None,
        log_fn: Callable[[str], None] | None = None,
    ):
        if not Path(model_path).is_file():
            raise FileNotFoundError(f"YOLOv5 模型不存在：{model_path}")
        self.model_path = Path(model_path)
        self.imgsz = int(imgsz)
        # conf=0 会让全部 anchor 参与 NMS（十万级候选，直接卡死），
        # 这里做下限保护；正常界面范围是 0.05–0.95。
        self.conf = max(0.01, min(1.0, float(conf)))
        self.iou = max(0.01, min(0.99, float(iou)))
        self.class_ids = list(class_ids or TARGET_CLASSES.keys())
        self.session = _new_session(self.model_path, log_fn)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def _letterbox(self, img: np.ndarray) -> tuple[np.ndarray, float, int, int]:
        import cv2

        h, w = img.shape[:2]
        r = min(self.imgsz / float(w), self.imgsz / float(h))
        nw, nh = int(round(w * r)), int(round(h * r))
        dw, dh = self.imgsz - nw, self.imgsz - nh
        left, right = dw // 2, dw - dw // 2
        top, bottom = dh // 2, dh - dh // 2
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        padded = cv2.copyMakeBorder(
            resized, top, bottom, left, right,
            cv2.BORDER_CONSTANT, value=(114, 114, 114),
        )
        return padded, r, left, top

    @staticmethod
    def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thres: float) -> list[int]:
        order = np.argsort(scores)[::-1]
        keep: list[int] = []
        while order.size:
            i = int(order[0])
            keep.append(i)
            if order.size == 1:
                break
            rest = order[1:]
            xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
            yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
            xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
            yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
            inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
            area_i = max(0.0, boxes[i, 2] - boxes[i, 0]) * max(0.0, boxes[i, 3] - boxes[i, 1])
            area_o = np.maximum(0.0, boxes[rest, 2] - boxes[rest, 0]) * np.maximum(
                0.0, boxes[rest, 3] - boxes[rest, 1]
            )
            ovr = inter / (area_i + area_o - inter + 1e-9)
            order = rest[ovr <= iou_thres]
        return keep

    def detect(self, img: np.ndarray) -> list[Detection]:
        import cv2

        h, w = img.shape[:2]
        padded, r, pad_x, pad_y = self._letterbox(img)
        # YOLOv5 训练/导出使用 RGB，输入归一化到 0..1。
        blob = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        blob = blob.transpose(2, 0, 1).astype(np.float32) / 255.0
        blob = np.ascontiguousarray(blob[None, ...])

        pred = self.session.run([self.output_name], {self.input_name: blob})[0]
        pred = np.asarray(pred, dtype=np.float32)
        if pred.ndim == 3:
            pred = pred[0]
        if pred.ndim != 2 or pred.shape[1] < 6:
            return []
        # 正常 YOLOv5 导出为 (N, 5+nc)；若未来导出为 (5+nc, N)，在这里转置。
        if pred.shape[0] < pred.shape[1]:
            pred = pred.T
        nc = pred.shape[1] - 5
        if nc < 1:
            return []

        obj = pred[:, 4]
        cls = pred[:, 5:5 + nc]
        detections: list[Detection] = []
        for cid in self.class_ids:
            if cid >= nc:
                continue
            scores = obj * cls[:, cid]
            idx = np.where(scores >= self.conf)[0]
            if idx.size == 0:
                continue
            xywh = pred[idx, :4]
            conf = scores[idx]
            x1 = (xywh[:, 0] - xywh[:, 2] / 2.0 - pad_x) / r
            y1 = (xywh[:, 1] - xywh[:, 3] / 2.0 - pad_y) / r
            x2 = (xywh[:, 0] + xywh[:, 2] / 2.0 - pad_x) / r
            y2 = (xywh[:, 1] + xywh[:, 3] / 2.0 - pad_y) / r
            boxes = np.stack([x1, y1, x2, y2], axis=1)
            boxes[:, 0::2] = np.clip(boxes[:, 0::2], 0, w - 1)
            boxes[:, 1::2] = np.clip(boxes[:, 1::2], 0, h - 1)
            keep = self._nms(boxes, conf, self.iou)
            meta = TARGET_CLASSES.get(cid, {"name": str(cid), "cn": str(cid)})
            for k in keep:
                b = boxes[k]
                detections.append(Detection(
                    class_id=int(cid),
                    class_name=str(meta["name"]),
                    class_cn=str(meta["cn"]),
                    score=float(conf[k]),
                    bbox=(float(b[0]), float(b[1]), float(b[2]), float(b[3])),
                ))
        detections.sort(key=lambda d: d.score, reverse=True)
        return detections


# ---------------------------------------------------------------------------
# CLRNet
# ---------------------------------------------------------------------------

def _lane_marking_support(img: np.ndarray, lane: Lane) -> float:
    """车道线折线附近的“路面标线”支持度。

    在每个采样点所在行，检查左右各 8px 内是否存在明显亮于局部路面的像素
    （白色/黄色标线），返回支持点占比。只用于低置信度候选的二次确认：
    分数高的主车道不做限制，避免把模型正常的横向偏移误判成假线。
    """
    import cv2

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    hit = 0
    total = 0
    for x, y in lane.points:
        xi, yi = int(round(x)), int(round(y))
        if xi < 0 or xi >= w or yi < 0 or yi >= h:
            continue
        row = gray[yi, max(0, xi - 8):min(w, xi + 9)].astype(np.int16)
        wide = gray[yi, max(0, xi - 30):min(w, xi + 31)].astype(np.int16)
        if row.size == 0 or wide.size == 0:
            continue
        if row.max() > 150 and (row.max() - np.median(wide)) > 25:
            hit += 1
        total += 1
    return hit / total if total else 0.0


def _lane_xy(lane: Lane) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.array([p[1] for p in lane.points], dtype=np.float64),
        np.array([p[0] for p in lane.points], dtype=np.float64),
    )


def _compare_lane_order(a: Lane, b: Lane) -> int:
    """按重叠 y 范围内的横向位置比较两条车道，返回 a 是否在 b 左侧。

    不能直接用整条折线的平均 x：一条只存在于远处的短边界和一条贯穿近处的
    长边界平均 x 可能相同，导致颜色/JSON 顺序错乱。这里优先比较两条线共同
    覆盖的 y 区间（取中位数），没有重叠时才在最近端点处比较。
    """
    ya, xa = _lane_xy(a)
    yb, xb = _lane_xy(b)
    lo = max(float(ya.min()), float(yb.min()))
    hi = min(float(ya.max()), float(yb.max()))
    if hi - lo >= 30.0:
        yy = np.linspace(lo, hi, 17)
        diff = float(np.median(np.interp(yy, ya, xa) - np.interp(yy, yb, xb)))
    else:
        y = max(float(ya.min()), float(yb.min()))
        diff = float(np.interp(y, ya, xa) - np.interp(y, yb, xb))
    return -1 if diff < 0 else 1


def _sort_lanes(lanes: list[Lane]) -> list[Lane]:
    return sorted(lanes, key=cmp_to_key(_compare_lane_order))


def _crossing_pairs(lanes: list[Lane], threshold: float) -> list[tuple[int, float]]:
    """返回横向顺序发生严重反转的相邻车道对 (左线索引, 最大反转像素)。

    正常车道边界不会互相穿过；交叉通常意味着模型把停止线、导向箭头或
    路口另一条车道误当成了当前车道的边界。轻微交叠（远处灭点附近）不处理。
    """
    pairs: list[tuple[int, float]] = []
    for i in range(len(lanes) - 1):
        ya, xa = _lane_xy(lanes[i])
        yb, xb = _lane_xy(lanes[i + 1])
        lo = max(float(ya.min()), float(yb.min()))
        hi = min(float(ya.max()), float(yb.max()))
        if hi - lo < 30.0:
            continue
        yy = np.linspace(lo, hi, 64)
        overlap = float(np.max(np.maximum(
            0.0, np.interp(yy, ya, xa) - np.interp(yy, yb, xb)
        )))
        if overlap > threshold:
            pairs.append((i, overlap))
    return pairs


def _enforce_pair_order(left: Lane, right: Lane) -> tuple[Lane, Lane]:
    """把一对车道在重叠区内的横向位置强制为“左线在左”。

    只在上/下端预测互换了位置时使用（例如两条真实边界在远处交叉）。
    取两条线的上下包络，交叉点处连续，不会产生断线。
    """
    ya, xa = _lane_xy(left)
    yb, xb = _lane_xy(right)
    lo = max(float(ya.min()), float(yb.min()))
    hi = min(float(ya.max()), float(yb.max()))
    if hi - lo < 30.0:
        return left, right
    yy = np.linspace(lo, hi, 64)
    ax = np.interp(yy, ya, xa)
    bx = np.interp(yy, yb, xb)
    low = np.minimum(ax, bx)
    high = np.maximum(ax, bx)

    def _apply(lane: Lane, target: np.ndarray) -> Lane:
        ys, xs = _lane_xy(lane)
        mask = (ys >= lo) & (ys <= hi)
        if not mask.any():
            return lane
        new_x = np.interp(ys[mask], yy, target)
        pts = list(lane.points)
        for idx, nx in zip(np.where(mask)[0], new_x):
            pts[int(idx)] = (float(nx), float(pts[int(idx)][1]))
        return Lane(score=lane.score, points=pts, edge=lane.edge)

    return _apply(left, low), _apply(right, high)


def _response_map(img: np.ndarray) -> np.ndarray:
    """白线相对路面的亮度响应（top-hat），用于车道吸附与外侧标线提取。"""
    import cv2

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    resp = gray - cv2.GaussianBlur(gray, (0, 0), 8)
    resp[: int(img.shape[0] * 0.28), :] = 0
    return resp


def _lane_normals(points: list[tuple[float, float]]) -> tuple[np.ndarray, np.ndarray]:
    pts = np.asarray(points, dtype=np.float64)
    tang = np.gradient(pts, axis=0)
    norm = np.stack([tang[:, 1], -tang[:, 0]], axis=1)
    norm /= (np.linalg.norm(norm, axis=1, keepdims=True) + 1e-9)
    return pts, norm


def _sample_response(resp: np.ndarray, pts: np.ndarray) -> np.ndarray:
    h, w = resp.shape
    xi = np.clip(np.round(pts[:, 0]).astype(int), 0, w - 1)
    yi = np.clip(np.round(pts[:, 1]).astype(int), 0, h - 1)
    return resp[yi, xi]


def _smooth_lane(lane: Lane) -> Lane:
    """鲁棒多项式平滑，抑制车道折线的锯齿和局部歪斜。"""
    if len(lane.points) < 12:
        return lane
    pts = np.asarray(lane.points, dtype=np.float64)
    ys, xs = pts[:, 1], pts[:, 0]
    span = float(ys.max() - ys.min())
    if span < 80:
        return lane
    deg = 2 if span >= 200 and len(pts) >= 18 else 1
    keep = np.ones(len(pts), dtype=bool)
    coef = np.polyfit(ys, xs, deg)
    for _ in range(3):
        if keep.sum() < deg + 2:
            return lane
        coef = np.polyfit(ys[keep], xs[keep], deg)
        resid = np.abs(np.polyval(coef, ys) - xs)
        mad = float(np.median(resid[keep])) + 1e-6
        new_keep = resid <= max(10.0, 3.0 * mad)
        if new_keep.sum() < deg + 2:
            break
        if np.array_equal(new_keep, keep):
            break
        keep = new_keep
    xfit = np.polyval(coef, ys)
    # 平滑量做上限保护，避免把真实弯道拉直。
    delta = np.clip(xfit - xs, -18.0, 18.0)
    xs2 = xs + delta
    return Lane(
        score=lane.score,
        points=[(float(x), float(y)) for x, y in zip(xs2, ys)],
        edge=lane.edge,
    )


def _snap_lane_to_marking(lane: Lane, resp: np.ndarray) -> Lane:
    """低置信度车道沿法线整体吸附到最近的白色标线。

    只处理标线支持度低的候选（<0.35），且限制偏移不超过 50px、必须有明显
    提升，避免把已经贴合的正常车道拉到护栏/围栏等亮结构上。
    """
    if len(lane.points) < 6:
        return lane
    pts, norm = _lane_normals(lane.points)
    base = _sample_response(resp, pts)
    base_sup = float((base >= 10.0).mean())
    if base_sup >= 0.35:
        return lane
    best_sup, best_d = base_sup, 0.0
    for d in np.arange(-50.0, 50.1, 2.0):
        shifted = pts + norm * d
        s = float((_sample_response(resp, shifted) >= 10.0).mean())
        if s > best_sup + 1e-6:
            best_sup, best_d = s, float(d)
    if best_sup < 0.38 or best_sup - base_sup < 0.12:
        return lane
    shifted = pts + norm * best_d
    shifted[:, 0] = np.clip(shifted[:, 0], 0, resp.shape[1] - 1)
    shifted[:, 1] = np.clip(shifted[:, 1], 0, resp.shape[0] - 1)
    return Lane(
        score=lane.score,
        points=[(float(x), float(y)) for x, y in shifted],
        edge=lane.edge,
    )


def _line_mask(img: np.ndarray) -> np.ndarray:
    """白色标线掩膜：top-hat + 低饱和 + 连通域清理。"""
    import cv2

    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1].astype(np.float32)
    val = hsv[:, :, 2].astype(np.float32)
    resp = gray - cv2.GaussianBlur(gray, (0, 0), 8)
    mask = ((resp > 13) & (sat < 110) & (val > 85)).astype(np.uint8) * 255
    mask[: int(h * 0.30), :] = 0
    n, lab, stats, _cent = cv2.connectedComponentsWithStats(mask, 8)
    # 逐连通域用 lab == i 做全图比较在 3000 万像素图上非常慢（实测 7s+），
    # 这里改成一次 LUT 映射；大图的车道后处理耗时主要在掩膜清理这一步。
    keep = (
        (stats[1:, cv2.CC_STAT_AREA] >= 90)
        & (np.maximum(
            stats[1:, cv2.CC_STAT_WIDTH], stats[1:, cv2.CC_STAT_HEIGHT]
        ) >= 25)
    )
    lut = np.zeros(n, dtype=np.uint8)
    lut[1:][keep] = 255
    out = lut[lab]
    return out, resp


def _hough_line_groups(mask: np.ndarray) -> list[dict]:
    """Hough 线段按角度/截距聚类，返回候选直线。"""
    import cv2

    segs = cv2.HoughLinesP(
        mask, 1, np.pi / 360, threshold=25,
        minLineLength=40, maxLineGap=40,
    )
    if segs is None:
        return []
    h = mask.shape[0]
    items = []
    for x1, y1, x2, y2 in segs.reshape(-1, 4):
        if y1 == y2:
            continue
        a = (x2 - x1) / float(y2 - y1)
        b = x1 - a * y1
        length = float(np.hypot(x2 - x1, y2 - y1))
        items.append((length, a, b, (int(x1), int(y1), int(x2), int(y2))))
    items.sort(reverse=True)
    groups: list[dict] = []
    for length, a, b, seg in items:
        for g in groups:
            if abs(g["a"] - a) < 0.35 and abs(
                g["a"] * h * 0.55 + g["b"] - (a * h * 0.55 + b)
            ) < 26:
                g["segs"].append(seg)
                g["len"] += length
                g["a"] = (g["a"] * g["weight"] + a * length) / (g["weight"] + length)
                g["b"] = (g["b"] * g["weight"] + b * length) / (g["weight"] + length)
                g["weight"] += length
                break
        else:
            groups.append({"a": a, "b": b, "len": length, "weight": length, "segs": [seg]})
    return groups


def _refit_line(mask: np.ndarray, a: float, b: float, y0: int, y1: int) -> tuple[float, float, float]:
    """把候选直线局部吸附到掩膜上的实际白线中心，返回 (a, b, 覆盖率)。"""
    h, w = mask.shape
    ys: list[float] = []
    xs: list[float] = []
    for y in range(max(0, y0), min(h - 1, y1), 2):
        pred = a * y + b
        lo = max(0, int(pred) - 14)
        hi = min(w, int(pred) + 15)
        if hi - lo < 3:
            continue
        row = mask[y, lo:hi]
        idx = np.flatnonzero(row)
        if idx.size == 0:
            continue
        # 取离预测位置最近的连续白线段的中心。
        splits = np.where(np.diff(idx) > 1)[0]
        starts = np.concatenate(([0], splits + 1))
        ends = np.concatenate((splits, [idx.size - 1]))
        best = None
        for s, e in zip(starts, ends):
            center = lo + (idx[s] + idx[e]) / 2.0
            dist = abs(center - pred)
            if best is None or dist < best[0]:
                best = (dist, center)
        if best is not None and best[0] <= 12:
            ys.append(float(y))
            xs.append(float(best[1]))
    if len(ys) < 10:
        return a, b, 0.0
    Y = np.array(ys)
    X = np.array(xs)
    aa, bb = np.polyfit(Y, X, 1)
    for _ in range(2):
        r = np.abs(aa * Y + bb - X)
        keep = r <= max(5.0, float(np.median(r)) * 2.0)
        if keep.sum() < 8:
            break
        aa, bb = np.polyfit(Y[keep], X[keep], 1)
    # 覆盖率按候选自身 y 范围内每 2px 一行统计。
    total = max(1, (y1 - y0) // 2)
    return float(aa), float(bb), min(1.0, len(ys) / float(total))


def _lane_at(lane: Lane, y: float) -> float:
    ys = np.array([p[1] for p in lane.points], dtype=np.float64)
    xs = np.array([p[0] for p in lane.points], dtype=np.float64)
    order = np.argsort(ys)
    return float(np.interp(y, ys[order], xs[order]))


def _strip_is_offroad(img: np.ndarray, a: Lane, b: Lane) -> bool:
    """判断两条线之间的区域是否像“绿化带/护栏”而不是路面。

    真实路缘与相邻车道之间是沥青/水泥路面：亮度较高、饱和度低、绿色植被少；
    护栏顶部、绿化带边缘则偏暗、偏绿或饱和度偏高。
    """
    import cv2

    h, w = img.shape[:2]
    ya = np.array([p[1] for p in a.points])
    yb = np.array([p[1] for p in b.points])
    lo = max(float(ya.min()), float(yb.min()))
    hi = min(float(ya.max()), float(yb.max()))
    if hi - lo < 30:
        return False
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    greens: list[float] = []
    vals: list[float] = []
    sats: list[float] = []
    for t in (0.15, 0.30, 0.50, 0.70, 0.85):
        y = int(round(lo + (hi - lo) * t))
        if y < 2 or y >= h - 2:
            continue
        xa = _lane_at(a, y)
        xb = _lane_at(b, y)
        x0 = int(min(xa, xb) + 15)
        x1 = int(max(xa, xb) - 15)
        if x1 - x0 < 10:
            continue
        xs = np.linspace(x0, x1, 30).astype(int)
        xs = np.clip(xs, 0, w - 1)
        patch = hsv[np.full_like(xs, y), xs]
        hue = patch[:, 0]
        sat = patch[:, 1]
        val = patch[:, 2]
        greens.append(float(((hue >= 30) & (hue <= 95) & (sat > 55) & (val > 35)).mean()))
        vals.append(float(val.mean()))
        sats.append(float(sat.mean()))
    if not greens:
        return False
    green = float(np.median(greens))
    mean_v = float(np.median(vals))
    mean_s = float(np.median(sats))
    # 高饱和区域：绿化带、红色人行道/铺装，不是车道之间的沥青路面。
    return green > 0.15 or mean_s > 45 or (mean_v < 110 and mean_s > 35)


def _point_in_boxes(x: float, y: float, boxes, pad: float) -> bool:
    for x1, y1, x2, y2 in boxes:
        if x1 - pad <= x <= x2 + pad and y1 - pad <= y <= y2 + pad:
            return True
    return False


def _vehicle_overlap_fraction(lane: Lane, boxes, pad: float) -> float:
    """车道折线点落在车辆框内的比例（用于剔除车身上的伪线）。"""
    if not boxes:
        return 0.0
    pts = np.asarray(lane.points, dtype=np.float64)
    if len(pts) == 0:
        return 0.0
    inside = np.zeros(len(pts), dtype=bool)
    for x1, y1, x2, y2 in boxes:
        inside |= (
            (pts[:, 0] >= x1 - pad) & (pts[:, 0] <= x2 + pad)
            & (pts[:, 1] >= y1 - pad) & (pts[:, 1] <= y2 + pad)
        )
    return float(inside.mean())


def _lane_length(lane: Lane) -> float:
    """车道折线的实际长度（像素）。"""
    pts = np.asarray(lane.points, dtype=np.float64)
    if len(pts) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())


def _poly_perp_distance(a: Lane, b: Lane) -> float | None:
    """两条折线在重叠 y 区间内的垂向距离中位数。

    车道线折线常常接近水平（路口、宽视场），直接比较同一行的横向距离会把
    相邻车道算得很远；这里按点到折线的最短距离计算，结果与折线走向无关。
    """
    pa = np.asarray(a.points, dtype=np.float64)
    pb = np.asarray(b.points, dtype=np.float64)
    if len(pa) < 2 or len(pb) < 2:
        return None
    lo = max(float(pa[:, 1].min()), float(pb[:, 1].min()))
    hi = min(float(pa[:, 1].max()), float(pb[:, 1].max()))
    if hi - lo < 30.0:
        return None
    sel = pa[(pa[:, 1] >= lo) & (pa[:, 1] <= hi)]
    if len(sel) < 4:
        return None
    sel = sel[:: max(1, len(sel) // 24)]
    seg_a = pb[:-1]
    seg_ab = pb[1:] - seg_a
    seg_l2 = (seg_ab * seg_ab).sum(axis=1)
    dists: list[float] = []
    for p in sel:
        ap = p - seg_a
        t = np.clip((ap * seg_ab).sum(axis=1) / np.maximum(seg_l2, 1e-9), 0.0, 1.0)
        proj = seg_a + seg_ab * t[:, None]
        dists.append(float(np.min(np.linalg.norm(p - proj, axis=1))))
    return float(np.median(dists))


def _local_gap_and_width(
    cand: Lane,
    anchor: Lane,
    lanes: list[Lane],
    side: str,
) -> tuple[float, float | None]:
    """候选线与锚定车道的横向间距，以及该纵向范围内一条车道的宽度。

    透视下越远的车道越窄，用整幅画面的中位间距判断“离得太近”会误杀远处
    的路缘线（1164 左侧路缘与左分隔线在远端只隔一百多像素，但在该行附近
    的局部尺度下已经是正常的间距）。这里只在候选线自身覆盖的行上按同一行
    横向距离测量，车道宽度取锚定车道与它内侧最近车道在同一行上的横向间距。
    """
    ya = np.array([p[1] for p in anchor.points], dtype=np.float64)
    yc = np.array([p[1] for p in cand.points], dtype=np.float64)
    lo = max(float(ya.min()), float(yc.min()))
    hi = min(float(ya.max()), float(yc.max()))
    if hi - lo < 30.0:
        return 0.0, None
    yy = np.linspace(lo, hi, 24)
    gap = float(np.median(np.abs(
        [_lane_at(cand, y) - _lane_at(anchor, y) for y in yy]
    )))
    best_width: float | None = None
    for other in lanes:
        if other is anchor:
            continue
        yo = np.array([p[1] for p in other.points], dtype=np.float64)
        lo2 = max(lo, float(yo.min()))
        hi2 = min(hi, float(yo.max()))
        if hi2 - lo2 < 30.0:
            continue
        yy2 = np.linspace(lo2, hi2, 17)
        dx = np.array([_lane_at(other, y) - _lane_at(anchor, y) for y in yy2])
        inner = dx > 0 if side == "left" else dx < 0
        if not inner.any():
            continue
        width = float(np.median(np.abs(dx[inner])))
        if width > 1.0 and (best_width is None or width < best_width):
            best_width = width
    return gap, best_width


def _vehicle_just_beyond(
    lane: Lane,
    side: int,
    boxes,
    width: int,
) -> bool:
    """车道线外侧紧邻位置是否有车辆。

    线外紧邻车辆说明外面还有一条车道（相邻车道或路边停车带），这条线是
    车道分隔线；否则最外侧线就是道路边缘。宽视场/鱼眼影像里真正的折线
    法线方向可能接近竖直，因此沿画面水平方向扫描。要求 0.25 个画面宽度
    内至少 3 个采样行命中，且最近命中在 0.05 个画面宽度以内（车辆真正
    贴着这条线），避免把隔着绿化带/辅路的远处车辆算成相邻车道。
    """
    if not boxes:
        return False
    pts = np.asarray(lane.points, dtype=np.float64)
    if len(pts) < 2:
        return False
    near = max(6.0, 0.01 * width)
    far = 0.25 * width
    closest = far + 1.0
    hits = 0
    for t in np.linspace(0.10, 0.90, 12):
        x, y = pts[int(round(t * (len(pts) - 1)))]
        hit: float | None = None
        unusable = False
        # 采样点本身落在车辆框内：只有这辆车只压在线外侧（相邻车道的车
        # 紧贴标线）才算“线外有车”；若车框同时罩住了车道内侧（自车引擎
        # 盖、横穿车流的误检大框），则该采样行不可用。
        for x1, y1, x2, y2 in boxes:
            if not (x1 <= x <= x2 and y1 <= y <= y2):
                continue
            covers_inner = (
                x1 <= x - 10.0 if side > 0 else x2 >= x + 10.0
            )
            if covers_inner:
                unusable = True
            else:
                hit = near
            break
        if unusable:
            continue
        if hit is None:
            for d in range(int(near), int(far), 4):
                xx = x + side * d
                if xx < 0 or xx >= width:
                    break
                if _point_in_boxes(float(xx), float(y), boxes, 0.0):
                    hit = float(d)
                    break
        if hit is not None:
            hits += 1
            closest = min(closest, hit)
    return hits >= 3 and closest <= max(0.05 * width, 24.0)


def _scan_marking_support(
    mask: np.ndarray,
    a: float,
    b: float,
    y0: float,
    y1: float,
    boxes,
    pad: float,
    half: int = 14,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """沿直线逐行寻找白色标线中心。

    返回 (ys, xs, hit, blocked)：hit 表示该行 ±half 内存在标线；blocked
    表示该行预测位置落在车辆框内（已知遮挡，不计入覆盖率分母，也不把车身
    亮边当作标线证据）。没有命中时 xs 保留直线预测值。
    """
    h, w = mask.shape
    y_lo = max(0, int(y0))
    y_hi = min(h - 1, int(y1))
    if y_hi <= y_lo:
        empty = np.zeros(0)
        return empty, empty, np.zeros(0, bool), np.zeros(0, bool)
    ys = np.arange(y_lo, y_hi + 1, 2, dtype=np.float64)
    pred = a * ys + b
    yi = ys.astype(np.int64)
    xi = np.round(pred).astype(np.int64)

    blocked = np.zeros(len(ys), dtype=bool)
    for x1, y1, x2, y2 in boxes:
        blocked |= (
            (pred >= x1 - pad) & (pred <= x2 + pad)
            & (ys >= y1 - pad) & (ys <= y2 + pad)
        )

    # 向量化取每行 pred±half 的一维窗口；逐行 Python 循环在 3000 万像素图上
    # 会占用十几秒，这里一次 gather 完成。
    offsets = np.arange(-half, half + 1)
    cols = np.clip(xi[:, None] + offsets[None, :], 0, w - 1)
    vals = (mask[yi[:, None], cols] > 0).astype(np.int32)
    # 去掉窗口最外侧 2px，避免把远处结构算成当前线的支持。
    inner = vals[:, 2:-2]
    inner_cols = cols[:, 2:-2]
    counts = inner.sum(axis=1)
    wx = (inner * inner_cols).sum(axis=1)
    valid_x = (xi >= 0) & (xi < w)
    hit = (counts > 0) & ~blocked & valid_x
    xs = pred.copy()
    centers = np.where(counts > 0, wx / np.maximum(1, counts), pred)
    xs[hit] = centers[hit]
    return ys, xs, hit, blocked


def _longest_hit_run(hit: np.ndarray, max_gap: int) -> tuple[int, int]:
    """返回最长连续命中区间（允许中间缺行不超过 max_gap）。"""
    best = (-1, -1)
    n = len(hit)
    i = 0
    while i < n:
        if not hit[i]:
            i += 1
            continue
        start = i
        last = i
        gap = 0
        j = i + 1
        while j < n:
            if hit[j]:
                last = j
                gap = 0
            else:
                gap += 1
                if gap > max_gap:
                    break
            j += 1
        if last - start > best[1] - best[0]:
            best = (start, last)
        i = j
    return best


def _grow_hit_run(hit: np.ndarray, i0: int, i1: int, max_gap: int) -> tuple[int, int]:
    """从 [i0, i1] 向两侧生长命中区间，允许跨过车辆/树干的短暂空档。"""
    left = i0
    gap = 0
    j = i0 - 1
    while j >= 0:
        if hit[j]:
            left = j
            gap = 0
        else:
            gap += 1
            if gap > max_gap:
                break
        j -= 1
    right = i1
    gap = 0
    j = i1 + 1
    while j < len(hit):
        if hit[j]:
            right = j
            gap = 0
        else:
            gap += 1
            if gap > max_gap:
                break
        j += 1
    return left, right


def _fit_hit_line(ys: np.ndarray, xs: np.ndarray, hit: np.ndarray):
    if int(hit.sum()) < 8:
        return None
    Y = ys[hit]
    X = xs[hit]
    a, b = np.polyfit(Y, X, 1)
    for _ in range(2):
        r = np.abs(a * Y + b - X)
        med = float(np.median(r))
        keep = r <= max(4.0, med * 2.5)
        if int(keep.sum()) < 8:
            break
        a, b = np.polyfit(Y[keep], X[keep], 1)
    return float(a), float(b)


def _hit_runs(hit: np.ndarray, max_gap: int) -> list[tuple[int, int]]:
    """把命中序列切成若干连续区间（允许中间缺行不超过 max_gap）。"""
    runs: list[tuple[int, int]] = []
    n = len(hit)
    i = 0
    while i < n:
        if not hit[i]:
            i += 1
            continue
        start = i
        last = i
        gap = 0
        j = i + 1
        while j < n:
            if hit[j]:
                last = j
                gap = 0
            else:
                gap += 1
                if gap > max_gap:
                    break
            j += 1
        runs.append((start, last))
        i = j
    return runs


def _side_road_stats(img: np.ndarray, lane: Lane, side: int) -> tuple[float, float]:
    """采样折线一侧（side=±1）的亮度和绿色比例。

    用于判断候选线内侧是不是路面：自车金属架、白车车身等亮结构会把
    “内侧亮度”拉到 200 以上，真正贴着路面的标线内侧则是深色沥青。
    """
    import cv2

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, w = img.shape[:2]
    pts = np.asarray(lane.points, dtype=np.float64)
    if len(pts) < 2:
        return 255.0, 1.0
    vals: list[float] = []
    greens: list[float] = []
    for t in np.linspace(0.15, 0.85, 7):
        x, y = pts[int(round(t * (len(pts) - 1)))]
        x0 = int(round(x + side * 15))
        x1 = int(round(x + side * 40))
        lo, hi = sorted((x0, x1))
        lo = max(0, lo)
        hi = min(w, hi)
        if hi - lo < 3:
            continue
        yi = int(np.clip(round(y), 0, h - 1))
        strip = hsv[yi, lo:hi]
        vals.append(float(np.median(strip[:, 2])))
        greens.append(float(((strip[:, 0] >= 30) & (strip[:, 0] <= 95)
                             & (strip[:, 1] > 55) & (strip[:, 2] > 35)).mean()))
    if not vals:
        return 255.0, 1.0
    return float(np.median(vals)), float(np.median(greens))


def _detect_outer_edges(
    img: np.ndarray,
    lanes: list[Lane],
    vehicle_boxes: list[tuple[float, float, float, float]] | None = None,
    detections: list[Detection] | None = None,
) -> list[Lane]:
    """从白色标线掩膜中补充最外侧路缘/车道边界。

    CLRNet 的 TuSimple 权重偏向本车道两侧，外侧路缘实线有时完全不输出。
    这里只补充“当前车道外侧、证据充分”的实线，每侧最多一条；且仅当最外侧
    车道本身是虚线/低支持度时才启用，避免在已经贴合的道路边上多画一条。

    Hough 分组会混入远处同线结构，因此先用分组自身范围找连续支持段，再沿
    标线向两侧延伸（允许跨过车辆遮挡/树干的短空档），最后用车体亮边过滤，
    避免把车身棱线补成车道线。
    """
    if not lanes:
        return []
    max_extra = max(0, 4 - len(lanes))
    if max_extra == 0:
        return []
    boxes = list(vehicle_boxes or [])
    h, w = img.shape[:2]
    pad = max(4.0, 0.004 * w)
    mask, resp = _line_mask(img)
    # 护栏检测框里的亮线是金属梁顶面，不是路面标线：从白线掩膜中抹掉，
    # 避免把护栏当成路缘补线。检测框通常比梁体本身松，向下会盖住紧贴
    # 护栏的路面边线（虚线），因此只抹掉框的上部 2/3。
    for d in (detections or []):
        if getattr(d, "class_cn", "") != "护栏":
            continue
        x1, y1, x2, y2 = d.bbox
        y2m = y1 + 0.66 * max(0.0, y2 - y1)
        mask[
            max(0, int(y1)):min(h, int(y2m) + 1),
            max(0, int(x1)):min(w, int(x2) + 1),
        ] = 0
    groups = _hough_line_groups(mask)
    if not groups:
        return []
    ordered = _sort_lanes(lanes)
    leftmost, rightmost = ordered[0], ordered[-1]

    def _side_allowed(side: str) -> bool:
        """是否需要在这一侧补路缘线。

        最外侧 CLRNet 车道贴合实线（支持度高）时它本身就是道路边缘，不再
        补线；它是虚线/低支持度候选，或线外紧邻车辆（说明外面还有一条
        车道）时，才继续向外找真正的路缘。
        """
        lan = leftmost if side == "left" else rightmost
        if len(lanes) < 2 or _lane_marking_support(img, lan) < 0.50:
            return True
        return _vehicle_just_beyond(
            lan, -1 if side == "left" else 1, boxes, w,
        )

    candidates: list[dict] = []
    min_y = int(h * 0.30)
    for g in groups:
        if g["len"] < 150:
            continue
        pts = []
        for x1, y1, x2, y2 in g["segs"]:
            pts += [(y1, x1), (y2, x2)]
        P = np.array(pts, np.float64)
        if len(P) < 4:
            continue
        y0 = int(max(min_y, P[:, 0].min()))
        y1 = int(min(h - 1, P[:, 0].max()))
        if y1 - y0 < 60:
            continue
        ga, gb = np.polyfit(P[:, 0], P[:, 1], 1)

        # 1) 先在分组自身范围内找连续支持段，剔除与远处同线结构混在一起的组。
        ys, xs, hit, _blocked = _scan_marking_support(
            mask, ga, gb, y0, y1, boxes, pad
        )
        if int(hit.sum()) < 12:
            continue
        # 同一个 Hough 分组里可能有几段互不相连的共线结构（路缘线 + 远处
        # 护栏/树冠边缘）。取支持最多的 1~2 段分别评估，避免最长的那段
        # 把真正的路缘线挤掉。
        runs = _hit_runs(hit, max_gap=30)
        runs = [
            (rs, re) for rs, re in runs
            if int(hit[rs:re + 1].sum()) >= 20 and ys[re] - ys[rs] >= 60
        ]
        runs.sort(
            key=lambda r: (ys[r[1]] - ys[r[0]], int(hit[r[0]:r[1] + 1].sum())),
            reverse=True,
        )
        if not runs:
            continue
        max_runs = 2 if g["len"] >= 800 else 1
        for s, e in runs[:max_runs]:
            fit = _fit_hit_line(ys[s:e + 1], xs[s:e + 1], hit[s:e + 1])
            if fit is None:
                continue
            a, b = fit

            # 2) 沿拟合线向上下延伸，允许跨过车辆/树干的短暂遮挡。
            ext = 1400.0
            ey0 = max(min_y, ys[s] - ext)
            ey1 = min(h - 1, ys[e] + ext)
            ys2, xs2, hit2, blocked2 = _scan_marking_support(
                mask, a, b, ey0, ey1, boxes, pad
            )
            if len(ys2) == 0 or int(hit2.sum()) < 12:
                continue
            i0 = int(np.searchsorted(ys2, ys[s]))
            i1 = int(np.searchsorted(ys2, ys[e], side="right")) - 1
            i0 = max(0, min(i0, len(ys2) - 1))
            i1 = max(i0, min(i1, len(ys2) - 1))
            if not hit2[i0:i1 + 1].any():
                i0, i1 = _longest_hit_run(hit2, max_gap=30)
                if i0 < 0:
                    continue
            else:
                # 只跨过很短的无标线空档：延伸出去几十像素还没有漆，说明
                # 拟合线已经离开这条标线（例如贴着护栏的虚线延伸到护栏
                # 顶面的白边上），继续长会把别的结构接进来。
                gap_rows = max(10, int(round(0.02 * h / 2.0)))
                i0, i1 = _grow_hit_run(hit2, i0, i1, max_gap=gap_rows)

            # 3) 用延伸后的支持点重新拟合，并按支持覆盖率过滤。
            fit = _fit_hit_line(ys2[i0:i1 + 1], xs2[i0:i1 + 1], hit2[i0:i1 + 1])
            if fit is None:
                continue
            a, b = fit
            y0f = int(round(float(ys2[i0])))
            y1f = int(round(float(ys2[i1])))
            # 近水平的虚线（如贴着护栏的右路缘虚线）竖直跨度小但横向很长，
            # 按实际线长判定，避免把这类明显的车道线漏掉。
            if y1f - y0f < 90 and abs(a) * (y1f - y0f) < max(150.0, 0.12 * w):
                continue
            span_hit = hit2[i0:i1 + 1]
            span_blocked = blocked2[i0:i1 + 1]
            free_rows = int((~span_blocked).sum())
            if free_rows < 20:
                continue
            cov = float(span_hit.sum() / max(1, free_rows))
            if cov < 0.33:
                continue
            hit_xs = xs2[i0:i1 + 1][span_hit]
            hit_ys = ys2[i0:i1 + 1][span_hit]
            if len(hit_xs) < 12:
                continue
            mx = float(np.median(hit_xs))
            if mx < 3 or mx > w - 3:
                continue
            vals = _sample_response(
                resp, np.stack([np.clip(hit_xs, 0, w - 1), hit_ys], axis=1)
            )
            mean_val = float(vals.mean())
            if mean_val < 8:
                continue
            # 近竖直、又贴着画面左右边缘的线多半是黑边/围栏立柱，不是车道标线。
            if abs(a) < 0.35 and (mx < 0.10 * w or mx > 0.90 * w):
                continue
            score = cov * min(mean_val, 60.0) * np.log1p(y1f - y0f)
            # 路缘线通常一直延伸到画面左右边缘；给贴边候选加分，避免选中
            # 车道内部的短白线段。
            ends = (float(a * y0f + b), float(a * y1f + b))
            if min(ends) <= 0.05 * w or max(ends) >= 0.95 * w:
                score += 80.0
            candidates.append(dict(
                a=a, b=b, y0=y0f, y1=y1f, cov=cov, val=mean_val, score=score
            ))

    if not candidates:
        return []
    # 同一物理路缘可能被多个分组/支持段重复检出：跨度重叠、斜率接近且
    # 横向位置一致的候选合并成一条，跨度取并集，避免较短的高分候选把
    # 更长、更完整的同一条路缘挤掉。
    candidates.sort(key=lambda c: (c["y1"] - c["y0"]), reverse=True)
    merged: list[dict] = []
    for c in candidates:
        same = None
        for m in merged:
            lo = max(c["y0"], m["y0"])
            hi = min(c["y1"], m["y1"])
            # 路缘线在透视下带弧，同一物理线可能被拆成首尾相接的两段
            # （1164 左侧贴墙路缘）。两段有少量重叠、斜率接近且横向偏差
            # 不大时视为同一条线，取并集，避免只画出中间一截。
            if hi - lo < 25:
                continue
            if abs(c["a"] - m["a"]) > 1.50:
                continue
            d_lo = abs((c["a"] * lo + c["b"]) - (m["a"] * lo + m["b"]))
            d_hi = abs((c["a"] * hi + c["b"]) - (m["a"] * hi + m["b"]))
            if max(d_lo, d_hi) < 110:
                same = m
                break
        if same is None:
            merged.append(dict(c))
        else:
            same["y0"] = min(same["y0"], c["y0"])
            same["y1"] = max(same["y1"], c["y1"])
            same["score"] = max(same["score"], c["score"])
    candidates = merged
    candidates.sort(key=lambda c: c["score"], reverse=True)

    def _build(c: dict) -> Lane:
        ys = np.linspace(float(c["y0"]), float(c["y1"]), 36)
        xs = np.clip(c["a"] * ys + c["b"], 0, w - 1)
        return Lane(score=float(c["cov"]), points=[(float(x), float(y)) for x, y in zip(xs, ys)])

    def _dist_overlap(cand_lane: Lane, lane: Lane) -> tuple[float, float] | None:
        yc = np.array([p[1] for p in cand_lane.points])
        yl = np.array([p[1] for p in lane.points])
        lo = max(float(yc.min()), float(yl.min()))
        hi = min(float(yc.max()), float(yl.max()))
        if hi - lo < 30:
            return None
        yy = np.linspace(lo, hi, 24)
        dx = np.array([_lane_at(cand_lane, y) - _lane_at(lane, y) for y in yy])
        return float(np.median(dx)), float(np.max(np.abs(dx)))

    def _anchor_spacing(side: str) -> float | None:
        """锚定车道到其内侧最近车道的垂向距离（估计车道宽度）。"""
        anchor = leftmost if side == "left" else rightmost
        best: float | None = None
        ya = np.array([p[1] for p in anchor.points])
        for other in lanes:
            if other is anchor:
                continue
            yo = np.array([p[1] for p in other.points])
            top = max(float(ya.min()), float(yo.min()))
            bot = min(float(ya.max()), float(yo.max()))
            if bot - top < 40:
                continue
            ymid = 0.5 * (top + bot)
            dx = _lane_at(other, ymid) - _lane_at(anchor, ymid)
            inner = dx > 0 if side == "left" else dx < 0
            if not inner:
                continue
            d = _poly_perp_distance(anchor, other)
            if d is not None and (best is None or d < best):
                best = d
        return best

    dbg = bool(os.environ.get("AVT_DEBUG_OUTER"))
    added: list[Lane] = []
    for side, anchor in (("left", leftmost), ("right", rightmost)):
        if len(added) >= max_extra:
            break
        if not _side_allowed(side):
            continue
        chosen = None
        for ci, c in enumerate(candidates):
            lane = _build(c)
            if dbg:
                ymid = (c["y0"] + c["y1"]) / 2.0
                print(
                    f"TRY side={side} ci={ci} score={c['score']:.1f} "
                    f"cov={c['cov']:.2f} val={c['val']:.0f} "
                    f"y={c['y0']}..{c['y1']} xmid={c['a'] * ymid + c['b']:.0f}"
                )
            # 绝大多数点落在车辆框内的候选是车身棱线，不是道路标线。
            if _vehicle_overlap_fraction(lane, boxes, pad) >= 0.85:
                if dbg:
                    print("  reject vehicle")
                continue
            # 内侧应当是路面：自车金属架/白车车身会把内侧亮度拉到 200 以上，
            # 这类亮边不是道路标线。
            inner = 1 if side == "left" else -1
            v_in, g_in = _side_road_stats(img, lane, inner)
            if v_in > 200 or g_in > 0.35:
                if dbg:
                    print(f"  reject inner-side v={v_in:.0f} g={g_in:.2f}")
                continue
            # 外补线不应比锚定车道高出太多：远端同线结构（树冠/桥梁栏杆/
            # 建筑边缘）常被延伸进来，直接按锚定车道的纵向范围收紧。
            ay = np.array([p[1] for p in anchor.points])
            a_top, a_bot = float(ay.min()), float(ay.max())
            margin = 0.0
            y0n = max(float(c["y0"]), a_top - margin)
            y1n = min(float(c["y1"]), a_bot + margin)
            if y1n - y0n < 90 and abs(c["a"]) * (y1n - y0n) < max(150.0, 0.12 * w):
                if dbg:
                    print("  reject clamp-short")
                continue
            if y0n > float(c["y0"]) + 1 or y1n < float(c["y1"]) - 1:
                ys_new = np.linspace(y0n, y1n, 36)
                xs_new = np.clip(c["a"] * ys_new + c["b"], 0, w - 1)
                lane = Lane(
                    score=lane.score,
                    points=[(float(x), float(y)) for x, y in zip(xs_new, ys_new)],
                )

            # 候选必须在锚定车道外侧。若只有部分区间成立（远端收敛或
            # 误延伸到树冠），按最长连续有效区间裁剪，避免整条线跨越车道。
            yc = np.array([p[1] for p in lane.points])
            lo = max(float(yc.min()), a_top)
            hi = min(float(yc.max()), a_bot)
            if hi - lo < 30:
                if dbg:
                    print("  reject no-overlap")
                continue
            yy = np.linspace(lo, hi, 96)
            dx = np.array([_lane_at(lane, y) - _lane_at(anchor, y) for y in yy])
            good = dx < -10.0 if side == "left" else dx > 10.0
            if not good.any():
                if dbg:
                    print("  reject wrong-side")
                continue
            runs: list[tuple[int, int]] = []
            i = 0
            while i < len(good):
                if not good[i]:
                    i += 1
                    continue
                j = i
                while j + 1 < len(good) and good[j + 1]:
                    j += 1
                runs.append((i, j))
                i = j + 1
            i0, i1 = max(runs, key=lambda r: r[1] - r[0])
            if yy[i1] - yy[i0] < 60:
                if dbg:
                    print("  reject short-side-run")
                continue
            if i0 > 0 or i1 < len(good) - 1:
                ys_new = np.linspace(float(yy[i0]), float(yy[i1]), 36)
                xs_new = np.clip(c["a"] * ys_new + c["b"], 0, w - 1)
                lane = Lane(
                    score=lane.score,
                    points=[(float(x), float(y)) for x, y in zip(xs_new, ys_new)],
                )
                if dbg:
                    print(f"  trimmed to y={yy[i0]:.0f}..{yy[i1]:.0f}")
            # 候选与锚定车道隔了多远（同一行横向间距）以及该处车道宽。
            gap, lane_width = _local_gap_and_width(lane, anchor, lanes, side)
            # 透视下远端一条车道只有一百多像素宽，绝对像素阈值会把相邻
            # 车道的路缘当成锚定线的“重复线”。候选明显位于另一条车道上
            # 时，不再与锚定线做重复判断。
            wide = (
                lane_width is not None
                and gap >= max(0.50 * lane_width, 25.0)
            )
            # 重复判断放在裁剪之后：按最终几何计算，护栏顶、墙顶、双黄线等
            # 与真实边线只隔几十像素的平行亮边，横向位置可能相差很大，但
            # 垂向几乎贴在一起。
            dup = False
            for other in lanes:
                if wide and other is anchor:
                    continue
                d = _dist_overlap(lane, other)
                if d is not None and abs(d[0]) < 55:
                    dup = True
                    break
                pd = _poly_perp_distance(lane, other)
                if pd is not None and pd < max(80.0, 0.09 * w):
                    dup = True
                    break
            if dup:
                if dbg:
                    print("  reject duplicate")
                continue
            # 候选与锚定车道之间至少要隔开约半条车道：贴着锚定线的亮边
            # （隔离墩顶、路缘石、花坛沿）不是另一条车道的边界。候选应
            # 明显属于另一条车道（≥0.9 个车道宽），或紧贴锚定线（≤0.65
            # 个车道宽且垂向距离很小，如 1164 左侧贴墙的窄路缘）；
            # 介于两者之间、垂向又拉得很开的候选多是同一路面上的渠化
            # 标线（导流岛边缘、停止线、路缘转角），不是车道边界。
            if lane_width is not None:
                pd_anchor = _poly_perp_distance(lane, anchor)
                ratio = gap / max(1.0, lane_width)
                if ratio < 0.45:
                    if dbg:
                        print(
                            f"  reject too-close gap={gap:.0f} "
                            f"< 0.45*{lane_width:.0f}"
                        )
                    continue
                if ratio < 0.90 and (
                    pd_anchor is None
                    or pd_anchor > max(120.0, 0.08 * w)
                ):
                    if dbg:
                        print(
                            f"  reject ambiguous ratio={ratio:.2f} "
                            f"pd={pd_anchor if pd_anchor is not None else -1:.0f}"
                        )
                    continue
            else:
                pd_anchor = _poly_perp_distance(lane, anchor)
                spacing = _anchor_spacing(side)
                if (pd_anchor is not None and spacing is not None
                        and pd_anchor < 0.45 * spacing):
                    if dbg:
                        print(
                            f"  reject too-close pd={pd_anchor:.0f} "
                            f"< 0.45*{spacing:.0f}"
                        )
                    continue
            # 锚定车道与候选线之间应当是路面；若夹着绿化带/护栏，说明候选
            # 在道路外侧（护栏顶部、绿化带边缘），不是车道边界。
            if _strip_is_offroad(img, lane, anchor):
                if dbg:
                    print("  reject strip-offroad")
                continue
            # 过短的补充线多半是锥桶、护栏立柱、人行道沿、车身反光等局部
            # 亮边，不是道路边界；按画面对角线比例卡一个下限。
            min_len = 0.20 * float(np.hypot(w, h))
            if _lane_length(lane) < min_len:
                if dbg:
                    print(f"  reject too-short len={_lane_length(lane):.0f} < {min_len:.0f}")
                continue
            lane.edge = True
            chosen = lane
            if dbg:
                print("  selected")
            break
        if chosen is not None:
            added.append(chosen)
    return added


def _refine_lanes(
    img: np.ndarray,
    lanes: list[Lane],
    vehicle_boxes: list[tuple[float, float, float, float]] | None = None,
    detections: list[Detection] | None = None,
) -> list[Lane]:
    """车道线后处理：排序、去重、交叉过滤、低分候选标线复核。

    CLRNet 在遮挡、强阴影或车道线大角度出画时会给出低置信度的真实边界；
    NMS 之后仍可能残留同一物理车道的重复候选。这里做四件事：
    1. 按重叠 y 范围内的横向位置从左到右排序，保证颜色/JSON 顺序稳定；
    2. 同一位置、重叠 y 范围内横向距离很小的候选只保留分数最高的一条；
    3. 对 score<0.5 的候选检查标线支持度，过滤护栏/绿化带边缘等伪线。
       若画面里只有一条高置信度车道，则远端低分边界（标线短）也保留一条；
    4. 处理严重交叉的相邻车道对：中间的交叉对（路口箭头/停止线误检）成对
       丢弃；最外侧的交叉对（真实边界远端首尾互换）保留并校正横向顺序。
    """
    if not lanes:
        return []

    import cv2

    h, w = img.shape[:2]
    lanes = _sort_lanes(lanes)

    # 1) 去重：比较重叠 y 范围内的横向位置。
    dedup: list[Lane] = []
    dup_dist = max(18.0, 0.018 * w)
    for lane in lanes:
        ys_l = np.array([p[1] for p in lane.points], dtype=np.float64)
        xs_l = np.array([p[0] for p in lane.points], dtype=np.float64)
        replaced = False
        for k, exist in enumerate(dedup):
            ys_e = np.array([p[1] for p in exist.points], dtype=np.float64)
            xs_e = np.array([p[0] for p in exist.points], dtype=np.float64)
            lo = max(float(ys_l.min()), float(ys_e.min()))
            hi = min(float(ys_l.max()), float(ys_e.max()))
            if hi - lo <= 40:
                continue
            yy = np.linspace(lo, hi, 10)
            xl = np.interp(yy, ys_l, xs_l)
            xe = np.interp(yy, ys_e, xs_e)
            if float(np.median(np.abs(xl - xe))) < dup_dist:
                if lane.score > exist.score:
                    dedup[k] = lane
                replaced = True
                break
        if not replaced:
            dedup.append(lane)

    # 车身棱线也会形成短标线状响应，整条线几乎都落在车辆框内时直接丢弃。
    if vehicle_boxes:
        pad_v = max(4.0, 0.004 * w)
        dedup = [
            lane for lane in dedup
            if _vehicle_overlap_fraction(lane, vehicle_boxes, pad_v) < 0.85
        ]

    # 2) 低分候选复核。高置信度车道直接保留，避免支持度阈值误伤正常拟合。
    high = [l for l in dedup if l.score >= 0.50]
    low = [l for l in dedup if l.score < 0.50]
    accepted: list[Lane] = []
    rejected: list[Lane] = []
    min_span = max(40.0, 0.08 * h)
    for lane in low:
        ys = [p[1] for p in lane.points]
        if max(ys) - min(ys) < min_span:
            continue
        if _lane_marking_support(img, lane) >= 0.12:
            accepted.append(lane)
        else:
            rejected.append(lane)

    # 单车道场景：远端边界在画面中往往只有几个虚线片段，支持度天然偏低，
    # 保留分数最高的被拒候选，避免整条路只剩一条线。
    if len(high) < 2 and not accepted and rejected:
        accepted.append(max(rejected, key=lambda l: l.score))

    kept = _sort_lanes(high + accepted)

    # 2.5) 鲁棒平滑 + 低置信度候选沿法线吸附白线。模型在阴影/遮挡处会产生
    #      锯齿、整体偏移；先平滑再吸附，避免逐点吸附造成折线扭动。
    resp = _response_map(img)
    kept = [
        _smooth_lane(_snap_lane_to_marking(_smooth_lane(lane), resp))
        for lane in kept
    ]

    # 3) 严重交叉：
    #    - 位于中间的交叉对（左右都还有线）通常是把路口箭头/停止线误检成车道，
    #      成对丢弃；
    #    - 位于最外侧的交叉对更可能是同一对真实边界在远端首尾互换，保留并
    #      校正横向顺序，避免误删真实车道。
    pairs = _crossing_pairs(kept, max(10.0, 0.01 * w))
    if pairs:
        drop: set[int] = set()
        for i, _overlap in pairs:
            if 0 < i < len(kept) - 2:
                drop.add(i)
                drop.add(i + 1)
            else:
                kept[i], kept[i + 1] = _enforce_pair_order(kept[i], kept[i + 1])
        if drop:
            kept = [l for i, l in enumerate(kept) if i not in drop]

    # 4) 画在护栏/围栏上、或实际几乎画不出来的候选不是车道边界。先剔除，
    #    避免它们充当锚点，把真正的外侧路缘挤成“重复线”。
    if kept:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        hidden = _hidden_mask(img, hsv)
        kept = _drop_nonpaint_lanes(
            kept, vehicle_boxes, detections, resp,
            hsv[:, :, 1], hsv[:, :, 2], hidden,
        )

    # 4.5) 最外侧候选离相邻车道不到 0.72 个车道宽时，多半是同一条路面上
    #      的结构亮边（挡墙顶、路缘石、护栏顶面）：真实车道边界不会比一条
    #      车道窄这么多。剔除后最外侧才是真正的道路边线，颜色/外侧补线
    #      的锚点也更可靠。
    if len(kept) >= 3:
        tail: list[Lane] = []
        for idx, lane in enumerate(kept):
            if idx == 0:
                gap, width = _local_gap_and_width(
                    lane, kept[1], kept, "left",
                )
            elif idx == len(kept) - 1:
                gap, width = _local_gap_and_width(
                    lane, kept[-2], kept, "right",
                )
            else:
                tail.append(lane)
                continue
            if width is not None and 0.0 < gap < 0.72 * width:
                continue
            tail.append(lane)
        if len(tail) >= 2:
            kept = _sort_lanes(tail)

    # 5) CLRNet 未输出的外侧路缘实线（每侧最多补一条）。
    kept = _sort_lanes(kept)
    if kept:
        extras = _detect_outer_edges(img, kept, vehicle_boxes, detections)
        if extras:
            kept = _sort_lanes(kept + extras)
    return kept


class ClrNetOnnxDetector:
    """CLRNet R18 ONNX 推理与官方解码逻辑（NumPy 版）。

    默认用 TuSimple 权重（高速场景），也可通过 RecognitionConfig 切换 CULane。
    """

    def __init__(
        self,
        model_path: str | os.PathLike,
        cfg: RecognitionConfig,
        *,
        log_fn: Callable[[str], None] | None = None,
    ):
        if not Path(model_path).is_file():
            raise FileNotFoundError(f"CLRNet 模型不存在：{model_path}")
        self.model_path = Path(model_path)
        self.cfg = cfg
        self.session = _new_session(self.model_path, log_fn)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.prior_ys = np.linspace(1, 0, int(cfg.lane_num_points), dtype=np.float64)

    @staticmethod
    def _softmax2(x: np.ndarray) -> np.ndarray:
        x = x - x.max(axis=1, keepdims=True)
        e = np.exp(x)
        return e / (e.sum(axis=1, keepdims=True) + 1e-9)

    def _lane_nms(self, preds: np.ndarray, scores: np.ndarray) -> list[int]:
        """复刻 CLRNet 的 CUDA NMS：按平均横向距离抑制，不是 IoU。"""
        n_strips = int(self.cfg.lane_n_strips)
        order = np.argsort(scores)[::-1]
        keep: list[int] = []
        for i in order:
            if len(keep) >= int(self.cfg.lane_topk):
                break
            a = preds[int(i)]
            start_a = max(0, min(n_strips, int(a[2] * n_strips + 0.5)))
            end_a = max(start_a, min(n_strips, int(
                start_a + a[4] - 1 + 0.5 - ((a[4] - 1) < 0)
            )))
            ok = True
            for j in keep:
                b = preds[j]
                start_b = max(0, min(n_strips, int(b[2] * n_strips + 0.5)))
                end_b = max(start_b, min(n_strips, int(
                    start_b + b[4] - 1 + 0.5 - ((b[4] - 1) < 0)
                )))
                start = max(start_a, start_b)
                end = min(min(end_a, end_b), n_strips)
                if end < start:
                    continue
                dist = np.abs(
                    a[5 + start:5 + end + 1] - b[5 + start:5 + end + 1]
                ).sum()
                if dist < self.cfg.lane_nms_thres * (end - start + 1):
                    ok = False
                    break
            if ok:
                keep.append(int(i))
        return keep

    def _decode_lane(
        self,
        pred: np.ndarray,
        score: float,
        img_w: int,
        img_h: int,
        cut: int,
    ) -> Lane | None:
        lane_xs = np.array(pred[6:], dtype=np.float64, copy=True)
        n_strips = int(self.cfg.lane_n_strips)
        start = min(max(0, int(round(float(pred[2]) * n_strips))), n_strips)
        length = int(round(float(pred[5]) * n_strips))
        end = min(start + length - 1, len(self.prior_ys) - 1)
        if end < start:
            return None

        # 与官方 predictions_to_pred 相同的无效值处理。
        prefix = lane_xs[:start]
        valid = ((prefix >= 0.0) & (prefix <= 1.0)).astype(np.int32)
        mask = ~(np.cumprod(valid[::-1])[::-1].astype(bool))
        lane_xs[end + 1:] = -2.0
        lane_xs[:start][mask] = -2.0

        sel = lane_xs >= 0.0
        xs = lane_xs[sel]
        ys = self.prior_ys[sel]
        if len(xs) <= 1:
            return None

        # 官方点序：翻转后再映射；y 使用裁切后的归一化坐标。
        xs = xs[::-1]
        ys = ys[::-1]
        ys_px = ys * (img_h - cut) + cut
        xs_px = xs * img_w
        pts = np.stack([xs_px, ys_px], axis=1)
        pts[:, 0] = np.clip(pts[:, 0], 0, img_w - 1)
        pts[:, 1] = np.clip(pts[:, 1], 0, img_h - 1)
        return Lane(score=float(score), points=[(float(x), float(y)) for x, y in pts])

    def detect(
        self,
        img: np.ndarray,
        vehicle_boxes: list[tuple[float, float, float, float]] | None = None,
        detections: list[Detection] | None = None,
    ) -> list[Lane]:
        import cv2

        h, w = img.shape[:2]
        cut = int(round(h * float(self.cfg.lane_cut_ratio)))
        cut = max(0, min(cut, h - 1))
        roi = img[cut:h, :]
        if roi.size == 0:
            return []
        x = cv2.resize(
            roi, (int(self.cfg.lane_input_w), int(self.cfg.lane_input_h)),
            interpolation=cv2.INTER_LINEAR,
        )
        # CLRNet 实际训练流程：BGR、/255，不做均值减法。
        x = x.astype(np.float32) / 255.0
        x = np.ascontiguousarray(x.transpose(2, 0, 1)[None, ...])
        out = self.session.run([self.output_name], {self.input_name: x})[0]
        preds = np.asarray(out, dtype=np.float32)
        if preds.ndim == 3:
            preds = preds[0]
        if preds.ndim != 2 or preds.shape[1] < 6:
            return []

        scores = self._softmax2(preds[:, :2])[:, 1]
        conf_thres = max(0.01, min(1.0, float(self.cfg.lane_conf)))
        idx = np.where(scores >= conf_thres)[0]
        if idx.size == 0:
            return []
        preds = preds[idx]
        scores = scores[idx]

        # NMS 使用去掉 theta 后的 77 列；length/横向坐标换到 strip/pixel 量纲。
        nms_pred = np.concatenate([preds[:, :4], preds[:, 5:]], axis=1).copy()
        nms_pred[:, 4] *= float(self.cfg.lane_n_strips)
        nms_pred[:, 5:] *= float(self.cfg.lane_input_w - 1)
        keep = self._lane_nms(nms_pred, scores)

        lanes: list[Lane] = []
        for k in keep:
            lane = self._decode_lane(preds[k], float(scores[k]), w, h, cut)
            if lane is not None:
                lanes.append(lane)
        return _refine_lanes(img, lanes, vehicle_boxes, detections)


# ---------------------------------------------------------------------------
# 绘制 / JSON
# ---------------------------------------------------------------------------

_FONT_CANDIDATES = [
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/Library/Fonts/Arial Unicode.ttf",
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/msyhbd.ttc",
    "C:/Windows/Fonts/msyhl.ttc",
    "C:/Windows/Fonts/simhei.ttf",
    "C:/Windows/Fonts/simsun.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
]


def _find_font(size: int):
    try:
        from PIL import ImageFont
    except Exception:
        return None
    for path in _FONT_CANDIDATES:
        try:
            if os.path.isfile(path):
                return ImageFont.truetype(path, size=size)
        except Exception:
            continue
    return None


def _hidden_mask(img: np.ndarray, hsv: np.ndarray | None = None) -> np.ndarray:
    """绘制车道线时需要避开的区域：绿色植被、鱼眼黑边。

    CLRNet 在远处可能把折线外推到树冠或画幅黑边上；绘制时按像素掩膜断开，
    JSON 中的折线坐标保持不变。车道标线本身是白色/黄色，不会被判成植被。
    """
    import cv2

    if hsv is None:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0]
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]
    green = (hue >= 30) & (hue <= 95) & (sat > 45) & (val > 25)
    black = val <= 18
    hidden = (green | black).astype(np.uint8) * 255
    hidden = cv2.dilate(hidden, np.ones((3, 3), np.uint8), iterations=1)
    return hidden


def _support_response(
    samples: np.ndarray,
    resp: np.ndarray,
    sat: np.ndarray | None = None,
    val: np.ndarray | None = None,
    half: int = 8,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """沿车道采样点取横向窗口内的最大白线响应，并返回该像素的 S/V。"""
    h, w = resp.shape
    xi = np.clip(np.round(samples[:, 0]).astype(int), 0, w - 1)
    yi = np.clip(np.round(samples[:, 1]).astype(int), 0, h - 1)
    offsets = np.arange(-half, half + 1)
    cols = np.clip(xi[:, None] + offsets[None, :], 0, w - 1)
    vals = resp[yi[:, None], cols]
    k = np.argmax(vals, axis=1)
    rows = np.arange(len(xi))
    rmax = vals[rows, k]
    s = sat[yi, cols[rows, k]] if sat is not None else None
    v = val[yi, cols[rows, k]] if val is not None else None
    return rmax, s, v


def _paint_support_envelope(
    samples: np.ndarray,
    visible: np.ndarray,
    resp: np.ndarray,
    sat: np.ndarray | None,
    val: np.ndarray | None,
) -> tuple[int | None, int | None]:
    """估计车道线“确有涂漆支撑”的采样范围 [lo, hi]。

    自车车顶行李架、银色饰条、白色车身在图像里同样是亮线，单看响应会被
    当成标线。这里先用车道最上端若干强响应点的 S/V 作为本车道涂漆的颜色
    基线，在画面下部把“比基线亮得多/淡得多/艳得多”的强响应点判为异物；
    再要求连续 5 个点里至少 3 个是涂漆点，抑制金属亮边上的零星反光。
    返回最外层的涂漆点下标；证据不足时返回 (None, None)，调用方保持
    整条车道绘制。
    """
    rmax, sup_s, sup_v = _support_response(samples, resp, sat, val)
    strong = rmax >= 18.0
    strong_idx = np.flatnonzero(strong)
    if strong_idx.size < 8:
        return None, None
    # 基线取“图像上半段”的强响应点（远处标线），不依赖点序方向。
    mid_y = float(np.median(samples[:, 1]))
    upper = strong_idx[samples[strong_idx, 1] <= mid_y]
    first = (upper if upper.size >= 8 else strong_idx)[:24]
    v_ref = float(np.median(sup_v[first])) if sup_v is not None else None
    s_ref = float(np.median(sup_s[first])) if sup_s is not None else None

    foreign = np.zeros(len(samples), dtype=bool)
    # 自车车顶/设备只可能出现在画面下部；上半部分的亮线是道路标线或路缘，
    # 不按金属/车身处理，避免把远处干净一些的白色标线误裁掉。
    bottom = samples[:, 1] > 0.55 * resp.shape[0]
    if sup_v is not None and v_ref is not None and v_ref <= 190.0:
        foreign |= strong & bottom & (sup_v > v_ref + 45.0)
    if sup_s is not None and s_ref is not None:
        if s_ref >= 20.0:
            foreign |= strong & bottom & (sup_s < s_ref - 10.0)
        if s_ref >= 8.0:
            foreign |= strong & (sup_s > s_ref + 60.0)

    paint = strong & ~foreign & visible
    # 连续 5 个采样点中至少 3 个像涂漆，才算一段可信的标线支撑。
    dense = np.convolve(
        paint.astype(np.int32), np.ones(5, dtype=np.int32), mode="same",
    ) >= 3
    idx = np.flatnonzero(dense)
    if idx.size < 4:
        return None, None
    return int(idx[0]), int(idx[-1])


def _lane_visible_runs(
    lane: Lane,
    boxes: list[tuple[float, float, float, float]],
    pad: float,
    hidden: np.ndarray | None = None,
    step: float = 8.0,
    resp: np.ndarray | None = None,
    sat: np.ndarray | None = None,
    val: np.ndarray | None = None,
) -> list[np.ndarray]:
    """把车道折线按“可见路面”切段，返回若干段折线。

    折线先按 step 像素加密，再逐点判断：车辆框内不画；植被/鱼眼黑边内不画。
    加密可以避免稀疏点跨过树冠边缘后仍把整段连线画出来。
    """
    import cv2

    pts = np.asarray(lane.points, dtype=np.float64)
    if len(pts) < 2:
        return []

    samples = [pts[0]]
    for i in range(len(pts) - 1):
        p, q = pts[i], pts[i + 1]
        seg = float(np.linalg.norm(q - p))
        if seg <= step:
            samples.append(q)
            continue
        n = int(np.ceil(seg / step))
        for t in np.linspace(0.0, 1.0, n + 1)[1:]:
            samples.append(p + (q - p) * t)
    samples = np.asarray(samples, dtype=np.float64)

    visible = np.ones(len(samples), dtype=bool)
    for x1, y1, x2, y2 in boxes:
        visible &= ~(
            (samples[:, 0] >= x1 - pad) & (samples[:, 0] <= x2 + pad)
            & (samples[:, 1] >= y1 - pad) & (samples[:, 1] <= y2 + pad)
        )
    if hidden is not None and hidden.size:
        h, w = hidden.shape
        # 用 0/1 掩膜做积分图：36MP 大图上 0/255 掩膜的 int32 积分会溢出
        # （255 × 3600 万 > 2^31），导致植被/黑边判定失效。
        binary = (hidden > 0).astype(np.uint8)
        integ = cv2.integral(binary)
        r = 4  # 9x9 窗口
        xi = np.clip(np.round(samples[:, 0]).astype(int), 0, w - 1)
        yi = np.clip(np.round(samples[:, 1]).astype(int), 0, h - 1)
        x0 = np.clip(xi - r, 0, w)
        x1 = np.clip(xi + r + 1, 0, w)
        y0 = np.clip(yi - r, 0, h)
        y1 = np.clip(yi + r + 1, 0, h)
        total = integ[y1, x1] - integ[y0, x1] - integ[y1, x0] + integ[y0, x0]
        area = np.maximum(1, (y1 - y0) * (x1 - x0))
        # 窗口内植被/黑边占比达到 65% 才隐藏：紧贴绿篱的路缘线（窗口里
        # 约一半是树叶）仍要画出来，只有真正伸进树冠的线段才断开。
        visible &= (total.astype(np.float32) / area) < 0.65

    paint_lo = paint_hi = None
    if resp is not None:
        paint_lo, paint_hi = _paint_support_envelope(
            samples, visible, resp, sat, val,
        )

    runs: list[np.ndarray] = []
    i = 0
    n = len(samples)
    while i < n:
        if not visible[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and visible[j + 1]:
            j += 1
        if j > i:
            a, b = i, j
            if paint_lo is not None:
                a = max(a, paint_lo)
                b = min(b, paint_hi)
            if b - a >= 1:
                runs.append(samples[a:b + 1])
        i = j + 1
    return runs


def _drop_nonpaint_lanes(
    lanes: list[Lane],
    vehicle_boxes,
    detections: list[Detection] | None,
    resp: np.ndarray,
    sat: np.ndarray,
    val: np.ndarray,
    hidden: np.ndarray,
) -> list[Lane]:
    """剔除画在护栏/围栏上、以及实际几乎画不出来的候选。

    护栏检测框内的线多半是金属梁顶面；按当前绘制规则总长度过短的线，多是
    路缘石、花坛沿、车身反光等局部亮边。它们不是车道边界，留着还会干扰
    外侧补线的锚点选择。阈值按图像宽度缩放，兼容 1080p 与 36MP 鱼眼影像。
    """
    if not lanes:
        return lanes
    h, w = resp.shape
    pad = max(4.0, 0.004 * w)
    boxes = list(vehicle_boxes or [])
    # 护栏梁顶面常被模型当成亮线（检测框很松，按 50% 重叠剔除）；栅栏的
    # 白色栏杆也会被连成一条“车道线”，但栅栏框往往很宽、可能压住真正的
    # 路面边线，只剔除几乎整条都落在框内的候选。
    guard_boxes = [
        d.bbox for d in (detections or [])
        if getattr(d, "class_cn", "") == "护栏"
    ]
    fence_boxes = [
        d.bbox for d in (detections or [])
        if getattr(d, "class_cn", "") == "栅栏"
    ]

    def _inside_frac(pts: np.ndarray, boxes, pad: float) -> float:
        if not len(pts) or not boxes:
            return 0.0
        inside = np.zeros(len(pts), dtype=bool)
        for x1, y1, x2, y2 in boxes:
            inside |= (
                (pts[:, 0] >= x1 - pad) & (pts[:, 0] <= x2 + pad)
                & (pts[:, 1] >= y1 - pad) & (pts[:, 1] <= y2 + pad)
            )
        return float(inside.mean())

    step = max(4.0, min(10.0, 0.002 * w))
    min_draw = 0.10 * float(w)
    kept: list[Lane] = []
    for lane in lanes:
        pts = np.asarray(lane.points, dtype=np.float64)
        if len(pts):
            pad_g = max(3.0, 0.008 * h)
            if guard_boxes and _inside_frac(pts, guard_boxes, pad_g) >= 0.50:
                continue
            if fence_boxes and _inside_frac(pts, fence_boxes, 2.0) >= 0.60:
                continue
        drawn = 0.0
        for run in _lane_visible_runs(
            lane, boxes, pad, hidden, step, resp, sat, val,
        ):
            if len(run) >= 2:
                drawn += float(
                    np.linalg.norm(np.diff(run, axis=0), axis=1).sum()
                )
        if drawn < min_draw:
            continue
        kept.append(lane)
    return kept


def draw_result(
    img: np.ndarray,
    detections: list[Detection],
    lanes: list[Lane],
    vehicle_boxes: list[tuple[float, float, float, float]] | None = None,
) -> np.ndarray:
    """在原图尺寸上绘制车道线 + 六类框，返回新数组。

    vehicle_boxes 内的车道线段不绘制：车道线物理上被车辆挡住，直接连线会
    出现“车道线盖住车”的错误观感。植被/鱼眼黑边内也不绘制，避免远处折线
    外推到树冠上。JSON 中仍保留完整折线坐标。
    """
    import cv2

    canvas = img.copy()
    h, w = canvas.shape[:2]

    # 只保留两种颜色：道路边缘线深蓝色、道路中间的中心线深绿色。
    # 外侧补线（白线掩膜补出的路缘实线）一定是道路边缘；CLRNet 最外侧线
    # 默认为道路边缘，但线外紧邻车辆（相邻车道/路边停车带）时说明它不是
    # 道路的边界，按中心线处理；中间线一律中心线。
    edge_color = (190, 70, 0)      # BGR：深蓝
    center_color = (50, 140, 30)   # BGR：深绿
    lane_thick = max(3, min(10, int(round(w / 480.0))))
    vboxes = list(vehicle_boxes or [])
    pad = max(4.0, 0.004 * w)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hidden = _hidden_mask(img, hsv)
    resp = _response_map(img)
    step = max(4.0, min(10.0, 0.002 * w))
    # 小障碍（栅栏立柱、路缘墩、阴影）造成的断口直接接上；车辆遮挡的缺口
    # 保持断开（下面的 blocked 判断）。上限随画面尺寸缩放。
    merge_gap = min(max(12.0, 0.05 * w), 0.12 * h)
    min_frag = max(16.0, 0.012 * w)
    ordered = _sort_lanes(list(lanes))
    n_lanes = len(ordered)

    def _classify(i: int, lane: Lane) -> str:
        if lane.edge or n_lanes <= 1:
            return "edge"
        if i == 0:
            beyond = _vehicle_just_beyond(lane, -1, vboxes, w)
            return "center" if beyond else "edge"
        if i == n_lanes - 1:
            beyond = _vehicle_just_beyond(lane, 1, vboxes, w)
            return "center" if beyond else "edge"
        return "center"

    for i, lane in enumerate(ordered):
        kind = _classify(i, lane)
        lane.kind = kind
        color = edge_color if kind == "edge" else center_color
        runs: list[np.ndarray] = []
        for run in _lane_visible_runs(
            lane, vboxes, pad, hidden, step, resp, hsv[:, :, 1], hsv[:, :, 2],
        ):
            if len(run) < 2:
                continue
            if runs:
                gap_vec = run[0] - runs[-1][-1]
                gap = float(np.linalg.norm(gap_vec))
                blocked = any(
                    _point_in_boxes(
                        float(runs[-1][-1][0] + gap_vec[0] * t),
                        float(runs[-1][-1][1] + gap_vec[1] * t),
                        vboxes, pad,
                    )
                    for t in (0.34, 0.67)
                )
                # 采样/掩膜或小障碍（立柱、路缘墩、阴影）造成的缺口直接接上；
                # 车辆遮挡的缺口保持断开。
                if gap <= merge_gap and not blocked:
                    runs[-1] = np.vstack([runs[-1], run])
                    continue
            runs.append(run)
        # 线尾被掩膜切出的零碎短段不画，主线始终保留。
        if len(runs) > 1:
            lengths = [
                float(np.linalg.norm(np.diff(r, axis=0), axis=1).sum())
                for r in runs
            ]
            main = int(np.argmax(lengths))
            runs = [
                r for k, r in enumerate(runs)
                if k == main or lengths[k] >= min_frag
            ]
        for run in runs:
            cv2.polylines(
                canvas, [run.astype(np.int32)], False,
                color, lane_thick, cv2.LINE_AA,
            )

    box_thick = max(2, min(8, int(round(w / 1400.0))))
    for d in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in d.bbox]
        color = CLASS_COLOR.get(d.class_id, (0, 200, 255))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, box_thick, cv2.LINE_AA)

    # 中文标签：优先使用系统 CJK 字体；找不到则回退英文 cv2.putText。
    font_size = max(16, min(52, int(round(h * 0.022))))
    font = _find_font(font_size)
    if font is not None:
        try:
            from PIL import Image, ImageDraw
            pil = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
            draw = ImageDraw.Draw(pil)
            for d in detections:
                x1, y1, x2, y2 = [int(round(v)) for v in d.bbox]
                label = f"{d.class_cn} {d.score:.2f}"
                color = CLASS_COLOR.get(d.class_id, (0, 200, 255))
                rgb = (color[2], color[1], color[0])
                try:
                    bbox = draw.textbbox((0, 0), label, font=font)
                    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
                except Exception:
                    tw, th = len(label) * font_size, font_size
                tx = max(0, min(x1, w - tw - 6))
                ty = max(0, y1 - th - 6)
                draw.rectangle([tx, ty, tx + tw + 6, ty + th + 4], fill=rgb)
                draw.text((tx + 3, ty + 1), label, font=font, fill=(255, 255, 255))
            canvas = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
        except Exception:
            font = None
    if font is None:
        for d in detections:
            x1, y1, _x2, _y2 = [int(round(v)) for v in d.bbox]
            label = f"{d.class_name} {d.score:.2f}"
            color = CLASS_COLOR.get(d.class_id, (0, 200, 255))
            cv2.putText(
                canvas, label, (x1, max(font_size, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX, max(0.45, font_size / 32.0),
                color, max(1, box_thick // 2), cv2.LINE_AA,
            )
    return canvas


def _round_pts(points: list[tuple[float, float]]) -> list[list[float]]:
    return [[round(float(x), 2), round(float(y), 2)] for x, y in points]


def write_result_json(
    path: Path,
    *,
    image_name: str,
    annotated_name: str,
    width: int,
    height: int,
    detections: list[Detection],
    lanes: list[Lane],
    yolo_model: str,
    clrnet_model: str,
    extra: dict | None = None,
) -> None:
    payload = {
        "image": image_name,
        "annotated_image": annotated_name,
        "width": int(width),
        "height": int(height),
        "model": {
            "yolo": Path(yolo_model).name,
            "clrnet": Path(clrnet_model).name,
        },
        "detections": [
            {
                "class_id": d.class_id,
                "class_name": d.class_name,
                "class_cn": d.class_cn,
                "score": round(float(d.score), 4),
                "bbox": [round(float(v), 2) for v in d.bbox],
            }
            for d in detections
        ],
        "lanes": [
            {
                "score": round(float(l.score), 4),
                "kind": l.kind or ("edge" if l.edge else "center"),
                "points": _round_pts(l.points),
            }
            for l in lanes
        ],
    }
    if extra:
        payload.update(extra)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# 流水线
# ---------------------------------------------------------------------------

class ImageRecognitionPipeline:
    def __init__(self, cfg: RecognitionConfig, wlog: Callable[[str], None] | None = None):
        self.cfg = cfg
        self.wlog = wlog or (lambda _msg: None)
        self.yolo = YoloV5OnnxDetector(
            cfg.yolo_model,
            imgsz=cfg.yolo_imgsz,
            conf=cfg.yolo_conf,
            iou=cfg.yolo_iou,
            class_ids=cfg.yolo_class_ids,
            log_fn=self.wlog,
        )
        self.clrnet = ClrNetOnnxDetector(cfg.clrnet_model, cfg, log_fn=self.wlog)
        # 车辆遮挡检测只用于绘制断线，失败时静默降级（不影响主功能）。
        self.vehicle = None
        try:
            from .detector import YoloDetector

            if Path(cfg.vehicle_model).is_file():
                self.vehicle = YoloDetector(
                    cfg.vehicle_model,
                    imgsz=cfg.vehicle_imgsz,
                    conf=cfg.vehicle_conf,
                    iou=cfg.vehicle_iou,
                    target_classes=cfg.vehicle_class_ids,
                )
            else:
                self.wlog(f"车辆遮挡模型不存在，跳过遮挡断线：{cfg.vehicle_model}")
        except Exception as exc:
            self.wlog(f"车辆遮挡检测初始化失败，跳过遮挡断线：{exc}")

    def run(
        self,
        images: list[Path],
        output_dir: str | os.PathLike,
        *,
        progress_cb: Callable | None = None,
    ) -> dict:
        import cv2

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        stems = _output_stems(images)
        total = len(images)
        started = time.time()
        ok = 0
        failed = 0
        det_counts = {cid: 0 for cid in self.cfg.yolo_class_ids}
        lane_total = 0

        for i, src in enumerate(images, 1):
            t0 = time.time()
            name = src.name
            # 开始处理当前图：ok=None 表示「已进入处理」，只更新当前文件名，
            # 不推进进度、不修改文件状态，让界面能高亮“处理中”的那一行。
            if progress_cb:
                progress_cb(i, total, name, 0, 0, None, "")
            try:
                img = load_image_bgr(src)
                if img is None:
                    raise ValueError("图像解码失败")
                h, w = img.shape[:2]
                dets = self.yolo.detect(img)
                # 先检测车辆，再交给车道后处理：车身棱线不能当成车道线，
                # 车道线也需要在车辆框处断开。
                vehicle_boxes: list[tuple[float, float, float, float]] = []
                if self.vehicle is not None:
                    try:
                        vehicle_boxes = [v.bbox for v in self.vehicle.detect(img)]
                    except Exception:
                        vehicle_boxes = []
                lanes = self.clrnet.detect(img, vehicle_boxes, dets)
                canvas = draw_result(img, dets, lanes, vehicle_boxes)
                stem = stems[src]
                out_img = out_dir / f"{stem}.jpg"
                out_json = out_dir / f"{stem}.json"
                if not imwrite_unicode(
                    str(out_img), canvas,
                    [cv2.IMWRITE_JPEG_QUALITY, int(self.cfg.jpeg_quality)],
                ):
                    raise IOError(f"标注图写入失败：{out_img.name}")
                write_result_json(
                    out_json,
                    image_name=name,
                    annotated_name=out_img.name,
                    width=w,
                    height=h,
                    detections=dets,
                    lanes=lanes,
                    yolo_model=str(self.cfg.yolo_model),
                    clrnet_model=str(self.cfg.clrnet_model),
                )
                ok += 1
                lane_total += len(lanes)
                image_counts = Counter(d.class_id for d in dets)
                for cid, n in image_counts.items():
                    det_counts[cid] = det_counts.get(cid, 0) + n
                detail = " ".join(
                    f"{CLASS_CN.get(cid, cid)}:{image_counts.get(cid, 0)}"
                    for cid in self.cfg.yolo_class_ids
                )
                elapsed_ms = int(round((time.time() - t0) * 1000))
                self.wlog(
                    f"[{i}/{total}] {name} 目标:{len(dets)}（{detail}） "
                    f"车道线:{len(lanes)} 用时:{elapsed_ms}ms"
                )
                if progress_cb:
                    progress_cb(i, total, name, len(dets), len(lanes), True, "")
            except Exception as exc:
                failed += 1
                msg = str(exc) or exc.__class__.__name__
                self.wlog(f"[{i}/{total}] {name} 失败：{msg}")
                if progress_cb:
                    progress_cb(i, total, name, 0, 0, False, msg)

        result = {
            "output_dir": str(out_dir),
            "total": total,
            "success": ok,
            "failed": failed,
            "det_counts": {CLASS_CN.get(k, str(k)): v for k, v in det_counts.items()},
            "lane_count": lane_total,
            "seconds": round(time.time() - started, 2),
        }
        self.wlog(
            f"完成：成功 {ok}，失败 {failed}，车道线 {lane_total}，"
            f"输出目录 {out_dir}"
        )
        return result
