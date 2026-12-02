"""含轨迹数据的影像识别：标注影像 + 每图 JSON + 地理参考 SHP。

与“车载影像提取”共用位姿解析、鱼眼矫正、地理参考和矢量导出实现，
只把检测器换成影像识别页的 YOLOv5s_road 六类 + CLRNet 车道线。

输出布局（与纯图片目录的 `<目录名>_direct` 区分）：

    <目录名>_output/
        images_direct/   逐张标注 JPG + 同名 JSON
        shp/             按期次导出的检测点 / 车道线 / 时序变化 SHP
        提取报告.json     坐标系、期次统计与错误汇总

像素坐标约定：检测在缩放（最长边 2048）后的工作图上完成，不在图像层做
鱼眼 remap（避免重采样改变车道线几何导致漏检）；只有参与地理参考的稀疏
点按相机鱼眼模型去畸变。JSON 使用工作图像素坐标，`source_width/source_height`、
`display_width/display_height`、`orientation` 和 `scale` 记录原图尺寸与
EXIF 方向，便于换算回原始影像。
"""
from __future__ import annotations

import json
import re
import shutil
import time
from dataclasses import replace
from pathlib import Path
from typing import Callable

import numpy as np

from . import coords
from .change_detector import detect_changes
from .config import PipelineConfig
from .crs_plan import make_plan
from .data_loader import DataProject, prepare_poses, validate_pose_coordinates
from .exporter import clean_vector_outputs, export_lines_shp, export_points_shp
from .georeference import GeoReferencer
from .image_recognition import (OutputExistsError, draw_result,
                                write_result_json)
from .imgio import imwrite_unicode
from .recognition_config import CLASS_CN, RecognitionConfig

IMAGES_SUBDIR = "images_direct"
SHP_SUBDIR = "shp"
REPORT_NAME = "提取报告.json"

# 车道线折线在地平线附近会投到数百米外；超过该距离的线段精度和意义都有限，
# 导出时只保留离车 100m 以内的连续段（与车载预览的观测范围相当）。
MAX_LANE_DIST_M = 100.0
# 检测框底边同样可能在远处贴近地平线，投到几公里外；超过该距离的落点不可用。
MAX_POINT_DIST_M = 150.0
# HDI 高程若明显不是“离地高度”（含局部坐标基准偏移），退回该默认值；
# 车载相机安装高度通常为 2–3m。
CAM_HEIGHT_SANE_MAX = 8.0

_UNSAFE_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def _safe_name(text: str, fallback: str = "item", max_len: int = 120) -> str:
    """把期次/文件名变成跨平台可用的文件名片段。"""
    s = _UNSAFE_RE.sub("_", str(text)).strip().strip(".")
    if not s:
        s = fallback
    return s[:max_len]


def derive_dataset_output_dir(input_dir: str | Path) -> Path:
    """`/path/梨园` -> `/path/梨园_output`。"""
    root = Path(input_dir).expanduser().resolve()
    if root.parent == root:
        raise ValueError("不能对根目录执行影像识别")
    return root.parent / f"{root.name}_output"


def prepare_dataset_output_dir(
    input_dir: str | Path,
    output_dir: str | Path,
    *,
    overwrite: bool = False,
) -> Path:
    """校验并准备数据集输出目录。

    覆盖时只允许删除“输入目录同级、名称为 <输入目录名>_output”的目录，
    防止前端传入任意路径造成误删。
    """
    inp = Path(input_dir).expanduser().resolve()
    # 与 image_recognition.prepare_output_dir 相同：不 resolve() 输出路径，
    # 保证符号链接检查有效。
    out = Path(output_dir).expanduser().absolute()
    expected = inp.parent / f"{inp.name}_output"
    if out != expected:
        raise ValueError(f"输出目录必须是 {expected}，收到 {out}")
    if out == inp or out.parent != inp.parent:
        raise ValueError("输出目录必须是输入目录的同级 _output 目录")
    if out.is_symlink():
        raise ValueError("输出目录是符号链接，拒绝清空")
    if out.exists():
        if not out.is_dir():
            raise ValueError(f"输出路径已存在但不是目录：{out}")
        if not overwrite:
            raise OutputExistsError(out)
        shutil.rmtree(out)
    (out / IMAGES_SUBDIR).mkdir(parents=True, exist_ok=True)
    (out / SHP_SUBDIR).mkdir(parents=True, exist_ok=True)
    return out


def _transform_point_features(feats, tf):
    if tf is None:
        return feats
    out = []
    for f in feats:
        g = dict(f)
        g["x"], g["y"] = tf.transform(f["x"], f["y"])
        out.append(g)
    return out


def _transform_line_features(feats, tf):
    if tf is None:
        return feats
    out = []
    for f in feats:
        g = dict(f)
        g["points"] = [tf.transform(x, y) for x, y in f["points"]]
        out.append(g)
    return out


class RecognitionGeoPipeline:
    """影像识别 + 轨迹 → 标注成果 + 地理参考 SHP。"""

    def __init__(self, cfg: RecognitionConfig,
                 wlog: Callable[[str], None] | None = None,
                 pipeline_cfg: PipelineConfig | None = None,
                 core=None):
        from .image_recognition import ImageRecognitionPipeline

        self.cfg = cfg
        self.wlog = wlog or (lambda _msg: None)
        # core 仅供自检/复用已加载的检测器；正常调用不传。
        self.core = core or ImageRecognitionPipeline(cfg, self.wlog)
        self.yolo = self.core.yolo
        self.clrnet = self.core.clrnet
        self.vehicle = self.core.vehicle
        self.pcfg = pipeline_cfg or PipelineConfig()
        # 相机内参按 EXIF 方向换算（见 _intrinsics_for）；同一方向/尺寸复用。
        self._geos: dict[tuple, GeoReferencer] = {}
        self._undistorters: dict[tuple, Callable] = {}
        self.errors: list[str] = []

    # ---- 图像预处理（与车载 Pipeline._load_image 一致，另处理 EXIF 方向） ----
    @staticmethod
    def _display_dims(w: int, h: int, orientation: int) -> tuple[int, int]:
        """原图 (w,h) 按 EXIF 方向旋转后的显示尺寸。"""
        if orientation in (5, 6, 7, 8):
            return h, w
        return w, h

    def _intrinsics_for(self, orientation: int, w: int, h: int):
        """把原始（未旋转）相机内参换算到 EXIF 旋转后的显示像素坐标系。

        车载相机原始影像是 7360x4912 横放，EXIF Orientation=8 时按 90°
        旋转显示为 4912x7360 竖图；若仍用原始 cx/cy，主点会偏到画面一侧，
        地平线以上的目标会被错误地投到地面。这里按 Pillow 的旋转映射
        （ROTATE_90/ROTATE_270/...）同步换算主点与焦距。
        """
        f = self.pcfg.fisheye
        fx, fy, cx, cy = f["fx"], f["fy"], f["cx"], f["cy"]
        if orientation == 2:            # FLIP_LEFT_RIGHT
            cx = w - 1 - cx
        elif orientation == 3:          # ROTATE_180
            cx, cy = w - 1 - cx, h - 1 - cy
        elif orientation == 4:          # FLIP_TOP_BOTTOM
            cy = h - 1 - cy
        elif orientation == 5:          # TRANSPOSE
            fx, fy = fy, fx
            cx, cy = cy, cx
        elif orientation == 6:          # ROTATE_270（90° 顺时针）
            fx, fy = fy, fx
            cx, cy = h - 1 - cy, cx
        elif orientation == 7:          # TRANSVERSE
            fx, fy = fy, fx
            cx, cy = h - 1 - cy, w - 1 - cx
        elif orientation == 8:          # ROTATE_90（90° 逆时针）
            fx, fy = fy, fx
            cx, cy = cy, w - 1 - cx
        return float(fx), float(fy), float(cx), float(cy)

    def _geo_for(self, orientation: int, w: int, h: int) -> GeoReferencer:
        key = (int(orientation), int(w), int(h))
        geo = self._geos.get(key)
        if geo is None:
            fx, fy, cx, cy = self._intrinsics_for(orientation, w, h)
            f = dict(self.pcfg.fisheye)
            f.update(fx=fx, fy=fy, cx=cx, cy=cy)
            geo = GeoReferencer(replace(self.pcfg, fisheye=f))
            self._geos[key] = geo
        return geo

    def _undistorter_for(self, orientation: int, w: int, h: int) -> Callable:
        """返回“全分辨率显示像素 → 去鱼眼畸变像素”的批量转换函数。

        检测在未矫正的原图上完成（与“影像识别”页一致，避免 remap 改变
        车道线几何后漏检）；只有参与地理参考的稀疏点做鱼眼去畸变，再按
        针孔模型反投影，既保留识别效果又保证落点精度。
        """
        key = (int(orientation), int(w), int(h))
        fn = self._undistorters.get(key)
        if fn is not None:
            return fn

        import cv2

        fx, fy, cx, cy = self._intrinsics_for(orientation, w, h)
        f = self.pcfg.fisheye
        K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
                     dtype=np.float64)
        D = np.array([f["k1"], f["k2"], 0.0, 0.0], dtype=np.float64)

        def undistort(points: np.ndarray) -> np.ndarray:
            arr = np.asarray(points, dtype=np.float64).reshape(-1, 1, 2)
            if arr.size == 0:
                return np.empty((0, 2), dtype=np.float64)
            out = cv2.fisheye.undistortPoints(arr, K, D, P=K)
            return out.reshape(-1, 2)

        self._undistorters[key] = undistort
        return undistort

    def _load_work_image(self, path: Path):
        import cv2
        from PIL import Image, ImageOps

        with Image.open(path) as im:
            try:
                orientation = int(im.getexif().get(274, 1) or 1)
            except Exception:
                orientation = 1
            im = ImageOps.exif_transpose(im)
            arr = np.array(im.convert("RGB"))
        bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        h, w = bgr.shape[:2]          # 显示（旋转后）尺寸
        raw_w, raw_h = self._display_dims(w, h, orientation)
        scale = self.pcfg.resize_max_dim / max(w, h)
        work = cv2.resize(bgr, (int(w * scale), int(h * scale)))
        return work, scale, (w, h), (raw_w, raw_h), orientation

    @staticmethod
    def _mask_ego(img: np.ndarray) -> np.ndarray:
        """把自车车顶/引擎盖区域柔化成路面颜色，再交给 CLRNet。

        车载鱼眼影像底部中央是自车车顶和行李架：行李架的金属边会被
        CLRNet 当成两条平行车道线，而且车辆检测器不会把自车识别成车辆，
        绘制时也不会断开。这里只在车道检测输入上抹掉该区域（标注图仍用
        原图），不影响检测框与地理参考坐标。
        """
        import cv2

        h, w = img.shape[:2]
        poly = np.array([
            [0.10 * w, 1.00 * h], [0.90 * w, 1.00 * h],
            [0.70 * w, 0.62 * h], [0.30 * w, 0.62 * h],
        ], np.int32)
        alpha = np.zeros((h, w), np.uint8)
        cv2.fillConvexPoly(alpha, poly, 255)
        sigma = max(6.0, 0.010 * max(w, h))
        alpha = cv2.GaussianBlur(alpha, (0, 0), sigma).astype(np.float32) / 255.0
        # 取掩膜上方路面的中位色，避免引入新的高对比边缘。
        y0, y1 = int(0.50 * h), int(0.58 * h)
        x0, x1 = int(0.38 * w), int(0.62 * w)
        strip = img[y0:y1, x0:x1]
        color = np.median(strip.reshape(-1, 3), axis=0) if strip.size else 100.0
        fill = np.full_like(img, color)
        return (img.astype(np.float32) * (1.0 - alpha[..., None])
                + fill.astype(np.float32) * alpha[..., None]).astype(np.uint8)

    @staticmethod
    def _clip_lane_at_ego(lane, h: int):
        """去掉自车车顶以下的近场车道点。

        车载鱼眼影像的下部是自车车顶/行李架，CLRNet 的折线端点可能落到
        画面底角（鱼眼黑边），再与路面上的点连成一条扫过车身的线。这里
        统一在自车车顶上方（0.60H）截断；绘制与 SHP 都不再压住自车，
        JSON 仍保留完整折线。
        """
        from .image_recognition import Lane

        y_max = 0.60 * h
        pts = [(x, y) for x, y in lane.points if y <= y_max]
        if len(pts) < 2:
            return None
        if len(pts) == len(lane.points):
            return lane
        return Lane(lane.score, pts, edge=lane.edge, kind=lane.kind)

    # ---- 逐图处理 ----
    @staticmethod
    def _stems(matched) -> list[str]:
        stems: list[str] = []
        seen: set[str] = set()
        for im, _pose in matched:
            base = _safe_name(f"{im.session}__{Path(im.filename).stem}")
            stem = base
            k = 2
            while stem in seen:
                stem = f"{base}_{k}"
                k += 1
            seen.add(stem)
            stems.append(stem)
        return stems

    def _georef_detections(self, dets, scale: float, pose, geo: GeoReferencer,
                           undistort: Callable) -> list[dict]:
        feats = []
        if not dets:
            return feats
        uv = np.array([[(d.bbox[0]) / scale, (d.bbox[3]) / scale] for d in dets],
                      dtype=np.float64)
        uv = undistort(uv)
        for d, (u, v) in zip(dets, uv):
            if not (np.isfinite(u) and np.isfinite(v)):
                continue
            gp = geo.pixel_to_ground(float(u), float(v), pose)
            if gp.valid and gp.dist <= MAX_POINT_DIST_M:
                feats.append({
                    "class_id": d.class_id,
                    "class_cn": d.class_cn or CLASS_CN.get(d.class_id, ""),
                    "session": pose.session,
                    "image": pose.image_filename,
                    "x": gp.x, "y": gp.y,
                    "dist": gp.dist,
                    "score": d.score,
                })
        return feats

    def _georef_lanes(self, lanes, scale: float, pose, geo: GeoReferencer,
                      undistort: Callable) -> list[dict]:
        feats = []
        for lane in lanes:
            if not lane.points:
                continue
            # 工作图像素 → 显示（旋转后）全分辨率像素 → 去鱼眼畸变
            uv = np.array([[px / scale, py / scale] for px, py in lane.points],
                          dtype=np.float64)
            uv = undistort(uv)
            gpts: list[tuple[float, float, float] | None] = []
            for u, v in uv:
                if not (np.isfinite(u) and np.isfinite(v)):
                    gpts.append(None)
                    continue
                g = geo.pixel_to_ground(float(u), float(v), pose)
                if not g.valid or g.dist > MAX_LANE_DIST_M:
                    gpts.append(None)
                else:
                    gpts.append((g.x, g.y, g.dist))

            # 从画面底部（最近处）向上取连续的有效段；地平线以上/过远的
            # 点会让整条线失去意义，但不能因此丢掉近处真实标线。
            n = len(gpts)
            ib = max(range(n), key=lambda i: lane.points[i][1])
            blocks: list[tuple[int, int]] = []
            start = None
            for i in range(n + 1):
                good = i < n and gpts[i] is not None
                if good and start is None:
                    start = i
                elif not good and start is not None:
                    blocks.append((start, i - 1))
                    start = None
            if not blocks:
                continue
            block = next((blk for blk in blocks if blk[0] <= ib <= blk[1]), None)
            if block is None:
                block = min(blocks, key=lambda blk: min(abs(blk[0] - ib),
                                                        abs(blk[1] - ib)))
            a, b = block
            if b - a + 1 < 2:
                continue
            seg = [gpts[i] for i in range(a, b + 1) if gpts[i] is not None]
            kind = lane.kind or ("edge" if lane.edge else "center")
            feats.append({
                "session": pose.session,
                "image": pose.image_filename,
                "side": kind[:8],
                "points": [(x, y) for x, y, _d in seg],
                "avg_dist": float(np.mean([d for _x, _y, d in seg])),
            })
        return feats

    def run(
        self,
        project: DataProject,
        output_dir: str | Path,
        *,
        max_images: int = 0,
        progress_cb: Callable | None = None,
        pose_crs: str | None = None,
        output_crs: str | None = None,
        use_fisheye: bool = True,
        enable_change: bool = True,
    ) -> dict:
        import cv2
        from pyproj import CRS

        out = Path(output_dir)
        img_dir = out / IMAGES_SUBDIR
        shp_dir = out / SHP_SUBDIR
        img_dir.mkdir(parents=True, exist_ok=True)
        shp_dir.mkdir(parents=True, exist_ok=True)

        matched = list(project.matched)
        if max_images:
            matched = matched[:int(max_images)]
        if not matched:
            raise ValueError("没有可配对的影像与轨迹数据")

        poses = [p for _im, p in matched]
        bounds = validate_pose_coordinates(poses)
        lon_c = (bounds[0] + bounds[2]) / 2.0
        lat_c = (bounds[1] + bounds[3]) / 2.0

        pose_crs_obj = coords.parse_crs(pose_crs, field="pose_crs") \
            or CRS.from_epsg(4326)
        if not pose_crs_obj.is_geographic:
            raise coords.CRSInvalidError(
                f"位姿文件使用经纬度列，位姿坐标系不能是投影坐标系"
                f"「{coords.describe(pose_crs_obj)}」。",
                field="pose_crs",
                hint="请填写地理坐标系（如 EPSG:4326 / EPSG:4490）；"
                     "需要投影成果请在输出坐标系中填写。")
        target_override = coords.parse_crs(output_crs, field="output_crs")
        plan = make_plan(
            pose_crs_obj, target_override,
            center_lon=lon_c, center_lat=lat_c,
            source_origin="lonlat",
            target_origin="user" if target_override is not None else "default:pose",
            force_local_tm=True)
        prepare_poses(poses, pose_crs_obj, plan.working_crs,
                      transformer=plan.to_working())
        self.wlog(f"位姿坐标系：{coords.crs_label(pose_crs_obj)}；"
                  f"工作坐标系：{coords.crs_label(plan.working_crs)}；"
                  f"输出坐标系：{coords.crs_label(plan.target_crs)}")

        # HDI 的 col11 是采集坐标系的 Z 值，可能含局部基准偏移（例如地面
        # 高程 10m 而相机离地仅 2m）；直接当作离地高度会把所有距离放大约
        # 5 倍。车载相机离地高度通常 2–3m，明显超出该范围时退回配置值。
        import statistics
        med_alt = statistics.median([float(p.alt) for p in poses])
        cam_height = None
        if not (0.5 <= med_alt <= CAM_HEIGHT_SANE_MAX):
            cam_height = float(self.pcfg.cam_height_default)
            self.wlog(
                f"HDI 高程中位数 {med_alt:.2f} m，不像相机离地高度"
                f"（可能含局部基准偏移），按离地 {cam_height:.2f} m 计算地面投影。")
        else:
            self.wlog(f"相机离地高度：位姿高程中位数 {med_alt:.2f} m")
        if bounds[2] - bounds[0] > 0.5:
            self.wlog("警告：位姿经度跨度超过 0.5°，局部 TM 的网格北与真北可能存在偏差；"
                      "如成果方向异常，请改用更合适的输出/工作投影并复核。")

        total = len(matched)
        stems = self._stems(matched)
        started = time.time()
        ok = 0
        failed = 0
        lane_total = 0
        det_counts = {cid: 0 for cid in self.cfg.yolo_class_ids}
        session_points: dict[str, list[dict]] = {}
        session_lanes: dict[str, list[dict]] = {}
        per_session: dict[str, dict] = {}
        errors = self.errors

        for i, (im, pose) in enumerate(matched, 1):
            display = f"{im.session}/{im.filename}"
            t0 = time.time()
            if progress_cb:
                progress_cb(i, total, display, 0, 0, None, "")
            try:
                work, scale, disp_dims, src_dims, orientation = \
                    self._load_work_image(im.path)
                geo = self._geo_for(orientation, src_dims[0], src_dims[1])
                if use_fisheye:
                    undistort = self._undistorter_for(
                        orientation, src_dims[0], src_dims[1])
                else:
                    undistort = lambda pts: np.asarray(pts, dtype=np.float64).reshape(-1, 2)
                h, w = work.shape[:2]
                dets = self.yolo.detect(work)
                # 与车载一致：画面底部中央多为自车车顶/引擎盖反光，其检出
                # 既不可靠也无法落到有意义的点位。
                if dets:
                    def _not_ego(d):
                        y1 = d.bbox[1]
                        cx = (d.bbox[0] + d.bbox[2]) / 2
                        return not (y1 > 0.64 * h and 0.10 * w < cx < 0.90 * w)
                    dets = [d for d in dets if _not_ego(d)]
                vehicle_boxes: list[tuple[float, float, float, float]] = []
                if self.vehicle is not None:
                    try:
                        vehicle_boxes = [v.bbox for v in self.vehicle.detect(work)]
                    except Exception:
                        vehicle_boxes = []
                lanes = self.clrnet.detect(
                    self._mask_ego(work), vehicle_boxes, dets)
                lanes = [cl for cl in
                         (self._clip_lane_at_ego(lane, h) for lane in lanes)
                         if cl is not None]
                # 先绘制：draw_result 会按最终位置给每条线写入 kind
                #（edge/center），SHP 的 SIDE 与 JSON 的 kind 必须一致。
                canvas = draw_result(work, dets, lanes, vehicle_boxes)

                geo_pose = pose if cam_height is None else replace(pose, alt=cam_height)
                pts_feat = self._georef_detections(dets, scale, geo_pose, geo, undistort)
                lane_feat = self._georef_lanes(lanes, scale, geo_pose, geo, undistort)
                session_points.setdefault(im.session, []).extend(pts_feat)
                session_lanes.setdefault(im.session, []).extend(lane_feat)
                out_img = img_dir / f"{stems[i - 1]}.jpg"
                out_json = img_dir / f"{stems[i - 1]}.json"
                if not imwrite_unicode(
                    str(out_img), canvas,
                    [cv2.IMWRITE_JPEG_QUALITY, int(self.cfg.jpeg_quality)],
                ):
                    raise IOError(f"标注图写入失败：{out_img.name}")
                write_result_json(
                    out_json,
                    image_name=im.filename,
                    annotated_name=out_img.name,
                    width=w,
                    height=h,
                    detections=dets,
                    lanes=lanes,
                    yolo_model=str(self.cfg.yolo_model),
                    clrnet_model=str(self.cfg.clrnet_model),
                    extra={
                        "session": im.session,
                        "source_image": im.filename,
                        "source_width": int(src_dims[0]),
                        "source_height": int(src_dims[1]),
                        "display_width": int(disp_dims[0]),
                        "display_height": int(disp_dims[1]),
                        "orientation": int(orientation),
                        "scale": round(float(scale), 6),
                    },
                )

                ok += 1
                lane_total += len(lanes)
                image_counts = {}
                for d in dets:
                    image_counts[d.class_id] = image_counts.get(d.class_id, 0) + 1
                for cid, n in image_counts.items():
                    det_counts[cid] = det_counts.get(cid, 0) + n
                detail = " ".join(
                    f"{CLASS_CN.get(cid, cid)}:{image_counts.get(cid, 0)}"
                    for cid in self.cfg.yolo_class_ids
                )
                elapsed_ms = int(round((time.time() - t0) * 1000))
                self.wlog(
                    f"[{i}/{total}] {display} 目标:{len(dets)}（{detail}） "
                    f"车道线:{len(lanes)} 有效落点:{len(pts_feat)} "
                    f"用时:{elapsed_ms}ms"
                )
                if progress_cb:
                    progress_cb(i, total, display, len(dets), len(lanes), True, "")
            except Exception as exc:
                failed += 1
                msg = str(exc) or exc.__class__.__name__
                errors.append(f"{display}: {msg}")
                self.wlog(f"[{i}/{total}] {display} 失败：{msg}")
                if progress_cb:
                    progress_cb(i, total, display, 0, 0, False, msg)

        # ---- 按期次导出 SHP（working 米制 → 目标 CRS） ----
        to_target = plan.to_target()
        for sname, pts in session_points.items():
            lanes_feat = session_lanes.get(sname, [])
            pts_out = _transform_point_features(pts, to_target)
            lanes_out = _transform_line_features(lanes_feat, to_target)
            safe = _safe_name(sname, fallback="session")
            for prefix in (f"result_{safe}.", f"result_lanes_{safe}."):
                for msg in clean_vector_outputs(shp_dir, prefix=prefix):
                    errors.append(msg)
            sp = shp_dir / f"result_{safe}.shp"
            sl = shp_dir / f"result_lanes_{safe}.shp"
            try:
                export_points_shp(sp, pts_out, crs=plan.target_crs)
            except Exception as e:
                errors.append(f"期次 {sname} 点 SHP 导出失败：{e}")
            try:
                export_lines_shp(sl, lanes_out, crs=plan.target_crs)
            except Exception as e:
                errors.append(f"期次 {sname} 线 SHP 导出失败：{e}")
            per_session[sname] = {
                "det": len(pts_out),
                "lane": len(lanes_out),
                "shp": str(sp) if sp.is_file() else "",
                "lanes_shp": str(sl) if sl.is_file() else "",
            }

        # ---- 多期次时序变化（与车载一致，复用同一匹配算法） ----
        change_count = 0
        change_path = ""
        for msg in clean_vector_outputs(shp_dir, prefix="result_change."):
            errors.append(msg)
        if enable_change and len(session_points) >= 2:
            changes = detect_changes(
                session_points,
                class_ids=list(self.cfg.yolo_class_ids),
                class_cn=CLASS_CN,
            )
            change_count = len(changes)
            if changes:
                change_feats = [dict(c, class_id=c.get("class_id", -1),
                                     class_cn=c.get("class_cn", ""),
                                     session=f"{c['session_a']}->{c['session_b']}",
                                     image=c.get("change_type", ""),
                                     dist=0.0, score=0.0) for c in changes]
                change_feats = _transform_point_features(change_feats, to_target)
                cp = shp_dir / "result_change.shp"
                try:
                    export_points_shp(cp, change_feats, crs=plan.target_crs)
                    change_path = str(cp) if cp.is_file() else ""
                except Exception as e:
                    errors.append(f"时序变化 SHP 导出失败：{e}")

        # ---- 报告 ----
        report = {
            "mode": "dataset",
            "data_dir": str(project.root),
            "output_dir": str(out),
            "images_dir": str(img_dir),
            "shp_dir": str(shp_dir),
            **plan.report(),
            "total": total,
            "success": ok,
            "failed": failed,
            "camera_height_m": (cam_height if cam_height is not None
                                else f"from_pose(median={med_alt:.2f})"),
            "max_lane_dist_m": MAX_LANE_DIST_M,
            "max_point_dist_m": MAX_POINT_DIST_M,
            "per_session": per_session,
            "change_count": change_count,
            "change_path": change_path,
            "errors": errors,
        }
        report_path = out / REPORT_NAME
        try:
            report_path.write_text(
                json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as e:
            errors.append(f"提取报告写入失败: {e}")
            report_path = None

        shp_files = sorted(p.name for p in shp_dir.glob("*.shp"))
        result = {
            "mode": "dataset",
            "output_dir": str(out),
            "images_dir": str(img_dir),
            "shp_dir": str(shp_dir),
            "total": total,
            "success": ok,
            "failed": failed,
            "det_counts": {CLASS_CN.get(k, str(k)): v for k, v in det_counts.items()},
            "lane_count": lane_total,
            "seconds": round(time.time() - started, 2),
            "per_session": per_session,
            "change_count": change_count,
            "change_path": change_path,
            "crs": plan.report(),
            "report_path": str(report_path) if report_path else "",
            "shp_count": len(shp_files),
        }
        self.wlog(
            f"完成：成功 {ok}，失败 {failed}，车道线 {lane_total}，"
            f"SHP {len(shp_files)} 个，输出目录 {out}"
        )
        return result
