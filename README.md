# AI Vision Tool · 众源感知自动解译工具

免训练、双击可用的桌面客户端。输入众源感知影像目录（车载前视 / 无人机航拍 + 位姿），
自动完成 **车道线 / 交通标志 / 信号灯 / 路侧设施 / 动态障碍** 识别与时序变化提取，
输出 **SHP 与 File GDB**。输入输出坐标系不写死，成果 CRS 跟随主输入并可覆盖。

当前版本 **v0.6.6**，安装包见
[GitHub Releases](https://github.com/huyang-jiemo/ai_vision_tool_new/releases/latest)。

## 近期更新（v0.6.6）
- **macOS 改为 DMG 分发**：Release 直接提供 `AIVisionTool-macOS-arm64.dmg`，
  双击挂载后把 `AIVisionTool.app` 拖入“应用程序”即可运行，不再需要先解压 zip。

## 近期更新（v0.6.5）
- **“影像识别提取”合并车载能力**：菜单更名为“影像识别提取”，屏蔽原“车载影像提取”
  入口；选择的目录同时含图片与轨迹时，输出 `<目录名>_output/images_direct`
  标注成果与 `<目录名>_output/shp` 矢量成果。
- **数据集模式 SHP**：六类目标点、车道线与多期次变化按期次导出 SHP（属性与车载
  提取一致）；成果 CRS 默认跟随位姿（EPSG:4326），`DIST/AVGDIST` 为米。
- **车载鱼眼影像适配**：按 EXIF 方向换算相机内参，对参与地理参考的稀疏点做鱼眼
  去畸变；自车车顶/行李架区域不再被误识别为车道线，也不会在地平线附近投出数
  百米/数公里的异常落点。

## 近期更新（v0.6.2）
- **缺坐标系不再要求填写**：矢量缺少 CRS 时按“同数据集其他图层 → 与主输入范围重合
  （本工具生成的成果直接跟随主输入）→ 同项目邻近矢量”自动统一；变化比对可直接
  使用正射提取成果，全程无需填写 EPSG。
- **启动更快**：缺 CRS 自动判断改为读取 Shapefile 文件头与 `.prj` 文本，现场数据
  正射预检由约 12 秒降到 0.65 秒；点击“开始”立即给出“正在启动…”反馈。
- **界面更紧凑**：字号、导航、间距压缩，内容区全宽铺满；结果预览默认适应高度，
  长图不再是一条窄带。

## 影像识别提取（独立页面）
“影像识别提取”是顶部第一个导航项，与正射、比对、点云完全独立，使用单独的
运行状态与后台线程。原“车载影像提取”菜单已屏蔽，其能力合并到本页面：
选择的目录带轨迹数据时，自动同时输出识别成果和 SHP 矢量成果。

- **输入**：选择一个影像目录，支持两种组织方式：
  - **纯图片目录**：只扫描该目录第一层（不递归），支持 jpg / jpeg / png /
    bmp / tif / tiff；
  - **带轨迹的数据目录**：`照片/<期次>/CAM_1/*.jpg` + `轨迹/<期次>/iScan-Image-1.hdi`
    （与车载影像提取的数据组织一致），按文件名顺序按 1:1 配对影像与位姿。
- **输出**：
  - 纯图片目录：自动创建同级 `<目录名>_direct`，目录内为与原图**同尺寸**的
    标注 JPG + 每图同名 JSON + 运行日志；
  - 带轨迹目录：自动创建同级 `<目录名>_output`，目录内为：
    - `images_direct/`：逐张标注 JPG（最长边 2048 的工作图）+ 同名 JSON
      （`width/height` 为标注图尺寸，额外含 `session`、`source_width`、
      `source_height`、`display_width`、`display_height`、`orientation`、
      `scale`，便于换算回原始影像）；
    - `shp/`：按期次导出 `result_<期次>.shp`（检测点，字段 CLASSID /
      CLASSCN / SESSION / IMAGE / DIST / SCORE）、`result_lanes_<期次>.shp`
      （车道线，字段 SESSION / IMAGE / SIDE=edge/center / AVGDIST）；两个
      及以上期次时另有 `result_change.shp`（stable / appeared / disappeared）；
    - `提取报告.json`：坐标系、期次统计、相机离地高度、错误汇总；以及运行日志。
  - 两种模式在输出目录已存在时都会先确认是否清空重建。
- **SHP 坐标系与距离**：默认跟随位姿坐标系（HDI 经纬度，EPSG:4326）；
  `DIST/AVGDIST` 始终为米。HDI 的 Z 列若明显不是相机离地高度（例如含局部
  基准偏移，梨园数据的中位数约 12.8m），按配置的相机离地高度 2.2m 计算地面
  投影，避免所有距离被整体放大。车道线只导出离车 100m 以内的连续段，避免
  地平线附近的折线投到数百米外。
- **六类目标**：信号灯、标志牌、抛洒物、锥桶、护栏、栅栏。使用
  `models/yolov5s_road.onnx`，界面默认置信度 0.25，NMS IoU 0.50。
- **车道线**：使用 `models/clrnet/clrnet_r18_tusimple.onnx`，默认置信度 0.35、
  NMS 横向距离阈值 50、top-k 6，预处理裁掉画面下方 25%（`lane_cut_ratio=0.25`）。
  后处理依次完成：
  - 低置信度候选做“路面标线支持度”复核，过滤护栏/绿化带伪线；
  - 同一物理车道的重复候选合并，并按重叠区横向位置从左到右排序；
  - 鲁棒多项式平滑，抑制折线锯齿/局部歪斜；低置信度候选再沿法线整体吸附
    到最近的白色标线（偏移不超过 50px），修正整体偏移；
  - 相邻两条线严重交叉时，中间的交叉对（路口导向箭头、停止线等误检）成对
    丢弃，最外侧交叉对校正横向顺序；
  - CLRNet 漏掉的最外侧路缘实线，用白线掩膜 + Hough 聚类补线：沿候选方向
    扫描 ±14px 标线支持、按最长支持段拟合并沿虚线延伸，车辆框内像素不参与
    支持判定；延伸只在很短的断漆空档内进行（≤2% 画面高度），且外补线的
    上下端严格限制在锚定车道的纵向范围内，避免顺着桥梁栏杆、树冠等结构
    延伸到画面上方；同一路缘被拆成的多段首尾相接时按并集合并；候选需与已有
    车道保持足够的法向距离（≥9% 画面宽度）、位于车道外侧、与车道之间是路面，
    且长度不小于画面对角线的 20%（过滤锥桶/立柱/人行道沿/车身反光）；候选
    与锚定线的间距要接近一条车道宽，或紧贴锚定线（窄路肩），两者之间的渠化
    标线（导流岛边缘、停止线、路缘转角）不补；
  - 落在护栏检测框内的车道（金属梁顶面的白边）和几乎整条落在栅栏框内的
    “车道”（栏杆连成的亮线）先剔除；实测画不出足够长度的候选也丢弃，
    避免错误候选干扰外侧补线的锚点选择；最外侧候选若离相邻车道不到 0.72
    个车道宽（挡墙顶、路缘石等结构亮边），同样剔除；
  - 绘制时用 `models/yolo11n.onnx`（COCO car/motorcycle/bus/truck）检测车辆，
    车道折线在车辆框处断开，避免“车道线盖住车”；植被/鱼眼黑边内也不绘制，
    远处折线不会外推到树冠上；再按本车道涂漆的亮度/饱和度基线收缩线尾，
    自车车顶行李架等金属亮边不会被画成车道线；小障碍（栅栏立柱、路缘墩、
    阴影）造成的缺口自动接上，车辆遮挡处保持断开，线尾的零碎短段丢弃。
    JSON 中仍保留完整折线坐标。
  - 标注颜色只保留两种：**道路边缘线深蓝色、道路中间的中心线深绿色**。
    外侧补线一律是道路边缘；CLRNet 最外侧线默认为道路边缘，但线外紧邻车辆
    （说明外面还有相邻车道或路边停车带，如 1164 的公交车道、2746 的停车位）
    时按中心线处理；中间线一律中心线。线宽按画面宽度自适应（3~10px，1920 宽
    约 4px），保证清晰又不遮挡原图细节。
  CULane 权重 `models/clrnet/clrnet_r18_culane.onnx` 也随包保留，可在
  `pipeline/recognition_config.py` 中切换（模型参数 conf 0.40、top-k 4；
  官方 CULane 裁剪比为 270:590，但对普通 1920×1080 行车影像实测裁剪约
  30% 更稳，切换时建议把 `lane_cut_ratio` 调到约 0.30）。
- **执行设备**：ONNX Runtime 按 CUDA → DirectML → CoreML → CPU 的顺序自动选择
  当前环境可用的执行器。macOS 构建使用标准 `onnxruntime`（CoreML）；Windows
  构建使用 `onnxruntime-directml`（任意 DX12 GPU，无 GPU 时自动回退 CPU）。
- **样例数据指标**（100 张标注图，六类目标）：macro P 93.8% / R 93.1%，
  micro P 92.9% / R 93.6%。样例标签不含车道线真值，车道线只能做视觉验证：
  6755 张 1920×1080 武汉影像随机抽 100 张（seed 42），94 张至少输出一条
  车道线、89 张输出两条及以上、63 张输出三条及以上，平均 2.70 条/图；
  折线与车道边界基本吻合。外侧补线只保留长度足够的真实路缘，护栏顶面、
  栅栏栏杆、人行道沿上的伪线会被剔除，因此车道线数量比早期版本略少、
  但错误线条明显减少。另对 7 张人工标注问题图和 seed 20261202 随机
  抽取的 5 张 6000_wuhan 影像逐张复核，确认标线贴合、无压护栏/压车线条。

## 坐标系规则（v0.6.2）
- **输入 CRS 优先从数据自身读取**：影像直接读文件；矢量缺少或损坏坐标系时，依次尝试
  同数据集其他图层 → 与主输入范围重合（本工具成果直接跟随主输入）→ 同项目邻近矢量
  的坐标范围（如由轨迹 `.shp` 推断存量 GDB）。全部证据不足才报错（`CRS_REQUIRED`）
  并聚焦对应输入框；填写 EPSG:xxxx、WKT 或 `.prj` 路径后重试。
- **输出默认跟随主输入**：车载跟随位姿（`.hdi` 经纬度，默认 EPSG:4326）；
  正射跟随 DOM 影像；变化比对跟随新成果 GDB。可用 `output_crs` 显式覆盖。
  车载 `.hdi` 的经纬度列固定为度，位姿坐标系只能填地理坐标系；需要投影成果时
  在“输出坐标系”中填写。
- **次要输入自动转换**：存量 GDB、比对底图逐层读取真实 CRS 后转到工作坐标系；
  GDB 内混合 CRS 也逐层转换，不再统一强制为某一种投影。
- **内部统一米制**：所有阈值、缓冲、匹配、长度/面积都在米制工作坐标系中计算；
  目标投影尺度或子午线收敛角不合格时，自动改用数据中心的局部 TM（不改变输出 CRS）。
- 支持经纬度（度）输入/输出；`DIST/AVGDIST/LEN_M/AREA_M2` 始终为米，与输出 CRS 无关。
- 仅支持 2D 地理/投影 CRS；compound 取水平分量，Engineering/地心 CRS 拒绝并提示。

## 硬约束
- 原生桌面应用（macOS `.app` / Windows `.exe`），双击即用，目标机无需装 Python / torch / GDAL。
- 零训练：随包权重直接推理。影像识别页使用 YOLOv5s_road + CLRNet，
  其余车载/正射流水线仍使用 YOLO11n（COCO）+ 传统 CV 车道线。
- 无签名：macOS 首次打开需在「系统设置 → 隐私与安全性」选择「仍要打开」。

## 快速开始（开发）
```bash
bash run.command        # macOS：建 venv → 装依赖 → 起界面
run.bat                # Windows
```

## 从源码构建安装包
仓库只保留源码（约 30 MB），克隆即可构建；推理权重 `models/yolo11n.onnx` 已入库，
**无需联网下载模型**。

```bash
# 构建请使用 Python 3.11：运行时固定 numpy<2.0，3.13+ 没有对应 wheel
python3.11 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt -r requirements-build.txt
pyinstaller build.spec --noconfirm
```

产物：
- macOS：`dist/AIVisionTool.app`（交付包封装为 `AIVisionTool-macOS-arm64.dmg`，
  双击挂载后拖入“应用程序”）
- Windows：`dist/AIVisionTool/AIVisionTool.exe`（onedir 布局，中间产物）

### Windows 单文件交付（推荐）

客户只需要一个 **`AIVisionTool-Windows-x64.exe`**：双击即用、离线可用、无需安装
Python/GDAL/WebView2，也不需要解压一堆文件。

在 onedir 构建并拷入 `webview2-runtime/` 之后执行：

```bash
python tools/make_payload.py                 # → build/payload.zip + payload.version
pyinstaller build_launcher.spec --noconfirm --distpath dist_single
python tools/make_single_exe.py              # → dist_single/AIVisionTool-Windows-x64.exe
```

工作原理：
- 启动器本体只有十几 MB；`payload.zip` 追加在 exe 末尾（不在 PyInstaller datas 里，
  所以每次启动不会重复解压约 600 MB）。PyInstaller 6 从文件末尾向前搜索自身归档
  cookie，追加数据不影响启动，代码签名也兼容（**签名请对最终 exe 进行**）。
- **首次启动**：解压到 `%LOCALAPPDATA%\AIVisionTool\app\<版本>-<内容摘要>`（约需
  1.5 GB 空间），启动画面显示进度；完成后写 `.ready` 标记。
- **之后启动**：直接运行已解压的主程序，秒开；升级时按版本+内容摘要解压到新目录，
  成功后自动清理旧版本。
- IT 可用环境变量 `AVT_HOME` 把运行时目录重定向到共享盘/指定目录。
- 排障日志：`%LOCALAPPDATA%\AIVisionTool\启动器日志.log`。

> ⚠️ 交付 exe 约 725 MB 且会自解压到用户目录，未签名时可能触发 SmartScreen / 杀软
> 拦截。正式分发建议对**最终 exe**做代码签名，并在交付说明中注明首次启动需 1.5 GB
> 磁盘空间。CI 同时生成 `SHA256SUMS.txt` 供离线核验。

> `build/`、`dist/` 为本地构建缓存，已在 `.gitignore` 中，不随仓库分发。
>
> ⚠️ Windows 交付包还需内置 **WebView2 固定版运行时**（解压即用、目标机零安装零下载），
> 这一步由 CI 自动完成（见 `.github/workflows/build.yml`）。本地手工打包默认不含，
> 在缺少 WebView2 的内网机器上会因回退 IE 内核而白屏。

构建与发布由 GitHub Actions 完成（见 `.github/workflows/build.yml`，master 分支触发构建、tag `v*` 发布）。

## 目录结构
```
app.py / api.py        桌面壳与 JS↔Python 桥
launcher.py            单文件启动器（首启解压 payload，之后秒开）
web/                   唯一界面源（index.html + css/ + js/）
pipeline/              解译核心（config/coords/crs_plan/data_loader/undistort/detector/
                       lane_detector/georeference/change_detector/exporter/imgio/processor/
                       dom_extractor/comparator）
models/                yolo11n.onnx（入库权重）+ download_models.py（重新导出用）
tools/                 预览构建、DOM 车道提取、坐标/启动器/回归自检、payload 与单文件生成
docs/                  交付文档（说明 / 技术设计 / 测试文档，md + docx）
requirements*.txt      运行时 / 构建期依赖
build.spec             PyInstaller onedir 打包（主程序）
build_launcher.spec    PyInstaller onefile 打包（启动器）
```
本地 IDE 与工具目录（`.idea/`、`.workbuddy/`、`.venv/`）不入库。

## 数据源
目录约定（已按真实数据核对）：
- `照片/<期次>/CAM_1/*.jpg` 影像
- `轨迹/<期次>/iScan-Image-1.hdi` 位姿（21 列，col9/10/11=相机 TM 坐标 X/Y/Z，col12/13=经纬度，col14/15/16=航向/俯仰/横滚；位置计算使用 col12/13 经纬度）

## 输出
- `result_<期次>.shp` / `.gdb`：检测目标点 + 车道线
- `result_change.shp` / `.gdb`：多期次时序变化要素（appeared / disappeared / stable）
- `preview/`：逐张标注预览
- 影像识别提取（带轨迹目录）：`<目录名>_output/images_direct/` 标注 JPG + JSON，
  `<目录名>_output/shp/` 下同样输出 `result_<期次>.shp`、`result_lanes_<期次>.shp`
  与 `result_change.shp`。
