/* ============================================================
   pages/img.js — 影像识别提取（YOLOv5 六类 + CLRNet 车道线）
   独立状态：scan_image_directory / start_image_recognition /
   get_image_recognition_status；不复用车载/正射/点云状态。
   纯图片目录输出 <目录>_direct；含轨迹数据时输出 <目录>_output
   （images_direct 标注成果 + shp 矢量成果）。
   ============================================================ */
(function (AVT) {
  'use strict';
  var U = AVT.ui, A = AVT.api, el = U.el;

  var CHIP = {
    idle: ['idle', '待机', ''],
    run: ['run', '执行中', 'dot'],
    done: ['done', '已完成', 'check'],
    warn: ['warn', '部分完成', 'bang'],
    fail: ['fail', '失败', 'bang']
  };

  var log = null, syncReady = null;
  var runStartTs = 0, pollTimer = null, elapsedTimer = null;
  var fileFilter = 'all', lastFiles = [], lastScan = null;
  var finished = false, starting = false, isRunning = false;

  var HINT_IDLE = '纯图片目录输出到同级“目录名_direct”；含轨迹数据的目录输出到同级“目录名_output”（images_direct + shp）。';

  function setHint(text, kind) { U.setHint(el('imgHint'), text, kind); }

  function splitName(name) {
    var i = Math.max(String(name).lastIndexOf('/'), String(name).lastIndexOf('\\'));
    return i < 0 ? ['', String(name)] : [String(name).slice(0, i + 1), String(name).slice(i + 1)];
  }

  function stateOf(f, current) {
    if (f.status === 'done') return 'done';
    if (f.status === 'failed') return 'failed';
    if (f.status === 'pending' && f.name === current) return 'running';
    return 'pending';
  }

  function rowHtml(f, st) {
    var ic, tag;
    if (st === 'done') { ic = U.ICON.done; tag = '<span class="ftag ftag--done">完成</span>'; }
    else if (st === 'failed') { ic = U.ICON.failed; tag = '<span class="ftag ftag--failed">失败</span>'; }
    else if (st === 'running') { ic = '<span class="spinner"></span>'; tag = '<span class="ftag ftag--running">处理中</span>'; }
    else { ic = U.ICON.pending; tag = '<span class="ftag ftag--pending">等待</span>'; }

    var seg = splitName(f.name);
    var tip = f.error ? (f.name + '：' + f.error) : f.name;
    var meta = '';
    if (st === 'done') {
      meta = '<span class="catchips">' +
        '<span class="catchip">目标 ' + (f.det || 0) + '</span>' +
        '<span class="catchip">线 ' + (f.lane || 0) + '</span></span>';
    }
    return '<div class="frow' + (st === 'running' ? ' is-current' : '') + '" title="' + U.esc(tip) + '">' +
      '<span class="fic fic--' + st + '">' + ic + '</span>' +
      '<span class="fname"><span class="fname__dir">' + U.esc(seg[0]) + '</span>' +
      '<span class="fname__file">' + U.esc(seg[1]) + '</span></span>' +
      meta + tag + '</div>';
  }

  function buildRowEl(f, st) {
    var tmp = document.createElement('div');
    tmp.innerHTML = rowHtml(f, st);
    return tmp.firstChild;
  }

  /* 大目录（如 6000 张）不能每 500ms 重建整个列表：文件集合/筛选变化时
     才整表重建，其余情况只替换状态发生变化的行。 */
  var rowCache = [], listSig = '';

  function rowSignature(shown) {
    var parts = [fileFilter, shown.length, (lastScan && lastScan.count) || 0];
    for (var i = 0; i < shown.length; i++) parts.push(shown[i].name);
    return parts.join('\u0001');
  }

  function renderFiles(files, current) {
    var box = el('imgFileList');
    var shown = files.filter(function (f) {
      if (fileFilter === 'done') return f.status === 'done';
      if (fileFilter === 'failed') return f.status === 'failed';
      return true;
    });
    var sig = rowSignature(shown);
    if (sig !== listSig) {
      listSig = sig;
      rowCache = [];
      if (!files.length) {
        box.innerHTML = '<div class="frow frow--ph">' +
          (lastScan && lastScan.count ? '点击“开始执行”后显示文件列表' : '选择影像目录后显示文件') +
          '</div>';
        return;
      }
      if (!shown.length) {
        box.innerHTML = '<div class="frow frow--ph">该筛选下暂无文件</div>';
        return;
      }
      var html = '';
      shown.forEach(function (f) { html += rowHtml(f, stateOf(f, current)); });
      box.innerHTML = html;
      var nodes = box.querySelectorAll('.frow');
      for (var i = 0; i < nodes.length && i < shown.length; i++) {
        var f = shown[i];
        rowCache.push({
          el: nodes[i], st: stateOf(f, current),
          det: f.det || 0, lane: f.lane || 0, err: f.error || ''
        });
      }
      return;
    }
    if (!shown.length) return;

    for (var k = 0; k < shown.length; k++) {
      var f2 = shown[k], st2 = stateOf(f2, current), c = rowCache[k];
      var det = f2.det || 0, lane = f2.lane || 0, err = f2.error || '';
      if (!c || c.st !== st2 || c.det !== det || c.lane !== lane || c.err !== err) {
        var node = buildRowEl(f2, st2);
        if (c && c.el.parentNode) c.el.parentNode.replaceChild(node, c.el);
        else box.appendChild(node);
        rowCache[k] = { el: node, st: st2, det: det, lane: lane, err: err };
      }
    }
  }

  function setOpenEnabled(enabled) {
    el('imgOpenOutTop').disabled = !enabled;
    el('imgOpenOut').disabled = !enabled;
  }

  function apply(s) {
    var total = s.total || (lastScan && lastScan.count) || 0;
    var prog = s.progress || 0;
    var files = s.files || [];
    var okN = files.filter(function (f) { return f.status === 'done'; }).length;
    var badN = files.filter(function (f) { return f.status === 'failed'; }).length;
    var pctv = total ? Math.round(prog / total * 100) : 0;

    var p = el('imgPct');
    p.innerHTML = pctv + '<span class="pct__u">%</span>';
    p.classList.toggle('is-full', total > 0 && pctv >= 100);
    el('imgPctSub').textContent = prog + ' / ' + total;
    el('imgBar').style.width = pctv + '%';
    el('imgTotal').textContent = total;
    el('imgOk').textContent = okN;
    el('imgBad').textContent = badN;
    el('imgBadTile').classList.toggle('is-zero', badN === 0);
    el('imgFileCount').textContent = total ? (okN + badN) + ' / ' + total : '';
    el('imgCurFile').textContent = s.current || '—';
    el('imgCurFile').title = s.current || '';

    var ms = runStartTs ? Date.now() - runStartTs : 0;
    el('imgTime').textContent = U.fmtElapsed(ms);
    var eta = el('imgEta');
    if (prog > 0 && prog < total && ms > 0) {
      eta.hidden = false;
      eta.textContent = '剩余约 ' + U.fmtElapsed(Math.round((total - prog) * (ms / prog)));
    } else {
      eta.hidden = true;
    }

    log.push(s.logs, s.log_seq);
    lastFiles = files;
    renderFiles(files, s.current);

    if (s.state === 'error') {
      finished = false; isRunning = false; starting = false;
      U.setChip(el('imgStateChip'), CHIP, 'fail');
      var msg = s.error || '发生未知错误';
      U.showErrBox('imgErrBox', '影像识别中断', msg);
      setHint('执行失败：' + msg, 'err');
      /* 中断时输出目录里可能已有部分成果，仍允许打开 */
      setOpenEnabled(!!el('imgOut').value);
    } else if (s.state === 'done') {
      finished = true; isRunning = false; starting = false;
      U.hideErrBox('imgErrBox');
      U.setChip(el('imgStateChip'), CHIP, badN ? 'warn' : 'done');
      var r = s.result || {};
      var extra = '';
      if (r.mode === 'dataset') {
        extra = '，SHP ' + (r.shp_count != null ? r.shp_count : 0) + ' 个' +
          (r.change_count ? '（变化 ' + r.change_count + '）' : '');
      }
      setHint('完成：成功 ' + (r.success != null ? r.success : okN) +
        '，失败 ' + (r.failed != null ? r.failed : badN) +
        '，车道线 ' + (r.lane_count != null ? r.lane_count : '—') +
        extra +
        '，耗时 ' + (r.seconds != null ? r.seconds + ' 秒' : U.fmtElapsed(ms)),
        badN ? 'warn' : 'ok');
      if (r.output_dir) {
        el('imgOut').value = r.output_dir;
        el('imgOut').title = r.output_dir;
      }
      setOpenEnabled(!!el('imgOut').value);
      U.toast('影像识别完成：成功 ' + okN + ' 张' + (badN ? '，失败 ' + badN + ' 张' : '') +
        (r.mode === 'dataset' ? '，已生成 SHP 成果' : ''), 'good');
    } else if (s.state === 'running') {
      finished = false; isRunning = true; starting = false;
      U.setChip(el('imgStateChip'), CHIP, 'run');
      setOpenEnabled(false);
      setHint('正在执行：' + (s.current || '加载模型…'), '');
    } else {
      if (!isRunning) {
        U.setChip(el('imgStateChip'), CHIP, 'idle');
      }
    }
    syncReady();
  }

  function poll() {
    clearInterval(pollTimer);
    pollTimer = setInterval(function () {
      A.call('get_image_recognition_status').then(function (s) {
        var stop = (s.state === 'done' || s.state === 'error');
        if (stop) {
          clearInterval(pollTimer);
          clearInterval(elapsedTimer);
          elapsedTimer = null;
        }
        apply(s);
      }).catch(function () { /* 后端未就绪，忽略本次 */ });
    }, 500);
  }

  function scan() {
    var dir = el('imgDir').value.trim();
    el('imgDir').title = dir;
    if (!dir) {
      lastScan = null;
      el('imgOut').value = '';
      el('imgOut').title = '';
      setHint(HINT_IDLE, '');
      setOpenEnabled(false);
      renderFiles([], '');
      if (syncReady) syncReady();
      return Promise.resolve(null);
    }
    setHint('正在扫描影像目录…', '');
    return A.call('scan_image_directory', dir).then(function (r) {
      lastScan = r || null;
      if (!r || !r.ok) {
        el('imgOut').value = '';
        el('imgOut').title = '';
        setHint('扫描失败：' + ((r && r.error) || '未知错误'), 'err');
        setOpenEnabled(false);
        renderFiles([], '');
        if (syncReady) syncReady();
        return null;
      }
      el('imgOut').value = r.output_dir || '';
      el('imgOut').title = r.output_dir || '';
      renderFiles([], '');
      if (!r.count) {
        setHint('目录第一层没有 jpg / jpeg / png / bmp / tif 图片，也未发现可配对的轨迹数据', 'err');
        setOpenEnabled(false);
      } else if (!r.models || !r.models.yolo || !r.models.clrnet) {
        var missing = [];
        if (!r.models || !r.models.yolo) missing.push('YOLOv5 ONNX');
        if (!r.models || !r.models.clrnet) missing.push('CLRNet ONNX');
        setHint('缺少模型：' + missing.join('、') + '，请先放入 models 目录', 'err');
        setOpenEnabled(false);
      } else {
        var provs = r.providers || [];
        var dev = provs.indexOf('CUDAExecutionProvider') >= 0 ? 'CUDA'
          : (provs.indexOf('DmlExecutionProvider') >= 0 ? 'DirectML'
            : (provs.indexOf('CoreMLExecutionProvider') >= 0 ? 'CoreML' : 'CPU'));
        var kind = r.mode === 'dataset'
          ? ('数据集 · 影像 ' + r.count + ' 张 · 期次 ' + Object.keys(r.sessions || {}).length + ' 个 · 将输出 images_direct + shp')
          : ('图片 ' + r.count + ' 张');
        setHint(kind + ' · 模型就绪 · 执行设备 ' + dev +
          (r.output_exists ? ' · 输出目录已存在，执行时会确认是否清空' : ''), 'ok');
        setOpenEnabled(!!r.output_exists);
      }
      if (syncReady) syncReady();
      return r;
    }).catch(function () {
      setHint('后端未就绪', 'err');
      if (syncReady) syncReady();
      return null;
    });
  }

  function startRequest(overwrite) {
    var yc = parseFloat(el('imgYoloConf').value);
    var lc = parseFloat(el('imgLaneConf').value);
    var maxN = parseInt(el('imgMax').value, 10) || 0;
    if (!isFinite(yc) || yc < 0.05 || yc > 1) {
      U.toast('目标置信度需在 0.05–1 之间', 'err');
      el('imgYoloConf').focus();
      return Promise.resolve(null);
    }
    if (!isFinite(lc) || lc < 0.05 || lc > 1) {
      U.toast('车道线置信度需在 0.05–1 之间', 'err');
      el('imgLaneConf').focus();
      return Promise.resolve(null);
    }
    if (maxN < 0) {
      U.toast('最大图片数不能为负数', 'err');
      el('imgMax').focus();
      return Promise.resolve(null);
    }
    return A.call('start_image_recognition', el('imgDir').value.trim(),
      yc, lc, maxN, !!overwrite);
  }

  function handleStart(r) {
    starting = false;
    if (r && r.started) {
      runStartTs = Date.now();
      finished = false;
      isRunning = true;
      /* 同一目录重跑时文件名不变，强制下一轮重新建表，避免逐行替换旧状态 */
      listSig = '';
      rowCache = [];
      U.hideErrBox('imgErrBox');
      U.setChip(el('imgStateChip'), CHIP, 'run');
      el('imgRunBtn').disabled = true;
      setOpenEnabled(false);
      clearInterval(elapsedTimer);
      elapsedTimer = setInterval(function () {
        el('imgTime').textContent = U.fmtElapsed(Date.now() - runStartTs);
      }, 500);
      if (syncReady) syncReady();
      poll();
      return;
    }
    isRunning = false;
    if (r && r.error_code === 'OUTPUT_EXISTS') {
      var ok = window.confirm('输出目录已存在：\n' + (r.output_dir || '') +
        '\n\n是否清空旧结果并重新生成？');
      if (ok) {
        starting = true;
        startRequest(true).then(handleStart).catch(function (e) {
          starting = false;
          U.toast('启动失败：' + e, 'err');
          if (syncReady) syncReady();
        });
        return;
      }
      U.toast('已取消执行', 'good');
      if (syncReady) syncReady();
      return;
    }
    if (r && r.error) {
      U.showErrBox('imgErrBox', '无法开始执行', r.error);
      U.toast(r.error, 'err');
    } else {
      U.showErrBox('imgErrBox', '无法开始执行', '后端未返回启动结果');
    }
    if (syncReady) syncReady();
  }

  function run() {
    if (starting || isRunning) return;
    if (!lastScan || !lastScan.ok || !lastScan.count) {
      U.toast('请先选择有效的影像目录', 'err');
      return;
    }
    if (!lastScan.models || !lastScan.models.yolo || !lastScan.models.clrnet) {
      U.toast('模型未就绪，请先放入 models 目录', 'err');
      return;
    }
    starting = true;
    if (syncReady) syncReady();
    startRequest(false).then(handleStart).catch(function (e) {
      starting = false;
      U.showErrBox('imgErrBox', '无法开始执行', String(e));
      U.toast('启动失败：' + e, 'err');
      if (syncReady) syncReady();
    });
  }

  function init() {
    log = U.LogPanel('imgLog');

    el('imgBrowse').onclick = function () {
      A.pickDir('imgDir', '选择影像目录').then(function (p) {
        if (p) scan();
      });
    };
    el('imgOpenOutTop').onclick = function () { A.openDir(el('imgOut').value.trim()); };
    el('imgOpenOut').onclick = function () { A.openDir(el('imgOut').value.trim()); };
    el('imgRunBtn').onclick = run;

    el('imgDir').addEventListener('change', scan);
    el('imgDir').addEventListener('keydown', function (e) {
      if (e.key === 'Enter') scan();
    });

    var chips = el('tab-img').querySelectorAll('.fchip[data-img-f]');
    for (var i = 0; i < chips.length; i++) {
      (function (c) {
        c.onclick = function () {
          for (var k = 0; k < chips.length; k++) chips[k].classList.remove('is-on');
          c.classList.add('is-on');
          fileFilter = c.getAttribute('data-img-f');
          renderFiles(lastFiles, '');
        };
      })(chips[i]);
    }

    syncReady = U.bindReady('imgRunBtn', ['imgDir'], function () {
      return !!(lastScan && lastScan.ok && lastScan.count > 0 &&
        lastScan.models && lastScan.models.yolo && lastScan.models.clrnet &&
        !starting && !isRunning);
    });

    renderFiles([], '');
    U.setChip(el('imgStateChip'), CHIP, 'idle');
    setOpenEnabled(false);
    setHint(HINT_IDLE, '');
    syncReady();
  }

  AVT.pages = AVT.pages || {};
  AVT.pages.img = {
    init: init,
    demoApply: function () {
      A.call('get_image_recognition_status').then(apply).catch(function () { /* noop */ });
    }
  };
})(window.AVT = window.AVT || {});
