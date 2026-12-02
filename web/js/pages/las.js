/* ============================================================
   pages/las.js — 激光点云提取（独立 LAS2SHPRunner 引擎）
   递归扫描 LAS/LAZ、参数配置、JSON 进度、文件队列、中止与成果展示
   ============================================================ */
(function (AVT) {
  'use strict';
  var U = AVT.ui, A = AVT.api, el = U.el;
  var EMPTY_ICON = '<path d="M12 3v18M5 6l14 12M19 6L5 18"/>';
  var log = null, syncReady = null, pollTimer = null;
  var lastScan = { dir: '', total: -1 }, lastResult = null;
  var lastFiles = [], lastFilesKey = '', fileFilter = 'all';
  var finished = false, starting = false, lastElapsed = 0;

  function fmtSize(bytes) {
    var n = Number(bytes || 0);
    if (n >= 1073741824) return (n / 1073741824).toFixed(2) + ' GiB';
    if (n >= 1048576) return (n / 1048576).toFixed(1) + ' MiB';
    return (n / 1024).toFixed(1) + ' KiB';
  }

  function statHtml(k, v) {
    return '<div class="stat"><div class="stat__k">' + U.esc(k) + '</div>' +
      '<div class="stat__v"><span class="u-num">' + U.esc(v) + '</span></div></div>';
  }

  function showEmpty(text) {
    el('lasResult').innerHTML = U.emptyHtml(EMPTY_ICON, text || '尚未运行');
  }

  function showResult(r) {
    lastResult = r || null;
    if (!r) { showEmpty(); return; }
    var status = r.status === 'success' ? '完成' : (r.failed_sources ? '部分完成' : '完成');
    var html = '<div class="stat4">' +
      statHtml('车道线（条）', r.feature_count || 0) +
      statHtml('地面箭头（个）', r.arrow_count || 0) +
      statHtml('斑马线（处）', r.crosswalk_count || 0) +
      statHtml('成功文件', (r.successful_sources || 0) + ' / ' + (r.total_sources || 0)) +
      statHtml('状态', status) +
      statHtml('耗时（秒）', Number(r.elapsed_s || 0).toFixed(1)) + '</div>';
    html += '<p class="hint">坐标系：' + U.esc(r.output_crs || '未知') +
      ' · 坐标来源：' + (r.crs_source === 'fallback' ? '兜底 EPSG' : '点云文件') +
      ' · 警告 ' + (r.warnings || 0) + ' 条</p>';
    el('lasResult').innerHTML = html;
    U.setPath('lasResPath', r.output_dir || '');
  }

  function renderFiles(files) {
    var key = fileFilter + '|' + files.map(function (f) {
      return f.name + ':' + f.status + ':' + (f.curve_count || 0) + ':' +
        (f.arrow_count || 0) + ':' + (f.crosswalk_count || 0) + ':' +
        (f.error || '') + ':' + (f.from_cache ? 1 : 0);
    }).join('|');
    if (key === lastFilesKey) return;
    lastFilesKey = key;
    var shown = files.filter(function (f) {
      return fileFilter === 'all' || f.status === fileFilter;
    });
    var html = '';
    shown.forEach(function (f) {
      var status = f.status || 'pending', ic, tag;
      if (status === 'done') {
        ic = U.ICON.done; tag = '<span class="ftag ftag--done">完成</span>';
      } else if (status === 'failed') {
        ic = U.ICON.failed; tag = '<span class="ftag ftag--failed">失败</span>';
      } else if (status === 'running') {
        ic = '<span class="spinner"></span>'; tag = '<span class="ftag ftag--running">处理中</span>';
      } else {
        ic = U.ICON.pending; tag = '<span class="ftag ftag--pending">等待</span>';
      }
      var meta = status === 'done' ? '<span class="catchips"><span class="catchip">候选线 ' +
        (f.curve_count || 0) + ' · 箭头 ' + (f.arrow_count || 0) +
        ' · 斑马线 ' + (f.crosswalk_count || 0) +
        (f.from_cache ? ' · 缓存' : '') + '</span></span>' : '';
      var title = (f.path || f.name || '') + (f.error ? '\n' + f.error : '');
      html += '<div class="frow' + (status === 'running' ? ' is-current' : '') + '" title="' + U.esc(title) + '">' +
        '<span class="fic fic--' + status + '">' + ic + '</span>' +
        '<span class="fname"><span class="fname__file">' + U.esc(f.name || f.path || '') + '</span></span>' +
        meta + tag + '</div>';
    });
    el('lasFileList').innerHTML = html || '<div class="frow frow--ph">' +
      (files.length ? '该筛选下暂无文件' : '暂无文件') + '</div>';
  }

  function syncSteps() {
    var n = 0;
    if (U.isFilled('lasDir')) n = 1;
    if (n === 1 && lastScan.total > 0) n = 2;
    if (finished) n = 3;
    U.setSteps(el('tab-las').querySelector('.steps'), n);
  }

  function apply(s) {
    var files = s.files || [], total = s.total || 0, prog = s.progress || 0;
    var okN = files.filter(function (f) { return f.status === 'done'; }).length;
    var badN = files.filter(function (f) { return f.status === 'failed'; }).length;
    var pctv = total ? Math.min(100, Math.round(prog / total * 100)) : 0;
    el('lasPct').innerHTML = pctv + '<span class="pct__u">%</span>';
    el('lasPct').classList.toggle('is-full', total > 0 && pctv >= 100);
    el('lasPctSub').textContent = prog + ' / ' + total;
    el('lasBar').style.width = pctv + '%';
    el('lasCurFile').textContent = s.current || '';
    el('lasCurFile').title = s.current || '';
    el('lasTotal').textContent = total;
    el('lasOk').textContent = okN;
    el('lasBad').textContent = badN;
    el('lasBadTile').classList.toggle('is-zero', badN === 0);
    el('lasFileCount').textContent = total ? (okN + badN) + ' / ' + total : '';
    if (s.elapsed_ms > 0) lastElapsed = s.elapsed_ms;
    el('lasTime').textContent = U.fmtElapsed(lastElapsed);
    log.push(s.logs, s.log_seq);
    lastFiles = files;
    renderFiles(files);

    if (s.state === 'running') {
      finished = false;
      el('lasRunBtn').disabled = true;
      el('lasCancelBtn').hidden = false;
      el('lasCancelBtn').disabled = /^正在中止/.test(s.current || '');
    } else {
      el('lasCancelBtn').hidden = true;
      el('lasCancelBtn').disabled = false;
      if (syncReady) syncReady();
    }
    if (s.state === 'done') {
      finished = true;
      showResult(s.result);
    } else if (s.state === 'error') {
      finished = false;
      lastResult = null;
      U.setPath('lasResPath', '');
      el('lasResult').innerHTML = '<p class="hint hint--err">' +
        U.esc(s.error || '点云提取失败').replace(/\n/g, '<br>') + '</p>';
    } else if (s.state === 'cancelled') {
      finished = false;
      lastResult = null;
      U.setPath('lasResPath', '');
      showEmpty('任务已中止，可调整参数后重新提取');
    } else if (s.state === 'running') {
      U.setPath('lasResPath', '');
      showEmpty('正在提取，完成后显示车道线统计与坐标系');
    }
    syncSteps();
  }

  function poll() {
    clearInterval(pollTimer);
    pollTimer = setInterval(function () {
      A.call('get_las_status').then(function (s) {
        var stop = s.state === 'done' || s.state === 'error' || s.state === 'cancelled';
        if (stop) clearInterval(pollTimer);
        apply(s);
        if (stop) {
          if (s.state === 'done') U.toast('激光点云提取完成', 'good');
          else if (s.state === 'cancelled') U.toast('点云任务已中止', 'good');
          else U.toast('激光点云提取失败', 'err');
        }
      }).catch(function () { /* 后端暂未就绪时保留当前界面 */ });
    }, 500);
  }

  function scanDir(force) {
    var dir = el('lasDir').value.trim();
    if (!dir) {
      lastScan = { dir: '', total: -1 };
      el('lasOut').value = '';
      U.setHint(el('lasScanInfo'), '请选择包含 LAS/LAZ 文件的目录');
      if (syncReady) syncReady();
      syncSteps();
      return Promise.resolve(null);
    }
    if (!force && lastScan.dir === dir && lastScan.total >= 0) return Promise.resolve(lastScan);
    U.setHint(el('lasScanInfo'), '正在递归扫描 LAS/LAZ 文件…');
    return A.call('scan_las_directory', dir).then(function (r) {
      lastScan = r || { dir: dir, total: 0, error: '扫描失败' };
      lastScan.dir = dir;
      el('lasOut').value = r.output_dir || '';
      if (r.error) {
        U.setHint(el('lasScanInfo'), '扫描失败：' + r.error, 'err');
      } else if (!r.total) {
        U.setHint(el('lasScanInfo'), '目录及其子目录中未找到 LAS/LAZ 文件', 'err');
      } else {
        U.setHint(el('lasScanInfo'), '发现 ' + r.total + ' 个点云文件 · ' +
          fmtSize(r.size_bytes) + ' · 成果自动写入同级目录', 'ok');
      }
      if (syncReady) syncReady();
      syncSteps();
      return lastScan;
    }).catch(function (e) {
      lastScan = { dir: dir, total: 0, error: String(e) };
      U.setHint(el('lasScanInfo'), '扫描失败：' + e, 'err');
      if (syncReady) syncReady();
      return lastScan;
    });
  }

  function run() {
    if (starting) return;
    starting = true;
    var btn = el('lasRunBtn'), label = btn.innerHTML;
    btn.disabled = true;
    btn.setAttribute('aria-busy', 'true');
    btn.textContent = '正在启动…';
    scanDir(true).then(function (scan) {
      if (!scan || !scan.total) {
        U.toast((scan && scan.error) || '请先选择包含 LAS/LAZ 文件的目录', 'err');
        return null;
      }
      return A.call('start_las', el('lasDir').value.trim(),
        parseInt(el('lasWorkers').value, 10), parseInt(el('lasRefineWorkers').value, 10),
        parseFloat(el('lasMemory').value), el('lasResume').checked,
        parseInt(el('lasEpsg').value, 10), parseFloat(el('lasVertex').value),
        parseFloat(el('lasGap').value));
    }).then(function (r) {
      if (r === null) return;
      if (!r || !r.started) {
        U.toast((r && r.error) || '点云任务启动失败', 'err');
        showEmpty((r && r.error) || '点云任务启动失败');
        return;
      }
      lastResult = null;
      lastElapsed = 0;
      lastFilesKey = '';
      log.clear();
      el('lasOut').value = r.output_dir || el('lasOut').value;
      el('lasRunBtn').disabled = true;
      el('lasCancelBtn').hidden = false;
      showEmpty('正在启动点云引擎…');
      poll();
    }).catch(function (e) {
      U.toast('点云任务启动失败：' + e, 'err');
    }).then(function () {
      starting = false;
      btn.innerHTML = label;
      btn.removeAttribute('aria-busy');
      if (syncReady && (!lastScan || lastScan.total > 0)) syncReady();
      if (el('lasCancelBtn').hidden === false) btn.disabled = true;
    });
  }

  function cancel() {
    el('lasCancelBtn').disabled = true;
    A.call('cancel_las').then(function (r) {
      if (!r || !r.ok) {
        el('lasCancelBtn').disabled = false;
        U.toast((r && r.error) || '中止失败', 'err');
      }
    }).catch(function (e) {
      el('lasCancelBtn').disabled = false;
      U.toast('中止失败：' + e, 'err');
    });
  }

  function init() {
    log = U.LogPanel('lasLog');
    el('browseLasDir').onclick = function () {
      A.pickDir('lasDir', '选择 LAS/LAZ 点云目录').then(function (p) { if (p) scanDir(true); });
    };
    el('lasDir').addEventListener('change', function () { scanDir(true); });
    el('lasDir').addEventListener('keydown', function (e) { if (e.key === 'Enter') scanDir(true); });
    el('lasRunBtn').onclick = run;
    el('lasCancelBtn').onclick = cancel;
    el('lasOpenOut').onclick = function () {
      A.openDir((lastResult && lastResult.output_dir) || el('lasOut').value.trim());
    };
    syncReady = U.bindReady('lasRunBtn', ['lasDir'], function () { return lastScan.total !== 0; });
    var chips = el('tab-las').querySelectorAll('[data-las-f]');
    for (var i = 0; i < chips.length; i++) {
      (function (chip) {
        chip.onclick = function () {
          for (var k = 0; k < chips.length; k++) chips[k].classList.remove('is-on');
          chip.classList.add('is-on');
          fileFilter = chip.getAttribute('data-las-f');
          lastFilesKey = '';
          renderFiles(lastFiles);
        };
      })(chips[i]);
    }
    renderFiles([]);
    syncSteps();
    A.call('las_engine_status').then(function (r) {
      if (r && r.available) U.setHint(el('lasEngineInfo'), '内置 LAS2SHP 引擎 v' + (r.version || '') + ' 已就绪', 'ok');
      else U.setHint(el('lasEngineInfo'), (r && r.error) || '点云引擎不可用', 'err');
    }).catch(function (e) { U.setHint(el('lasEngineInfo'), '点云引擎检查失败：' + e, 'err'); });
    A.call('get_las_status').then(function (s) {
      if (s.state === 'running') poll();
      if (s.state !== 'idle') apply(s);
    }).catch(function () { /* noop */ });
  }

  AVT.pages = AVT.pages || {};
  AVT.pages.las = {
    init: init,
    demoApply: function () { A.call('get_las_status').then(apply).catch(function () { /* noop */ }); }
  };
})(window.AVT = window.AVT || {});
