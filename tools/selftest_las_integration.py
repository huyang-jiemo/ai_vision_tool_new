"""激光点云工作台整合自检。

默认运行快速接口/进程生命周期测试；设置 AVT_LAS_TEST_INPUT 后，额外用真实
LAS2SHPRunner 完成一次合成 LAS → SHP 验证。
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from api import Api, _begin_run  # noqa: E402


class LasIntegrationTest(unittest.TestCase):
    def setUp(self):
        self.api = Api()
        self.tmp_obj = tempfile.TemporaryDirectory(
            prefix="las_integration_", dir=ROOT / "build")
        self.tmp = Path(self.tmp_obj.name)

    def tearDown(self):
        self.api.shutdown()
        self.tmp_obj.cleanup()

    def _source(self, name="sample_las"):
        source = self.tmp / name
        source.mkdir()
        (source / "road.las").write_bytes(b"test")
        return source

    def test_01_output_directory_naming(self):
        self.assertTrue(self.api._las_output_dir(self.tmp / "road_las").endswith("road_shp"))
        self.assertTrue(self.api._las_output_dir(self.tmp / "ROAD_LAS").endswith("ROAD_shp"))
        self.assertTrue(self.api._las_output_dir(self.tmp / "road").endswith("road_shp"))

    def test_02_recursive_scan(self):
        source = self._source("nested_las")
        (source / "sub").mkdir()
        (source / "sub" / "b.LAZ").write_bytes(b"456")
        (source / "ignore.txt").write_text("x", encoding="utf-8")
        result = self.api.scan_las_directory(str(source))
        self.assertTrue(result["ok"])
        self.assertEqual(result["total"], 2)
        self.assertEqual(result["size_bytes"], 7)
        self.assertEqual([f["name"] for f in result["files"]], ["road.las", os.path.join("sub", "b.LAZ")])
        self.assertTrue(result["output_dir"].endswith("nested_shp"))

    def test_03_missing_and_empty_directory(self):
        missing = self.api.scan_las_directory(str(self.tmp / "missing"))
        self.assertFalse(missing["ok"])
        empty = self.tmp / "empty"
        empty.mkdir()
        result = self.api.scan_las_directory(str(empty))
        self.assertTrue(result["ok"])
        self.assertEqual(result["total"], 0)
        started = self.api.start_las(str(empty))
        self.assertFalse(started["started"])
        self.assertEqual(started["error_code"], "INPUT_EMPTY")

    def test_04_real_engine_default_config(self):
        status = self.api.las_engine_status()
        self.assertTrue(status["available"], status.get("error"))
        self.assertEqual(status["version"], "1.2.1")
        self.assertEqual(status["config"]["runtime"]["workers"], 4)

    def test_05_missing_engine_is_reported(self):
        source = self._source()
        with mock.patch.object(Api, "_las_runner_path", return_value=str(self.tmp / "none.exe")):
            result = self.api.start_las(str(source))
        self.assertFalse(result["started"])
        self.assertEqual(result["error_code"], "ENGINE_NOT_FOUND")

    def test_06_invalid_parameters_are_rejected(self):
        source = self._source()
        result = self.api.start_las(str(source), workers=0)
        self.assertFalse(result["started"])
        self.assertEqual(result["error_code"], "PARAM_INVALID")
        result = self.api.start_las(str(source), vertex_interval_m=0)
        self.assertFalse(result["started"])

    def test_07_json_progress_mapping(self):
        st = self.api.las_state
        self.assertTrue(_begin_run(st))
        logs = []
        wlog = logs.append
        one = str(self.tmp / "one.las")
        two = str(self.tmp / "two.las")
        self.api._apply_las_event({"type": "progress", "event": "sources_discovered",
            "total": 2, "sources": [{"name": "one.las", "path": one},
                                    {"name": "two.las", "path": two}]}, wlog)
        self.api._apply_las_event({"type": "progress", "event": "run_started",
            "total": 2, "workers": 2, "output_crs": "EPSG:32649",
            "output_epsg": 32649, "crs_source": "input", "sources": [
                {"name": "one.las", "path": one, "points": 10, "bytes": 100},
                {"name": "two.las", "path": two, "points": 20, "bytes": 200}]}, wlog)
        self.api._apply_las_event({"type": "progress", "event": "source_started",
            "name": "one.las", "path": one, "index": 1, "total": 2}, wlog)
        self.assertEqual(st.files[0]["status"], "running")
        self.api._apply_las_event({"type": "progress", "event": "source_completed",
            "name": "one.las", "path": one, "completed": 1, "total": 2,
            "curve_count": 3, "arrow_count": 2, "crosswalk_count": 1, "elapsed_s": 1.2, "from_cache": False}, wlog)
        self.api._apply_las_event({"type": "progress", "event": "source_failed",
            "name": "two.las", "path": two, "stage": "extraction", "error": "bad"}, wlog)
        action = self.api._apply_las_event({"type": "progress", "event": "run_completed",
            "output_dir": str(self.tmp / "out"), "status": "partial", "feature_count": 3,
            "arrow_count": 2, "crosswalk_count": 1, "warnings": 1, "failed_sources": 1, "total_sources": 2,
            "successful_sources": 1, "elapsed_s": 2.5, "output_epsg": 32649,
            "output_crs": "EPSG:32649", "crs_source": "input"}, wlog)
        self.assertEqual(action[0], "completed")
        self.assertEqual(st.progress, 2)
        self.assertEqual(st.files[0]["curve_count"], 3)
        self.assertEqual(st.files[0]["arrow_count"], 2)
        self.assertEqual(st.files[0]["crosswalk_count"], 1)
        self.assertEqual(st.files[1]["status"], "failed")
        self.assertEqual(st.result["feature_count"], 3)
        self.assertEqual(st.result["arrow_count"], 2)
        self.assertEqual(st.result["crosswalk_count"], 1)
        self.assertEqual(st.crs_info["output_epsg"], 32649)
        payload = self.api.get_las_status()
        self.assertEqual(len(payload["files"]), 2)
        self.assertEqual(payload["elapsed_ms"], 2500)

    def _wait_terminal(self, expected):
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            state = self.api.get_las_status()["state"]
            if state == expected:
                return
            time.sleep(0.05)
        self.fail(f"状态未变为 {expected}: {self.api.get_las_status()}")

    def test_08_cancel_terminates_process_and_config(self):
        source = self._source("fake_las")
        runner = self.tmp / "fake_runner.py"
        runner.write_text(
            "import json,time\n"
            "print(json.dumps({'type':'runner_started','pid':123}),flush=True)\n"
            "for _ in range(600): time.sleep(0.1)\n", encoding="utf-8")
        real_popen = subprocess.Popen

        def popen(args, **kwargs):
            return real_popen([sys.executable] + list(args), **kwargs)

        with mock.patch.object(Api, "_las_runner_path", return_value=str(runner)), \
                mock.patch("api.subprocess.Popen", side_effect=popen), \
                mock.patch.object(Api, "_terminate_las_process",
                    side_effect=lambda p: (p.terminate(), p.wait(timeout=5))):
            result = self.api.start_las(str(source), observed_gap_max_m=6.5)
            self.assertTrue(result["started"], result)
            config_path = self.api._las_config_path
            task_config = json.loads(Path(config_path).read_text(encoding="utf-8"))
            self.assertEqual(task_config["fusion"]["observed_gap_max_m"], 6.5)
            self.assertEqual(task_config["fusion"]["forced_gap_max_m"], 0.0)
            deadline = time.monotonic() + 10
            while self.api._las_process is None and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertTrue(self.api.cancel_las()["ok"])
            self._wait_terminal("cancelled")
            deadline = time.monotonic() + 5
            while ((self.api._las_process is not None or Path(config_path).exists())
                    and time.monotonic() < deadline):
                time.sleep(0.05)
            self.assertIsNone(self.api._las_process)
            self.assertFalse(Path(config_path).exists())

    def test_09_shutdown_terminates_process(self):
        source = self._source("fake_las")
        runner = self.tmp / "fake_runner.py"
        runner.write_text("import time\nfor _ in range(600): time.sleep(0.1)\n", encoding="utf-8")
        real_popen = subprocess.Popen

        def popen(args, **kwargs):
            return real_popen([sys.executable] + list(args), **kwargs)

        with mock.patch.object(Api, "_las_runner_path", return_value=str(runner)), \
                mock.patch("api.subprocess.Popen", side_effect=popen), \
                mock.patch.object(Api, "_terminate_las_process",
                    side_effect=lambda p: (p.terminate(), p.wait(timeout=5))):
            result = self.api.start_las(str(source))
            self.assertTrue(result["started"], result)
            deadline = time.monotonic() + 10
            while self.api._las_process is None and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertTrue(self.api.shutdown()["ok"])
            self._wait_terminal("cancelled")
            self.assertIsNone(self.api._las_process)

    def test_10_real_synthetic_las_to_shp(self):
        source = os.environ.get("AVT_LAS_TEST_INPUT", "")
        if not source:
            self.skipTest("未设置 AVT_LAS_TEST_INPUT")
        result = self.api.start_las(source, workers=1, refinement_workers=1,
                                    memory_limit_gib=2, resume=False)
        self.assertTrue(result["started"], result)
        deadline = time.monotonic() + 300
        last = None
        while time.monotonic() < deadline:
            status = self.api.get_las_status()
            marker = (status["state"], status["progress"], status["current"], status["log_seq"])
            if marker != last:
                print(f"LAS_REAL: state={status['state']} {status['progress']}/{status['total']} "
                      f"current={status['current']}", flush=True)
                last = marker
            if status["state"] in ("done", "error", "cancelled"):
                break
            time.sleep(0.5)
        self.assertEqual(status["state"], "done", status.get("error"))
        output = Path(status["result"]["output_dir"])
        expected = ["Lane.shp", "Lane.shx", "Lane.dbf", "Lane.prj", "Lane.cpg",
                    "Lane.qml", "Arrow.shp", "Arrow.shx", "Arrow.dbf", "Arrow.prj",
                    "Arrow.cpg", "Arrow.qml", "Crosswalk.shp", "Crosswalk.shx",
                    "Crosswalk.dbf", "Crosswalk.prj", "Crosswalk.cpg", "Crosswalk.qml",
                    "manifest.json"]
        missing = [name for name in expected if not (output / name).is_file()]
        self.assertFalse(missing, f"成果缺少 {missing}; output={output}")
        manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest.get("tool"), "lane-extractor")
        self.assertEqual(status["result"]["successful_sources"], 1)
        self.assertEqual(status["result"]["output_crs"], "EPSG:32649")
        # 合成数据只验证完整链路，不把要素条数当作业务精度指标。
        self.assertGreaterEqual(status["result"]["feature_count"], 0)
        self.assertGreaterEqual(status["result"]["arrow_count"], 0)
        self.assertGreaterEqual(status["result"]["crosswalk_count"], 0)
        self.assertEqual(manifest["arrow_count"], status["result"]["arrow_count"])
        self.assertEqual(manifest["crosswalk_count"], status["result"]["crosswalk_count"])
        print("LAS_REAL_OUTPUT:", output)
        print("LAS_REAL_FEATURES:", status["result"]["feature_count"])
        print("LAS_REAL_ARROWS:", status["result"]["arrow_count"])
        print("LAS_REAL_CROSSWALKS:", status["result"]["crosswalk_count"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
