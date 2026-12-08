"""Tests for server.py that need no GPU.

    python3 -m unittest discover -s tests -v

The harness in execute() is exercised with a small stand-in for torch (below),
so these check the server's own logic: the contract, error reporting, the
roofline arithmetic and the HTTP layer. They say nothing about real kernels.
"""
import http.client
import json
import os
import sys
import tempfile
import threading
import time
import types
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ----------------------------------------------------------- stand-in torch

class FakeTensor:
    def __init__(self, values):
        self.values = [float(v) for v in values]

    def float(self):
        return self

    def __sub__(self, other):
        return FakeTensor(a - b for a, b in zip(self.values, other.values))

    def abs(self):
        return FakeTensor(abs(v) for v in self.values)

    def max(self):
        return FakeTensor([max(self.values)])

    def item(self):
        return self.values[0]


class FakeOOM(RuntimeError):
    pass


class FakeEvent:
    def __init__(self, enable_timing=False):
        self.t = 0.0

    def record(self):
        self.t = time.perf_counter()

    def elapsed_time(self, other):
        return max((other.t - self.t) * 1000.0, 1e-6)      # milliseconds


def make_fake_torch(gpu_name="Stub GeForce RTX 3080"):
    torch = types.ModuleType("torch")
    torch.__version__ = "0.0-stub"
    torch.version = types.SimpleNamespace(cuda="0.0")
    torch.tensor = FakeTensor
    torch.allclose = lambda a, b, atol=0.0, rtol=0.0: all(
        abs(x - y) <= atol + rtol * abs(y) for x, y in zip(a.values, b.values))
    props = types.SimpleNamespace(name=gpu_name, major=8, minor=6, multi_processor_count=68,
                                  total_memory=10 * 1024 ** 3, L2_cache_size=5 * 1024 ** 2)
    torch.cuda = types.SimpleNamespace(
        is_available=lambda: True,
        synchronize=lambda: None,
        empty_cache=lambda: None,
        get_device_properties=lambda i: props,
        get_device_name=lambda i: gpu_name,
        Event=FakeEvent,
        OutOfMemoryError=FakeOOM,
    )
    return torch


KERNEL = """
import torch

def make_inputs():
    return {"x": torch.tensor([1.0, 2.0, 3.0])}

def run(x):
    print("hello from run")
    return x

def reference(x):
    return torch.tensor(%s)

def bytes_moved(x):
    return %d

def flops(x):
    return %d
"""


class WithFakeTorch(unittest.TestCase):
    def setUp(self):
        self._saved = {name: sys.modules.get(name) for name in ("torch", "triton")}
        sys.modules["torch"] = make_fake_torch()
        sys.modules.pop("triton", None)
        import server
        self.server = server

    def tearDown(self):
        for name, mod in self._saved.items():
            if mod is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = mod


# ------------------------------------------------------------------ harness

class ExecuteTests(WithFakeTorch):
    def run_kernel(self, code, warmup=2, iters=5):
        return self.server.execute(code, warmup, iters)

    def test_missing_functions_are_reported_with_the_contract(self):
        r = self.run_kernel("x = 1")
        self.assertFalse(r["ok"])
        self.assertEqual(r["phase"], "contract")
        self.assertIn("make_inputs, run", r["error"])

    def test_syntax_error_is_a_compile_failure(self):
        r = self.run_kernel("def broken(:\n  pass")
        self.assertFalse(r["ok"])
        self.assertEqual(r["phase"], "compile")
        self.assertIn("SyntaxError", r["error"])

    def test_make_inputs_must_return_a_dict(self):
        r = self.run_kernel("def make_inputs():\n    return [1]\ndef run():\n    return 1")
        self.assertFalse(r["ok"])
        self.assertEqual(r["phase"], "make_inputs")

    def test_an_exception_in_run_names_the_phase_and_keeps_the_traceback(self):
        r = self.run_kernel("def make_inputs():\n    return {}\ndef run():\n    raise ValueError('boom')")
        self.assertFalse(r["ok"])
        self.assertEqual(r["phase"], "first run")
        self.assertIn("ValueError: boom", r["error"])
        self.assertIn("Traceback", r["traceback"])

    def test_out_of_memory_gets_a_plain_explanation(self):
        code = ("import torch\ndef make_inputs():\n    return {}\n"
                "def run():\n    raise torch.cuda.OutOfMemoryError('CUDA out of memory')")
        r = self.run_kernel(code)
        self.assertFalse(r["ok"])
        self.assertIn("out of memory", r["error"])
        self.assertIn("Shrink make_inputs()", r["error"])

    def test_a_correct_kernel_is_timed_and_its_output_captured(self):
        r = self.run_kernel(KERNEL % ("[1.0, 2.0, 3.0]", 0, 0), warmup=3, iters=7)
        self.assertTrue(r["ok"], r)
        self.assertTrue(r["correct"])
        self.assertEqual(r["iters"], 7)
        self.assertGreater(r["ms"], 0)
        self.assertLessEqual(r["ms_min"], r["ms"])
        self.assertLessEqual(r["ms"], r["ms_max"])
        # one first run, three warmups and seven timed runs
        self.assertEqual(r["stdout"].count("hello from run"), 11)
        self.assertNotIn("verdict", r)

    def test_a_wrong_answer_is_flagged_with_the_largest_difference(self):
        r = self.run_kernel(KERNEL % ("[1.0, 2.0, 4.5]", 0, 0))
        self.assertTrue(r["ok"])
        self.assertFalse(r["correct"])
        self.assertAlmostEqual(r["max_diff"], 1.5)

    def test_run_must_return_a_tensor_when_there_is_a_reference(self):
        code = ("import torch\ndef make_inputs():\n    return {}\ndef run():\n    return (1, 2)\n"
                "def reference():\n    return torch.tensor([1.0])")
        r = self.run_kernel(code)
        self.assertFalse(r["ok"])
        self.assertEqual(r["phase"], "reference")
        self.assertIn("single tensor", r["error"])

    def test_roofline_position_below_the_ridge_is_memory_bound(self):
        # 3080 peaks: 59.5e12 FLOP/s over 760.3e9 B/s puts the ridge near 78 FLOP/byte.
        r = self.run_kernel(KERNEL % ("[1.0, 2.0, 3.0]", 1_000_000, 2_000_000))
        self.assertAlmostEqual(r["ai"], 2.0)
        self.assertAlmostEqual(r["ridge"], 59.5e12 / 760.3e9)
        self.assertEqual(r["verdict"], "memory")
        secs = r["ms"] / 1000.0
        self.assertAlmostEqual(r["bandwidth_gbs"], 1_000_000 / secs / 1e9)
        self.assertAlmostEqual(r["pct_bw"], 1_000_000 / secs / 760.3e9 * 100)
        self.assertAlmostEqual(r["tflops"], 2_000_000 / secs / 1e12)

    def test_roofline_position_above_the_ridge_is_compute_bound(self):
        r = self.run_kernel(KERNEL % ("[1.0, 2.0, 3.0]", 1_000, 500_000))
        self.assertAlmostEqual(r["ai"], 500.0)
        self.assertEqual(r["verdict"], "compute")

    def test_bytes_without_flops_still_counts_as_memory_bound(self):
        r = self.run_kernel(KERNEL % ("[1.0, 2.0, 3.0]", 4096, 0))
        self.assertEqual(r["verdict"], "memory")
        self.assertNotIn("ai", r)


class DeviceTests(WithFakeTorch):
    def test_device_info_reads_the_card_and_finds_its_peaks(self):
        info = self.server.device_info()
        self.assertTrue(info["ok"])
        self.assertEqual(info["arch"], "sm_86")
        self.assertEqual(info["vram_gb"], 10.0)
        self.assertEqual(info["peaks"], self.server.PEAKS["3080"])
        self.assertIsNone(info["triton"])
        have = {f["name"]: f["have"] for f in info["features"]}
        self.assertTrue(have["bf16 tensor cores"])
        self.assertFalse(have["FP8 tensor cores"])

    def test_the_longer_card_name_wins(self):
        self.assertEqual(self.server.peaks_for("NVIDIA GeForce RTX 3080 Ti"), self.server.PEAKS["3080 Ti"])
        self.assertEqual(self.server.peaks_for("NVIDIA GeForce RTX 3080"), self.server.PEAKS["3080"])
        self.assertIsNone(self.server.peaks_for("Some Other Card"))

    def test_an_unknown_card_still_runs_but_gets_no_verdict(self):
        sys.modules["torch"] = make_fake_torch("Mystery Accelerator 9000")
        r = self.server.execute(KERNEL % ("[1.0, 2.0, 3.0]", 1000, 2000), 0, 3)
        self.assertTrue(r["ok"])
        self.assertAlmostEqual(r["ai"], 2.0)
        self.assertNotIn("verdict", r)
        self.assertNotIn("pct_bw", r)


# --------------------------------------------------------------------- HTTP

class HttpTests(WithFakeTorch):
    def setUp(self):
        super().setUp()
        self.tmp = tempfile.TemporaryDirectory()
        self._progress = self.server.PROGRESS_FILE
        self.server.PROGRESS_FILE = os.path.join(self.tmp.name, "progress.json")
        self.httpd = self.server.make_server(0)
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.server.PROGRESS_FILE = self._progress
        self.tmp.cleanup()
        super().tearDown()

    def request(self, method, path, body=None, headers=None, raw=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        h = {"Content-Type": "application/json"} if method == "POST" else {}
        h.update(headers or {})
        data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
        conn.request(method, path, body=data, headers=h)
        resp = conn.getresponse()
        text = resp.read().decode()
        conn.close()
        try:
            return resp.status, json.loads(text), resp
        except ValueError:
            return resp.status, text, resp

    def test_serves_the_page_and_the_curriculum(self):
        status, text, resp = self.request("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn("text/html", resp.getheader("Content-Type"))
        self.assertIn("Kernel Lab", text)
        status, text, _ = self.request("GET", "/curriculum.js")
        self.assertEqual(status, 200)
        self.assertEqual(self.request("GET", "/server.py")[0], 404)
        self.assertEqual(self.request("GET", "/../server.py")[0], 404)

    def test_sends_no_cors_headers(self):
        _, _, resp = self.request("GET", "/api/device")
        self.assertIsNone(resp.getheader("Access-Control-Allow-Origin"))

    def test_refuses_a_foreign_host_header(self):
        status, body, _ = self.request("GET", "/api/device", headers={"Host": "evil.example:%d" % self.port})
        self.assertEqual(status, 403)
        self.assertFalse(body["ok"])
        status, _, _ = self.request("POST", "/api/run", {"code": "x=1"}, headers={"Host": "evil.example"})
        self.assertEqual(status, 403)

    def test_refuses_a_foreign_origin_but_accepts_its_own(self):
        code = {"code": "def make_inputs():\n    return {}\ndef run():\n    return 1", "warmup": 0, "iters": 1}
        status, _, _ = self.request("POST", "/api/run", code, headers={"Origin": "https://evil.example"})
        self.assertEqual(status, 403)
        own = "http://127.0.0.1:%d" % self.port
        status, body, _ = self.request("POST", "/api/run", code, headers={"Origin": own})
        self.assertEqual(status, 200)
        self.assertTrue(body["ok"], body)
        status, _, _ = self.request("GET", "/api/device", headers={"Host": "localhost:%d" % self.port})
        self.assertEqual(status, 200)

    def test_posts_must_be_json(self):
        status, _, _ = self.request("POST", "/api/run", raw=b"code=x", headers={"Content-Type": "application/x-www-form-urlencoded"})
        self.assertEqual(status, 415)
        status, _, _ = self.request("POST", "/api/progress", raw=b'{"done":[]}', headers={"Content-Type": "text/plain"})
        self.assertEqual(status, 415)
        self.assertEqual(self.request("POST", "/api/run", raw=b"{not json")[0], 400)
        self.assertEqual(self.request("POST", "/api/run", raw=b"[1, 2]")[0], 400)
        self.assertEqual(self.request("POST", "/api/nope", {})[0], 404)

    def test_rejects_an_oversized_body(self):
        status, body, _ = self.request("POST", "/api/run", {"code": "#" * (self.server.MAX_BODY + 10)})
        self.assertEqual(status, 413)
        self.assertFalse(body["ok"])

    def test_run_validates_its_arguments(self):
        status, body, _ = self.request("POST", "/api/run", {"code": "   "})
        self.assertEqual(status, 200)
        self.assertEqual(body["error"], "No code submitted.")
        status, _, _ = self.request("POST", "/api/run", {"code": "x = 1", "warmup": "lots"})
        self.assertEqual(status, 400)
        status, body, _ = self.request("POST", "/api/run", {"code": "x = 1", "iters": 10 ** 9})
        self.assertEqual(body["phase"], "contract")

    def test_run_returns_a_measurement(self):
        status, body, _ = self.request("POST", "/api/run", {"code": KERNEL % ("[1.0, 2.0, 3.0]", 1000, 2000), "warmup": 1, "iters": 3})
        self.assertEqual(status, 200)
        self.assertTrue(body["ok"], body)
        self.assertTrue(body["correct"])
        self.assertEqual(body["verdict"], "memory")

    def test_progress_round_trips_through_the_file(self):
        self.assertEqual(self.request("GET", "/api/progress")[1], {"ok": True, "done": []})
        status, body, _ = self.request("POST", "/api/progress", {"done": ["0.1", "1.2"]})
        self.assertEqual(body, {"ok": True, "done": ["0.1", "1.2"]})
        self.assertEqual(self.request("GET", "/api/progress")[1]["done"], ["0.1", "1.2"])
        with open(self.server.PROGRESS_FILE) as f:
            self.assertEqual(json.load(f), {"done": ["0.1", "1.2"]})
        self.assertFalse(self.request("POST", "/api/progress", {"done": "all of them"})[1]["ok"])

    def test_a_damaged_progress_file_does_not_break_the_page(self):
        with open(self.server.PROGRESS_FILE, "w") as f:
            f.write("{half a file")
        body = self.request("GET", "/api/progress")[1]
        self.assertTrue(body["ok"])
        self.assertEqual(body["done"], [])
        self.assertIn("unreadable", body["warning"])

    def test_install_rejects_an_unknown_preset_without_running_pip(self):
        body = self.request("POST", "/api/install", {"preset": "no-such-preset"})[1]
        self.assertFalse(body["ok"])
        self.assertFalse(self.server.INSTALL["running"])
        self.assertFalse(self.request("POST", "/api/install", {"preset": 5})[1]["ok"])

    def test_diagnose_lists_each_check(self):
        body = self.request("GET", "/api/diagnose")[1]
        names = [r["name"] for r in body["rows"]]
        for expected in ("Python", "Virtualenv", "nvidia-smi", "PyTorch", "Triton"):
            self.assertIn(expected, names)


if __name__ == "__main__":
    unittest.main()
