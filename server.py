#!/usr/bin/env python3
"""
Kernel Lab — local execution server.

Serves the SPA and actually runs your kernels on the GPU. Stdlib only, so
there is nothing to install beyond torch and triton, which you already need.

    python3 server.py                 # default port 51847
    python3 server.py --port 62310    # if something already has it
    ./server.py                       # needs: chmod +x server.py

SECURITY, because this does execute code you type:
  - Binds to 127.0.0.1 only. Nothing on your network can reach it.
  - Sends no CORS headers and accepts POSTs only as application/json, so a
    website you visit cannot post code to it.
  - Checks the Host and Origin headers, so a hostile page cannot reach it by
    pointing its own domain name at 127.0.0.1 (DNS rebinding).
  - It runs arbitrary Python with your privileges, exactly like Jupyter.
    Don't expose it, and don't paste code you haven't read.

A kernel with an infinite loop will wedge the CUDA context and the only cure
is Ctrl-C and restart. That is a property of GPUs, not of this server.
"""
import argparse
import contextlib
import errno
import http.server
import io
import json
import os
import socket
import statistics
import sys
import threading
import traceback

if sys.version_info < (3, 8):
    raise SystemExit(f"Needs Python 3.8+, this is {sys.version.split()[0]}.")

HOST = "127.0.0.1"
DEFAULT_PORT = 51847          # deliberately off the beaten path; --port to change
MAX_BODY = 2 * 1024 * 1024    # largest request body accepted, in bytes
LOCAL_NAMES = ("127.0.0.1", "localhost", "[::1]")
HERE = os.path.dirname(os.path.abspath(__file__))
GPU_LOCK = threading.Lock()

# Datasheet peaks. fp16_tc is the tensor-core rate with FP32 accumulate,
# which is what PyTorch does — half the number NVIDIA prints for GeForce.
PEAKS = {
    "3080 Ti": {"bw": 912.4e9,  "fp32": 34.1e12,  "fp16_tc": 68.2e12},
    "3080":    {"bw": 760.3e9,  "fp32": 29.8e12,  "fp16_tc": 59.5e12},
    "3090":    {"bw": 936.2e9,  "fp32": 35.6e12,  "fp16_tc": 71.2e12},
    "4090":    {"bw": 1008.0e9, "fp32": 82.6e12,  "fp16_tc": 165.2e12},
    "A100":    {"bw": 1555.0e9, "fp32": 19.5e12,  "fp16_tc": 312.0e12},
}

FEATURES = [
    ("FlashAttention-2 / cp.async", (8, 0)),
    ("bf16 tensor cores",           (8, 0)),
    ("2:4 structured sparsity",     (8, 0)),
    ("FP8 tensor cores",            (8, 9)),
    ("TMA / block clusters",        (9, 0)),
    ("FlashAttention-3",            (9, 0)),
    ("FP4 / TMEM",                  (10, 0)),
]


def peaks_for(name):
    for key, vals in PEAKS.items():
        if key in name:
            return vals
    return None


def device_info():
    try:
        import torch
    except ImportError:
        return {"ok": False, "error": "PyTorch is not installed in this environment."}
    if not torch.cuda.is_available():
        return {"ok": False, "error":
                "torch is installed but reports no CUDA device. Check that "
                "`nvidia-smi` runs, and that you installed a CUDA build of torch."}

    p = torch.cuda.get_device_properties(0)
    try:
        import triton
        triton_v = triton.__version__
    except ImportError:
        triton_v = None

    pk = peaks_for(p.name)
    have = (p.major, p.minor)
    return {
        "ok": True,
        "name": p.name,
        "arch": f"sm_{p.major}{p.minor}",
        "sms": p.multi_processor_count,
        "vram_gb": round(p.total_memory / 1024 ** 3, 2),
        "l2_mb": round(getattr(p, "L2_cache_size", 0) / 1024 ** 2, 1),
        "torch": torch.__version__,
        "triton": triton_v,
        "peaks": pk,
        "ridge": round(pk["fp16_tc"] / pk["bw"], 1) if pk else None,
        "features": [{"name": n, "have": have >= need, "needs": f"sm_{need[0]}{need[1]}"}
                     for n, need in FEATURES],
    }


CONTRACT = """Your code must define at least:

    def make_inputs():      # returns a dict of tensors, called once
    def run(**inputs):      # the thing being timed, returns the output

Optionally:

    def reference(**inputs) # correct answer, checked against run()
    def bytes_moved(**inp)  # bytes crossing VRAM, for the roofline
    def flops(**inputs)     # FLOPs performed, for the roofline
"""

# ----------------------------------------------------------------- diagnostics

def in_venv():
    return sys.prefix != getattr(sys, "base_prefix", sys.prefix)


def externally_managed():
    """PEP 668 marker. Debian, Ubuntu and Kali all ship it, and it makes a
    system-wide `pip install` fail with a wall of text that reads like a bug."""
    try:
        import sysconfig
        return os.path.exists(os.path.join(sysconfig.get_path("stdlib"), "EXTERNALLY-MANAGED"))
    except Exception:
        return False


def _run(argv, timeout=12):
    import subprocess
    try:
        p = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout or "").strip(), (p.stderr or "").strip()
    except FileNotFoundError:
        return -1, "", "not found"
    except Exception as e:
        return -1, "", str(e)


def diagnose():
    rows = []

    def add(name, status, value, hint=""):
        rows.append({"name": name, "status": status, "value": value, "hint": hint})

    add("Python", "ok", sys.version.split()[0], sys.executable)

    if in_venv():
        add("Virtualenv", "ok", "active", sys.prefix)
    else:
        add("Virtualenv", "warn", "not active",
            "Installs land system-wide. Workable, but a venv avoids version conflicts: "
            "python3 -m venv .venv && source .venv/bin/activate")

    if externally_managed():
        add("PEP 668", "ok" if in_venv() else "warn",
            "distro is externally managed",
            "This distro blocks system-wide pip installs. The Install button adds "
            "--break-system-packages so it goes through; a venv is the cleaner fix.")

    try:
        import pip
        add("pip", "ok", pip.__version__)
    except ImportError:
        add("pip", "fail", "missing", "python3 -m ensurepip --upgrade")

    if is_wsl():
        add("WSL", "ok", "detected",
            "Install the NVIDIA driver on the Windows side only — never inside WSL. "
            "Everything else (torch, triton, CUDA toolkit) goes in here.")

    rc, out, err = _run(["nvidia-smi",
                         "--query-gpu=name,driver_version,memory.total",
                         "--format=csv,noheader"])
    if rc == 0 and out:
        add("nvidia-smi", "ok", out.splitlines()[0])
    else:
        add("nvidia-smi", "fail", "no GPU visible to the driver",
            "Nothing else can work until this does. On WSL that means the Windows-side "
            "NVIDIA driver is missing or too old. On bare Linux, check the kernel module "
            "is loaded. " + (err or ""))

    try:
        import torch
        add("PyTorch", "ok", torch.__version__,
            f"built against CUDA {torch.version.cuda}" if torch.version.cuda
            else "CPU-ONLY BUILD — reinstall from the CUDA index below")
        if torch.cuda.is_available():
            add("torch.cuda", "ok", torch.cuda.get_device_name(0))
        else:
            add("torch.cuda", "fail", "no device",
                "torch imports but sees no GPU. Usual causes: a CPU-only wheel, "
                "or a driver older than the CUDA runtime torch was built against.")
    except ImportError:
        add("PyTorch", "fail", "not installed", "Use the Install button below.")
    except Exception as e:
        add("PyTorch", "fail", f"{type(e).__name__}", str(e))

    try:
        import triton
        add("Triton", "ok", triton.__version__)
    except ImportError:
        add("Triton", "warn", "not installed",
            "Only examples 3 and 4 need it. On native Windows the official package "
            "does not exist; use WSL.")

    return {"ok": True, "rows": rows,
            "venv": in_venv(), "managed": externally_managed(), "wsl": is_wsl()}


# ------------------------------------------------------------------- progress

PROGRESS_FILE = os.path.join(HERE, "progress.json")
PLOCK = threading.Lock()


def load_progress():
    """Progress lives in a plain file so it survives restarts, browser changes
    and private windows. Delete progress.json to start over."""
    with PLOCK:
        try:
            with open(PROGRESS_FILE) as f:
                d = json.load(f)
            return {"ok": True, "done": list(d.get("done", []))}
        except FileNotFoundError:
            return {"ok": True, "done": []}
        except Exception as e:
            return {"ok": True, "done": [], "warning": f"progress.json unreadable ({e})"}


def save_progress(done):
    if not isinstance(done, list):
        return {"ok": False, "error": "'done' must be a list of lesson ids."}
    done = [str(x)[:16] for x in done][:500]
    with PLOCK:
        try:
            tmp = PROGRESS_FILE + ".tmp"
            with open(tmp, "w") as f:
                json.dump({"done": done}, f, indent=1)
            os.replace(tmp, PROGRESS_FILE)      # atomic; no half-written file
            return {"ok": True, "done": done}
        except Exception as e:
            return {"ok": False, "error": f"Could not write progress.json: {e}"}


# ------------------------------------------------------------------- installer

PIP_PRESETS = {
    "torch-cu121": (["torch"], ["--index-url", "https://download.pytorch.org/whl/cu121"]),
    "torch-cu124": (["torch"], ["--index-url", "https://download.pytorch.org/whl/cu124"]),
    "torch-default": (["torch"], []),
    "triton": (["triton"], []),
}

INSTALL = {"running": False, "log": [], "cmd": "", "returncode": None}
ILOCK = threading.Lock()


def _ilog(line):
    with ILOCK:
        INSTALL["log"].append(line)
        if len(INSTALL["log"]) > 5000:
            del INSTALL["log"][:2500]


def _install_worker(argv):
    import subprocess
    rc = -1
    try:
        env = dict(os.environ, PYTHONUNBUFFERED="1")
        proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, bufsize=1, env=env)
        for line in proc.stdout:
            _ilog(line.rstrip("\n"))
        proc.wait()
        rc = proc.returncode
    except Exception as e:
        _ilog(f"!! {type(e).__name__}: {e}")
    with ILOCK:
        INSTALL["running"] = False
        INSTALL["returncode"] = rc
    _ilog("")
    _ilog(f"--- exit code {rc} ---")
    if rc == 0:
        _ilog("Done. Press Recheck. If it still reports missing, restart the server —")
        _ilog("a running process cannot always see packages installed underneath it.")
    else:
        _ilog("Install failed. Read the error above; the Diagnose button often explains it.")


def start_install(preset, packages):
    if not isinstance(preset, str) or not isinstance(packages, str):
        return {"ok": False, "error": "'preset' and 'packages' must be strings."}
    if preset in PIP_PRESETS:
        pkgs, extra = PIP_PRESETS[preset]
    elif packages:
        # split on whitespace, never through a shell
        pkgs, extra = [p for p in packages.split() if p][:12], []
        if not pkgs:
            return {"ok": False, "error": "No package names given."}
    else:
        return {"ok": False, "error": f"Unknown preset '{preset}'."}

    flags = ["--progress-bar", "off"]
    if externally_managed() and not in_venv():
        flags.append("--break-system-packages")

    argv = [sys.executable, "-m", "pip", "install", *flags, *extra, *pkgs]

    with ILOCK:                       # check and claim in one step: two clicks, one install
        if INSTALL["running"]:
            return {"ok": False, "error": "An install is already running."}
        INSTALL.update(running=True, log=[], cmd=" ".join(argv), returncode=None)
    _ilog("$ " + " ".join(argv))
    if "torch" in " ".join(pkgs):
        _ilog("(torch is roughly 2.5 GB — this takes a few minutes)")
    _ilog("")

    threading.Thread(target=_install_worker, args=(argv,), daemon=True).start()
    return {"ok": True, "cmd": INSTALL["cmd"]}


def install_log(since):
    with ILOCK:
        return {"ok": True, "running": INSTALL["running"], "returncode": INSTALL["returncode"],
                "total": len(INSTALL["log"]), "lines": INSTALL["log"][since:]}



def execute(code, warmup, iters):
    try:
        import torch
    except ImportError:
        return {"ok": False, "phase": "startup", "stdout": "",
                "error": "PyTorch is not installed in the environment running server.py. "
                         "Activate the right venv and restart the server."}

    ns = {"__name__": "__kernel__"}
    out = io.StringIO()
    phase = "compile"

    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            exec(compile(code, "<kernel>", "exec"), ns)

            missing = [f for f in ("make_inputs", "run") if not callable(ns.get(f))]
            if missing:
                return {"ok": False, "phase": "contract", "stdout": out.getvalue(),
                        "error": f"Missing: {', '.join(missing)}.\n\n{CONTRACT}"}

            phase = "make_inputs"
            inputs = ns["make_inputs"]()
            if not isinstance(inputs, dict):
                return {"ok": False, "phase": "make_inputs", "stdout": out.getvalue(),
                        "error": "make_inputs() must return a dict, e.g. {'x': tensor}."}

            fn = ns["run"]

            phase = "first run"
            result = fn(**inputs)
            torch.cuda.synchronize()

            # correctness
            correct, max_diff = None, None
            if callable(ns.get("reference")):
                phase = "reference"
                want = ns["reference"](**inputs)
                torch.cuda.synchronize()
                if not (hasattr(result, "float") and hasattr(want, "float")):
                    return {"ok": False, "phase": "reference", "stdout": out.getvalue(),
                            "error": "run() and reference() must each return a single tensor "
                                     "so the two can be compared."}
                got_f, want_f = result.float(), want.float()
                max_diff = (got_f - want_f).abs().max().item()
                correct = bool(torch.allclose(got_f, want_f, atol=2e-2, rtol=2e-2))

            # warmup, then time
            phase = "warmup"
            for _ in range(warmup):
                fn(**inputs)
            torch.cuda.synchronize()

            phase = "timing"
            samples = []
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            for _ in range(iters):
                ev0.record()
                fn(**inputs)
                ev1.record()
                torch.cuda.synchronize()
                samples.append(ev0.elapsed_time(ev1))

            phase = "accounting"
            nbytes = int(ns["bytes_moved"](**inputs)) if callable(ns.get("bytes_moved")) else 0
            nflops = int(ns["flops"](**inputs)) if callable(ns.get("flops")) else 0

    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return {"ok": False, "phase": phase, "stdout": out.getvalue(),
                "error": "CUDA out of memory. Your inputs don't fit in VRAM alongside "
                         "the CUDA context. Shrink make_inputs() and try again.",
                "traceback": traceback.format_exc()}
    except Exception as e:
        return {"ok": False, "phase": phase, "stdout": out.getvalue(),
                "error": f"{type(e).__name__}: {e}",
                "traceback": traceback.format_exc()}

    ms = statistics.median(samples)
    secs = ms / 1000.0
    info = device_info()
    pk = info.get("peaks")

    res = {
        "ok": True, "stdout": out.getvalue(),
        "ms": ms, "ms_min": min(samples), "ms_max": max(samples),
        "bytes": nbytes, "flops": nflops,
        "correct": correct, "max_diff": max_diff,
        "iters": iters,
    }
    if nbytes:
        bwv = nbytes / secs
        res["bandwidth_gbs"] = bwv / 1e9
        if pk:
            res["pct_bw"] = bwv / pk["bw"] * 100
    if nflops:
        res["tflops"] = nflops / secs / 1e12
        if pk:
            res["pct_flops"] = (nflops / secs) / pk["fp16_tc"] * 100
    if nbytes and nflops:
        ai = nflops / nbytes
        res["ai"] = ai
        if pk:
            ridge = pk["fp16_tc"] / pk["bw"]
            res["ridge"] = ridge
            res["verdict"] = "memory" if ai < ridge else "compute"
    elif nbytes:
        res["verdict"] = "memory"
    return res


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        # args[0] is the request line for normal requests, a status code for errors
        if args and isinstance(args[0], str) and "/api/run" in args[0]:
            print(f"  run  {self.address_string()}")

    def _send(self, code, body, ctype):
        raw = body.encode() if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(raw)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj), "application/json")

    def _local_only(self):
        """Refuse requests that did not come from a page this server served.

        The Host check stops DNS rebinding: a hostile site can point its own
        name at 127.0.0.1, but the browser then sends that name as Host. The
        Origin check stops other local pages from calling the API."""
        port = self.server.server_address[1]
        allowed = {f"{name}:{port}" for name in LOCAL_NAMES}
        keep_alive = not self.close_connection
        self.close_connection = True          # a refused request may leave its body unread
        if self.headers.get("Host", "") not in allowed:
            self._json({"ok": False, "error": "Open this page as http://127.0.0.1:%d" % port}, 403)
            return False
        origin = self.headers.get("Origin")
        if origin and origin not in {"http://" + a for a in allowed}:
            self._json({"ok": False, "error": "Cross-origin requests are not accepted."}, 403)
            return False
        self.close_connection = not keep_alive
        return True

    def _body(self):
        """Parse a JSON object body, or answer the request and return None."""
        # Requiring JSON blocks cross-origin form posts, since we send no CORS headers.
        if "application/json" not in self.headers.get("Content-Type", ""):
            self.close_connection = True
            self._json({"ok": False, "error": "Content-Type must be application/json"}, 415)
            return None
        try:
            n = int(self.headers.get("Content-Length", 0))
        except ValueError:
            n = -1
        if n < 0 or n > MAX_BODY:
            self.close_connection = True      # the unread body would poison keep-alive
            self._json({"ok": False, "error": "Request body missing a valid length, or over 2 MB."}, 413)
            return None
        try:
            body = json.loads(self.rfile.read(n) or b"{}")
        except Exception as e:
            self._json({"ok": False, "error": f"Bad request body: {e}"}, 400)
            return None
        if not isinstance(body, dict):
            self._json({"ok": False, "error": "The request body must be a JSON object."}, 400)
            return None
        return body

    def do_GET(self):
        if not self._local_only():
            return
        path, _, query = self.path.partition("?")
        if path in ("/", "/index.html"):
            f = os.path.join(HERE, "index.html")
            if not os.path.exists(f):
                return self._send(500, "index.html not found next to server.py", "text/plain")
            with open(f, "rb") as fh:
                return self._send(200, fh.read(), "text/html; charset=utf-8")
        if path == "/curriculum.js":
            f = os.path.join(HERE, "curriculum.js")
            if not os.path.exists(f):
                return self._send(500, "// curriculum.js not found next to server.py",
                                  "application/javascript")
            with open(f, "rb") as fh:
                return self._send(200, fh.read(), "application/javascript; charset=utf-8")
        if path == "/api/progress":
            return self._json(load_progress())
        if path == "/api/device":
            # Picks up packages installed since startup, where it can.
            import importlib
            importlib.invalidate_caches()
            return self._json(device_info())
        if path == "/api/diagnose":
            import importlib
            importlib.invalidate_caches()
            return self._json(diagnose())
        if path == "/api/install/log":
            import urllib.parse
            q = urllib.parse.parse_qs(query)
            try:
                since = max(0, int(q.get("since", ["0"])[0]))
            except ValueError:
                since = 0
            return self._json(install_log(since))
        self._send(404, "not found", "text/plain")

    def do_POST(self):
        if not self._local_only():
            return
        if self.path not in ("/api/progress", "/api/install", "/api/run"):
            self.close_connection = True
            return self._send(404, "not found", "text/plain")
        payload = self._body()
        if payload is None:
            return

        if self.path == "/api/progress":
            return self._json(save_progress(payload.get("done", [])))

        if self.path == "/api/install":
            return self._json(start_install(payload.get("preset", ""), payload.get("packages", "")))

        code = payload.get("code", "")
        try:
            warmup = max(0, min(200, int(payload.get("warmup", 25))))
            iters = max(1, min(1000, int(payload.get("iters", 100))))
        except (TypeError, ValueError):
            return self._json({"ok": False, "error": "'warmup' and 'iters' must be whole numbers."}, 400)
        if not isinstance(code, str) or not code.strip():
            return self._json({"ok": False, "error": "No code submitted."})

        if not GPU_LOCK.acquire(timeout=120):
            return self._json({"ok": False, "error":
                               "Another kernel is still running. If it never finishes, "
                               "Ctrl-C the server and restart — a wedged CUDA context "
                               "cannot be recovered from inside the process."})
        try:
            result = execute(code, warmup, iters)
        except BaseException as e:
            # Nothing may escape this handler: an empty response looks to the
            # browser like the server died, which sends people debugging the
            # wrong thing entirely.
            result = {"ok": False, "phase": "server",
                      "error": f"The server itself raised {type(e).__name__}: {e}",
                      "traceback": traceback.format_exc()}
        finally:
            GPU_LOCK.release()
        self._json(result)


def make_server(port):
    """The HTTP server, bound to loopback. Port 0 picks a free port (used by the tests)."""
    return http.server.ThreadingHTTPServer((HOST, port), Handler)


def is_wsl():
    try:
        return "microsoft" in os.uname().release.lower()
    except AttributeError:      # native Windows has no os.uname
        return False


def port_is_free(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((HOST, port))
            return True
        except OSError:
            return False


def main():
    ap = argparse.ArgumentParser(description="Kernel Lab local server")
    ap.add_argument("--port", type=int, default=int(os.environ.get("KERNEL_LAB_PORT", DEFAULT_PORT)),
                    help=f"port to listen on (default {DEFAULT_PORT})")
    ap.add_argument("--find-port", action="store_true",
                    help="if the port is taken, walk upward until one is free")
    args = ap.parse_args()

    port = args.port
    if not port_is_free(port):
        if args.find_port:
            for candidate in range(port + 1, port + 60):
                if port_is_free(candidate):
                    print(f"  port {port} was busy, using {candidate}")
                    port = candidate
                    break
            else:
                raise SystemExit(f"  Nothing free between {port} and {port + 60}.")
        else:
            raise SystemExit(
                f"\n  Port {port} is already in use.\n"
                f"  Pick another:   python3 server.py --port {port + 137}\n"
                f"  Or let it find one:  python3 server.py --find-port\n"
            )

    info = device_info()
    print("\n" + "=" * 58)
    print("  KERNEL LAB")
    print("=" * 58)
    if info.get("ok"):
        print(f"  device   {info['name']}  ({info['arch']}, {info['sms']} SMs)")
        print(f"  vram     {info['vram_gb']} GB     L2 {info['l2_mb']} MB")
        print(f"  torch    {info['torch']}      triton {info['triton'] or 'not installed'}")
        if info["ridge"]:
            print(f"  ridge    {info['ridge']} FLOP/byte")
    else:
        print(f"  WARNING  {info['error']}")
        print("  The UI will load, but nothing will run.")
    print("=" * 58)
    print(f"\n  http://{HOST}:{port}")
    if is_wsl():
        print("  (WSL detected — that URL works in your Windows browser too.)")
    print("  Ctrl-C to stop.\n")

    try:
        srv = make_server(port)
    except OSError as e:
        if e.errno == errno.EADDRINUSE:
            raise SystemExit(f"  Port {port} got taken between the check and the bind. Try again.")
        raise
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n  stopped.\n")
        srv.server_close()


if __name__ == "__main__":
    main()
