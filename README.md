# Kernel Lab

A hands-on course in GPU kernel performance, with a browser front end that
actually runs your kernels. You edit a PyTorch or Triton kernel, press Run,
and see its timing, its memory traffic and where it lands on your card's
roofline. The page can't touch a GPU (nothing in a browser can), so
`server.py` runs locally, owns the CUDA context, and does the executing. The
page is just the interface to it.

![A lesson loaded in the editor, with the Environment panel on the right](docs/screenshot.png)

A Triton lesson loaded in the editor. This screenshot was taken on a machine
with no GPU, so the right-hand side shows the Environment panel diagnosing
exactly that instead of a run result. [The lesson list](docs/lessons.png).

You need an NVIDIA GPU, Python 3.8 or newer, and PyTorch with CUDA. Triton is
needed for the Triton lessons.

```
server.py       local server: serves the UI, compiles and benchmarks your code
index.html      the UI — editor, live roofline, run history
curriculum.js   the 28-lesson course. Edit freely; it's just data.
tests/          tests for the server that need no GPU
progress.json   created on first use. Delete it to reset the course.
```

`server.py`, `index.html` and `curriculum.js` must sit in the same directory.

## The course

Press **☰ Lessons**. Twenty-eight lessons across seven tracks, about 4.6
hours total, and it opens on wherever you left off.

| Track | Lessons | Time |
|---|---|---|
| Get moving | 2 | 7 min |
| The wall | 4 | 25 min |
| Fusion | 4 | 29 min |
| Writing Triton | 5 | 57 min |
| Attention | 4 | 41 min |
| Inference on ten gigabytes | 4 | 38 min |
| Advanced | 5 | 77 min |

It's built to be worked in short sittings rather than read straight through:

- **One action per lesson.** Never two. Load the code, change one number,
  press Run.
- **Doing comes before explaining.** Every lesson names the single number to
  watch, and *What just happened?* stays shut until you've actually run
  something. Reading the answer first is how this material fails to stick.
- **Honest time estimates** on every lesson and on the remaining course, so
  you can decide what fits in the time you actually have.
- **Progress is external.** Checkmarks, a bar, and a count — kept in
  `progress.json` on disk, not in your head and not in browser storage. Close
  the tab, reboot, switch browsers; it's still there.
- **Explicit stopping points** at every track boundary.
- **Zero activation energy.** Every lesson with code has a Load button. There
  is never a blank editor to stare at.

## Run it

```bash
python3 server.py
```

Then open **http://127.0.0.1:51847**. Nothing to `pip install` beyond torch
and triton — the server is stdlib only.

The port is deliberately obscure so it won't collide with whatever else you
have running. Change it if it still does:

```bash
python3 server.py --port 62310     # pick one
python3 server.py --find-port      # or let it walk upward until one is free
KERNEL_LAB_PORT=62310 python3 server.py
```

**On WSL:** `127.0.0.1` is forwarded automatically, so that URL opens in your
Windows browser as-is. Run the server inside WSL, where torch lives.

**Running it as `./server.py`** needs `chmod +x server.py` first;
`python3 server.py` always works and is one less thing to get wrong. If
`./server.py` fails with `No such file or directory` even after chmod, the
file has Windows line endings: `dos2unix server.py`.

## The contract

Your code defines functions the harness calls. This is the same shape real
benchmarking takes, which is the point:

```python
def make_inputs():        # returns a dict of tensors, called once
def run(**inputs):        # the thing being timed, returns the output
def reference(**inputs)   # optional — correct answer, checked against run()
def bytes_moved(**inputs) # optional — bytes crossing VRAM
def flops(**inputs)       # optional — FLOPs performed
```

`bytes_moved` and `flops` are what place you on the roofline. Without both,
you get a timing and nothing else. Working out the minimum traffic a
computation *requires* — and comparing it against what you actually moved —
is most of the skill.

## What it measures

Warmup runs are discarded, then timing uses CUDA events and reports the
median. Cold timings are wrong by multiples, not percentages, which is why
the warmup field is exposed rather than hidden.

`reference()` is checked before anything is timed. A kernel that's 300×
faster and computes the wrong thing is a fast bug, and the UI will say so
rather than showing you a number you'd like.

Every run drops a point on the roofline and stays there, so a session reads
as a trail. Click any history row to restore that code.

## The six examples

The dropdown above the editor holds six standalone examples, separate from
the lessons:

1. **Copy** — one read, one write. Whatever this reports is your real
   bandwidth ceiling; use it instead of the datasheet number.
2. **Eager chain** — four elementwise ops, four kernels, eight trips through
   VRAM.
3. **Fused chain** — the same math in one Triton kernel. Two trips. Same
   FLOPs, four times the arithmetic intensity.
4. **Softmax** — a real Triton kernel where the row lives in SRAM for max,
   exp and sum together.
5. **Attention** — `scaled_dot_product_attention` dispatches to
   FlashAttention-2 on sm_80+, so you may already be running it.
6. **Blank** — your own.

Run 2 and 3 back to back. Identical outputs, and the only difference is how
many times the data crossed the bus.

## When something is missing

The **Environment** panel is the first thing in the right pane, and it lights
up red on its own if the server can't see a GPU.

- **Diagnose** checks Python, virtualenv, PEP 668, pip, WSL, `nvidia-smi`,
  torch, `torch.cuda` and triton — each with the specific reason it failed.
- **Install** runs `pip install` in the server's own interpreter and streams
  the output live. Presets cover torch on CUDA 12.1 or 12.4, the default
  wheel, and triton; the text box takes anything else.
- **Recheck** re-imports and refreshes without restarting.

On Debian, Ubuntu and Kali, PEP 668 blocks system-wide pip installs. The
installer detects this and adds `--break-system-packages` for you, and shows
the full command it ran so there's no mystery. A venv is still the cleaner
answer.

Two things worth knowing:

**If `nvidia-smi` fails, installing torch will not help.** Fix the driver
first — otherwise every later error will be misleading. The panel says so
rather than letting you install 2.5 GB for nothing.

**If Recheck still reports missing after a successful install,** restart the
server. A running Python process can't always see packages installed
underneath it.

## Security

It executes Python you type, with your privileges — the same trust model as
Jupyter. So:

- It binds to **127.0.0.1 only**. Nothing on your network can reach it.
- It sends **no CORS headers** and requires `Content-Type: application/json`,
  which together stop any website you happen to be visiting from posting code
  to it.
- It checks the **Host and Origin headers**, so a hostile page cannot reach it
  by pointing its own domain name at 127.0.0.1 (DNS rebinding).
- The Install button runs `pip install` with whatever you type, in the
  server's own Python environment.
- Don't put it behind a tunnel or bind it to `0.0.0.0`.

## When it wedges

A kernel with a bad loop or a bad launch config can hang the CUDA context.
Ctrl-C the server and restart. There is no recovering a wedged context from
inside the process — that's GPUs, not this server. If the UI says the server
is unreachable, check the terminal first.

Out-of-memory is caught and reported cleanly; shrink `make_inputs()` and
run again.

## Confirming with hardware counters

Your byte accounting will be wrong sometimes. Check it against the driver:

```bash
ncu --metrics dram__bytes.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed \
    python your_kernel.py
```

Use the **Save .py** button to export what's in the editor as a standalone
file first.

## Tests

```bash
python3 -m unittest discover -s tests -v
```

26 tests, standard library only, no GPU needed. They cover the run contract
and its error messages, the roofline arithmetic, progress saving and the HTTP
checks described under Security. They run the harness against a small
stand-in for torch, so they say nothing about real kernels or real timings.

## A note on the numbers

The peak bandwidth and FLOP rates in `server.py` (`PEAKS`) are datasheet
figures for a handful of cards, and the roofline, the ridge point and the
"% of peak" readings are computed from them. A card that is not in the table
still runs and is timed; it just gets no roofline position. The *Your real
bandwidth* lesson (and example 1) measures what your card actually moves,
which is the figure to trust.

## License

MIT. See [LICENSE](LICENSE).
