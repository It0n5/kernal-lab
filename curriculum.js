/* Kernel Lab curriculum.
   Separated from app code so you can edit, reorder or add lessons without
   touching index.html.

   Each lesson:
     id     stable key used for progress tracking — don't renumber casually
     t      title
     mins   honest time estimate, for planning around
     hook   one sentence: why this matters right now
     act    the single action to take. One. Never two.
     watch  the specific number or line to look at
     then   what it meant — shown only after you've done it
     stuck  optional: the most likely way this goes wrong
     code   optional: loaded into the editor by the Load button
*/

const TRACKS = [
{
 name: "Get moving",
 blurb: "Two lessons. Prove the loop works before learning anything, so nothing later is blocked on setup.",
 lessons: [
 {
  id:"0.1", t:"Meet your card", mins:3,
  hook:"Every decision you make from here depends on two numbers this card has, and you probably don't know them.",
  act:"Press Diagnose in the Environment panel on the right. Then read the bottom status bar.",
  watch:"The ridge point, bottom left.",
  then:"Bandwidth ÷ peak FLOPs gives the ridge point — about 78 FLOP/byte on a 3080. That one number decides, for every kernel you will ever write, whether optimising arithmetic or optimising traffic is worth your afternoon. Below 78 the bus is your limit and math is free. Above it, the reverse. Almost everything in LLM inference sits near 1."
 },
 {
  id:"0.2", t:"Close the loop", mins:4,
  hook:"The whole point of this tool is that you can stop guessing. Prove it works once.",
  act:"Press Load, then Run.",
  watch:"The bandwidth figure and the roofline dot that appears.",
  then:"You just executed a kernel on your GPU, timed it with CUDA events, and placed it on the roofline. That loop — write, run, measure, place — is the entire method. Everything after this is variations on it.",
  code:`import torch

N = 64 * 1024 * 1024          # 256 MB of fp32

def make_inputs():
    x = torch.randn(N, device="cuda", dtype=torch.float32)
    y = torch.empty_like(x)
    return {"x": x, "y": y}

def run(x, y):
    y.copy_(x)
    return y

def bytes_moved(x, y):
    return x.numel() * x.element_size() * 2
`}]},

{
 name: "The wall",
 blurb: "Four lessons on the only constraint that matters. Do these in order — each one breaks an assumption the next one needs broken.",
 lessons: [
 {
  id:"1.1", t:"Your real bandwidth", mins:6,
  hook:"The 760 GB/s on the box is a number nobody reaches. Find the one you actually get.",
  act:"Run the copy kernel from the last lesson three times. Note the spread.",
  watch:"Percent of peak.",
  then:"You're probably seeing 80–90%. That gap is refresh, row activation, and turnaround overhead that no kernel can avoid. From now on, draw your rooflines against the measured number — planning against 760 means every kernel looks like a failure.",
  stuck:"Wildly varying numbers between runs usually means something else is using the GPU. Close the browser's hardware acceleration, or anything running CUDA."
 },
 {
  id:"1.2", t:"The cache lies to you", mins:6,
  hook:"Most bad GPU benchmarks measure L2 and report it as memory bandwidth.",
  act:"Change N to 1024 * 256 (1 MB) and run. Then put it back to 64 * 1024 * 1024.",
  watch:"The bandwidth number at 1 MB.",
  then:"You just 'measured' several times your card's physical bandwidth. Your 3080 has 5 MB of L2, and anything smaller never touches VRAM. This is the single most common way benchmarks lie. Rule: if your buffer isn't several times your L2, you aren't measuring memory.",
  code:`import torch

N = 1024 * 256                # 1 MB — fits entirely in L2

def make_inputs():
    x = torch.randn(N, device="cuda", dtype=torch.float32)
    y = torch.empty_like(x)
    return {"x": x, "y": y}

def run(x, y):
    y.copy_(x)
    return y

def bytes_moved(x, y):
    return x.numel() * x.element_size() * 2
`},
 {
  id:"1.3", t:"Reads and writes are not equal", mins:5,
  hook:"You've been assuming a byte is a byte. It isn't.",
  act:"Run this. Compare its bandwidth to the copy kernel's.",
  watch:"Read-only bandwidth vs the copy's.",
  then:"Pure reads run faster than read-write. GDDR6X pays a bus turnaround penalty switching direction, so a kernel that only reads gets closer to peak than one that also writes. When you're counting bytes for a roofline, reads and writes aren't quite interchangeable — close enough for planning, not for the last 10%.",
  code:`import torch

N = 64 * 1024 * 1024

def make_inputs():
    return {"x": torch.randn(N, device="cuda", dtype=torch.float32)}

def run(x):
    return torch.sum(x)       # reads everything, writes one scalar

def bytes_moved(x):
    return x.numel() * x.element_size()      # read only

def flops(x):
    return x.numel()
`},
 {
  id:"1.4", t:"Math is free down here", mins:8,
  hook:"Counter-intuitive and load-bearing: adding arithmetic to a memory-bound kernel costs nothing.",
  act:"Run it. Then change the loop to `for _ in range(40)` and run again.",
  watch:"The time. Then the arithmetic intensity.",
  then:"Twenty extra multiply-adds barely moved the clock, because the SMs were idle waiting on memory the whole time. This is what 'memory-bound' actually means, and it's why fusion works: you can pile arbitrary computation onto a pass over data that you were paying for anyway. Push the count high enough and you'll eventually cross the ridge point — watch the dot walk right.",
  stuck:"If the time doesn't change at all even at 200 iterations, the compiler eliminated your loop. Make each step depend on the last, as this code does.",
  code:`import torch

N = 16 * 1024 * 1024
ROUNDS = 20                   # try 1, then 20, then 200

def make_inputs():
    return {"x": torch.randn(N, device="cuda", dtype=torch.float32)}

def run(x):
    y = x
    for _ in range(ROUNDS):
        y = y * 1.0001 + 0.5        # each step depends on the last
    return y

def bytes_moved(x):
    return x.numel() * x.element_size() * 2

def flops(x):
    return x.numel() * 2 * ROUNDS
`}]},

{
 name: "Fusion",
 blurb: "Four lessons. The cheapest real speedup available to you, and the one you'll reach for most often.",
 lessons: [
 {
  id:"2.1", t:"Four kernels, eight crossings", mins:6,
  hook:"Eager PyTorch is quietly moving your data across the bus four times more than it needs to.",
  act:"Run it. Write down the time and the intensity.",
  watch:"Arithmetic intensity — it should be under 1.",
  then:"Four elementwise ops, four kernel launches. Each one reads the whole tensor from VRAM and writes it back. Three of those four round trips exist only because of kernel boundaries — the data was already there, in registers, and got thrown away.",
  code:`import torch

N = 32 * 1024 * 1024

def make_inputs():
    return {"x": torch.randn(N, device="cuda", dtype=torch.float16)}

def run(x):
    a = x * 2.0
    b = a + 1.0
    c = b * torch.sigmoid(1.702 * b)
    return c * 0.5

def bytes_moved(x):
    return x.numel() * x.element_size() * 8      # 4 kernels x (read + write)

def flops(x):
    return x.numel() * 6
`},
 {
  id:"2.2", t:"The same math, one kernel", mins:8,
  hook:"Identical output. A quarter of the traffic.",
  act:"Run it and compare directly against 2.1 in the History list.",
  watch:"Intensity — it should be 4x what you just saw.",
  then:"The intermediates never left registers, so the tensor crossed the bus twice instead of eight times. Same FLOPs, quarter the bytes, four times the arithmetic intensity. Notice the roofline dot jumped right. That rightward move is what all fusion work is trying to achieve.",
  code:`import torch
import triton
import triton.language as tl

N = 32 * 1024 * 1024

@triton.jit
def _chain(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    b = x * 2.0 + 1.0
    c = b * tl.sigmoid(1.702 * b)
    tl.store(y_ptr + offs, (c * 0.5).to(tl.float16), mask=mask)

def make_inputs():
    return {"x": torch.randn(N, device="cuda", dtype=torch.float16)}

def run(x):
    y = torch.empty_like(x)
    BLOCK = 1024
    _chain[(triton.cdiv(x.numel(), BLOCK),)](x, y, x.numel(), BLOCK=BLOCK)
    return y

def reference(x):
    b = x * 2.0 + 1.0
    return (b * torch.sigmoid(1.702 * b)) * 0.5

def bytes_moved(x):
    return x.numel() * x.element_size() * 2

def flops(x):
    return x.numel() * 6
`},
 {
  id:"2.3", t:"The compiler does it for free", mins:7,
  hook:"Before you hand-write anything, find out what you get for nothing.",
  act:"Run it. The first run compiles and will be slow — that's expected.",
  watch:"How close this lands to your hand-written 2.2 time.",
  then:"torch.compile fuses elementwise chains automatically and usually lands within a few percent of hand-written Triton. This is the correct default: reach for the compiler first, measure the gap, and only hand-write when the gap is real and worth it. Writing Triton on principle costs you days and buys you percent.",
  stuck:"If it errors, torch.compile needs a working C++ toolchain. On Debian-family: apt install build-essential.",
  code:`import torch

N = 32 * 1024 * 1024

def chain(x):
    b = x * 2.0 + 1.0
    return (b * torch.sigmoid(1.702 * b)) * 0.5

compiled = torch.compile(chain)

def make_inputs():
    return {"x": torch.randn(N, device="cuda", dtype=torch.float16)}

def run(x):
    return compiled(x)

def reference(x):
    return chain(x)

def bytes_moved(x):
    return x.numel() * x.element_size() * 2

def flops(x):
    return x.numel() * 6
`},
 {
  id:"2.4", t:"Where the compiler gives up", mins:8,
  hook:"Knowing when hand-writing pays is worth more than knowing how.",
  act:"Read the code, predict which one wins, then run it.",
  watch:"Whether your prediction was right.",
  then:"Compilers fuse elementwise chains reliably. They struggle where the fusion changes the algorithm — reductions feeding elementwise ops, data-dependent control flow, anything needing a different memory layout. That's your territory. Everything else, let the compiler have.",
  code:`import torch

ROWS, COLS = 8192, 2048

def make_inputs():
    return {"x": torch.randn(ROWS, COLS, device="cuda", dtype=torch.float32)}

def run(x):
    # a reduction feeding an elementwise op: three passes over VRAM in eager
    m = x.mean(dim=-1, keepdim=True)
    v = x.var(dim=-1, keepdim=True)
    return (x - m) / torch.sqrt(v + 1e-5)

def reference(x):
    return torch.nn.functional.layer_norm(x, (x.shape[-1],), eps=1e-5)

def bytes_moved(x):
    return x.numel() * x.element_size() * 6      # roughly 3 passes

def flops(x):
    return x.numel() * 6
`}]},

{
 name: "Writing Triton",
 blurb: "Five lessons. This is where you stop reading kernels and start writing them. Longest track — a good place to spread across two sittings.",
 lessons: [
 {
  id:"3.1", t:"Anatomy of a kernel", mins:10,
  hook:"Four concepts and you can read every Triton kernel in existence.",
  act:"Load it, read the four comments, then run it.",
  watch:"Nothing yet — just get it correct.",
  then:"program_id is which block you are. arange builds the lane offsets inside your block. mask stops the last block reading past the end. load and store are the only VRAM touches — everything between them is registers. That's it. Every Triton kernel is this shape.",
  code:`import torch
import triton
import triton.language as tl

N = 16 * 1024 * 1024

@triton.jit
def _scale(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    # 1. which block am I? Blocks run in parallel, in no guaranteed order.
    pid = tl.program_id(0)

    # 2. the offsets this block owns
    offs = pid * BLOCK + tl.arange(0, BLOCK)

    # 3. the last block runs past the end. Mask it, or you corrupt memory.
    mask = offs < n

    # 4. load, compute in registers, store. The only two VRAM touches.
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    tl.store(y_ptr + offs, x * 3.0, mask=mask)

def make_inputs():
    return {"x": torch.randn(N, device="cuda", dtype=torch.float32)}

def run(x):
    y = torch.empty_like(x)
    BLOCK = 1024
    _scale[(triton.cdiv(x.numel(), BLOCK),)](x, y, x.numel(), BLOCK=BLOCK)
    return y

def reference(x):
    return x * 3.0

def bytes_moved(x):
    return x.numel() * x.element_size() * 2

def flops(x):
    return x.numel()
`},
 {
  id:"3.2", t:"BLOCK size is a real decision", mins:10,
  hook:"One constant, and it can cost you half your bandwidth.",
  act:"Run the 3.1 kernel at BLOCK = 128, then 1024, then 8192.",
  watch:"Bandwidth at each.",
  then:"Too small and you don't have enough work in flight to hide memory latency. Too large and each block hogs registers, fewer blocks fit per SM, and occupancy collapses. The sweet spot is usually 512–2048 for elementwise work, but it moves with what the kernel does. This is why autotuning exists — you're guessing, and the machine can guess faster.",
  stuck:"BLOCK must be a power of two. Triton will reject anything else."
 },
 {
  id:"3.3", t:"Reductions inside a block", mins:12,
  hook:"Sums and maxes across a row are where Triton starts beating eager code badly.",
  act:"Run it, then compare against torch.softmax by swapping the run body.",
  watch:"Bandwidth vs the eager version.",
  then:"tl.max and tl.sum reduce across the block, in SRAM, without a VRAM round trip. Eager softmax makes three passes — max, exp-and-sum, divide — each one reading the whole tensor again. Yours makes one. Note the max subtraction: exp of a large number overflows to inf, and this is the standard fix.",
  code:`import torch
import triton
import triton.language as tl

ROWS, COLS = 8192, 2048

@triton.jit
def _softmax(x_ptr, y_ptr, stride, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols

    x = tl.load(x_ptr + row * stride + cols, mask=mask, other=-float("inf"))

    x = x - tl.max(x, axis=0)          # without this, exp() overflows
    e = tl.exp(x)
    y = e / tl.sum(e, axis=0)

    tl.store(y_ptr + row * stride + cols, y, mask=mask)

def make_inputs():
    return {"x": torch.randn(ROWS, COLS, device="cuda", dtype=torch.float32)}

def run(x):
    y = torch.empty_like(x)
    BLOCK = triton.next_power_of_2(x.shape[1])
    _softmax[(x.shape[0],)](x, y, x.stride(0), x.shape[1], BLOCK=BLOCK)
    return y

def reference(x):
    return torch.softmax(x, axis=-1)

def bytes_moved(x):
    return x.numel() * x.element_size() * 2

def flops(x):
    return x.numel() * 5
`},
 {
  id:"3.4", t:"Two dimensions, and why strides matter", mins:15,
  hook:"Read a column instead of a row and you can lose 10x. Same data, same total bytes.",
  act:"Run it. Then change the transpose flag at the top and run again.",
  watch:"Bandwidth, both ways.",
  then:"Memory arrives in 32-byte sectors. When neighbouring lanes read neighbouring addresses, one sector serves many lanes — coalesced. When they stride apart, each lane triggers its own sector fetch and you throw away most of every one. This is the single biggest performance cliff in GPU programming, and it's invisible in the source.",
  code:`import torch
import triton
import triton.language as tl

ROWS, COLS = 4096, 4096
STRIDED = False               # flip this to True and re-run

@triton.jit
def _sum_rows(x_ptr, y_ptr, sr, sc, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    x = tl.load(x_ptr + row * sr + cols * sc, mask=mask, other=0.0)
    tl.store(y_ptr + row, tl.sum(x, axis=0))

def make_inputs():
    return {"x": torch.randn(ROWS, COLS, device="cuda", dtype=torch.float32)}

def run(x):
    a = x.t() if STRIDED else x       # .t() only swaps strides, moves nothing
    y = torch.empty(a.shape[0], device="cuda", dtype=torch.float32)
    BLOCK = triton.next_power_of_2(a.shape[1])
    _sum_rows[(a.shape[0],)](a, y, a.stride(0), a.stride(1), a.shape[1], BLOCK=BLOCK)
    return y

def reference(x):
    a = x.t() if STRIDED else x
    return a.sum(dim=-1)

def bytes_moved(x):
    return x.numel() * x.element_size()

def flops(x):
    return x.numel()
`},
 {
  id:"3.5", t:"Stop guessing: autotune", mins:10,
  hook:"You have been hand-picking constants. The machine will search them while you make coffee.",
  act:"Run it. The first run searches configs and takes a while.",
  watch:"The final time against your best hand-picked 3.2 result.",
  then:"triton.autotune benchmarks every config on the first call for each new input shape, caches the winner, and uses it after. num_warps controls how many warps run one block; num_stages controls the software pipeline depth — how many loads are in flight before the compute that needs them. That second one is Ampere's cp.async doing its work, and you get it by asking for it.",
  code:`import torch
import triton
import triton.language as tl

N = 32 * 1024 * 1024

@triton.autotune(
    configs=[
        triton.Config({"BLOCK": 256},  num_warps=2, num_stages=2),
        triton.Config({"BLOCK": 512},  num_warps=4, num_stages=2),
        triton.Config({"BLOCK": 1024}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK": 2048}, num_warps=8, num_stages=4),
        triton.Config({"BLOCK": 4096}, num_warps=8, num_stages=4),
    ],
    key=["n"],                         # re-tune when n changes
)
@triton.jit
def _chain(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    b = x * 2.0 + 1.0
    c = b * tl.sigmoid(1.702 * b)
    tl.store(y_ptr + offs, (c * 0.5).to(tl.float16), mask=mask)

def make_inputs():
    return {"x": torch.randn(N, device="cuda", dtype=torch.float16)}

def run(x):
    y = torch.empty_like(x)
    _chain[lambda m: (triton.cdiv(x.numel(), m["BLOCK"]),)](x, y, x.numel())
    return y

def reference(x):
    b = x * 2.0 + 1.0
    return (b * torch.sigmoid(1.702 * b)) * 0.5

def bytes_moved(x):
    return x.numel() * x.element_size() * 2

def flops(x):
    return x.numel() * 6
`}]},

{
 name: "Attention",
 blurb: "Four lessons on the kernel that dominates every transformer, and the trick that made long context possible.",
 lessons: [
 {
  id:"4.1", t:"Why attention is the whole game", mins:8,
  hook:"Attention is where your card spends its time and your VRAM disappears.",
  act:"Run it at SEQ = 1024. Then 4096. Then 8192.",
  watch:"How time scales as you double SEQ.",
  then:"Time roughly quadrupled each doubling — attention is O(S²) in both compute and, naively, memory. Every other layer in a transformer is linear in sequence length. This one isn't, which is why every optimisation paper you read is about attention.",
  code:`import torch

B, H, SEQ, D = 4, 32, 1024, 64      # raise SEQ: 1024, 4096, 8192

def make_inputs():
    f = lambda: torch.randn(B, H, SEQ, D, device="cuda", dtype=torch.float16)
    return {"q": f(), "k": f(), "v": f()}

def run(q, k, v):
    return torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)

def bytes_moved(q, k, v):
    return 4 * q.numel() * q.element_size()

def flops(q, k, v):
    return 2 * 2 * B * H * SEQ * SEQ * D // 2
`},
 {
  id:"4.2", t:"Which backend are you actually getting?", mins:8,
  hook:"You may already be running FlashAttention-2 and not know it.",
  act:"Run it and read the printed output.",
  watch:"The backend line in the Output panel.",
  then:"scaled_dot_product_attention picks a kernel at runtime. On sm_80 and up it selects FlashAttention-2 when the shapes and dtypes allow, and silently falls back to the math implementation when they don't — fp32 inputs, unusual head dims, and some mask shapes all trigger fallback. Knowing which you got explains most 'why is this slow' mysteries.",
  code:`import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

B, H, SEQ, D = 4, 32, 2048, 64

def make_inputs():
    f = lambda: torch.randn(B, H, SEQ, D, device="cuda", dtype=torch.float16)
    return {"q": f(), "k": f(), "v": f()}

def run(q, k, v):
    for backend, label in [(SDPBackend.FLASH_ATTENTION, "flash"),
                           (SDPBackend.EFFICIENT_ATTENTION, "mem-efficient"),
                           (SDPBackend.MATH, "math")]:
        try:
            with sdpa_kernel(backend):
                out = torch.nn.functional.scaled_dot_product_attention(
                    q, k, v, is_causal=True)
            print(f"  {label:14} available")
        except Exception as e:
            print(f"  {label:14} unavailable — {type(e).__name__}")
    return torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)

def bytes_moved(q, k, v):
    return 4 * q.numel() * q.element_size()

def flops(q, k, v):
    return 2 * 2 * B * H * SEQ * SEQ * D // 2
`},
 {
  id:"4.3", t:"The matrix that must not be written", mins:10,
  hook:"At 16K context the score matrix alone is bigger than your entire card.",
  act:"Run it. It prints the size of the score matrix before doing anything.",
  watch:"The printed VRAM figure for the S x S matrix.",
  then:"Naive attention materialises an S×S score matrix per head, writes it to VRAM, then reads it straight back for the softmax. At 32 heads and 16K sequence that's 16 GB of pure intermediate on a 10 GB card. Tiling isn't an optimisation at that point — it's the only reason the sequence length is possible at all.",
  code:`import torch

B, H, SEQ, D = 1, 32, 4096, 64      # try SEQ = 16384

def make_inputs():
    mat = B * H * SEQ * SEQ * 2
    print(f"  score matrix: {mat / 1024**3:.2f} GB  (VRAM is 10 GB)")
    print(f"  Q+K+V+out:    {4 * B * H * SEQ * D * 2 / 1024**3:.3f} GB")
    f = lambda: torch.randn(B, H, SEQ, D, device="cuda", dtype=torch.float16)
    return {"q": f(), "k": f(), "v": f()}

def run(q, k, v):
    return torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)

def bytes_moved(q, k, v):
    return 4 * q.numel() * q.element_size()

def flops(q, k, v):
    return 2 * 2 * B * H * SEQ * SEQ * D // 2
`},
 {
  id:"4.4", t:"Online softmax, the actual trick", mins:15,
  hook:"The idea that made FlashAttention work, in about fifteen lines.",
  act:"Run it. It computes a softmax in tiles, never holding the full row.",
  watch:"That the output matches the reference exactly.",
  then:"Softmax looks like it needs the whole row, because you need the max and the total before you can normalise. Online softmax gets around this: keep a running max and a running sum, and when a new tile raises the max, rescale everything you have so far by exp(old_max - new_max). Correct after every tile. That's the whole insight — it's what lets FlashAttention stream K and V through SRAM without ever materialising S×S.",
  code:`import torch

ROWS, COLS, TILE = 4096, 8192, 512

def make_inputs():
    return {"x": torch.randn(ROWS, COLS, device="cuda", dtype=torch.float32)}

def run(x):
    n = x.shape[1]
    running_max = torch.full((x.shape[0], 1), -float("inf"), device="cuda")
    running_sum = torch.zeros((x.shape[0], 1), device="cuda")
    acc = torch.zeros_like(x)

    for start in range(0, n, TILE):
        tile = x[:, start:start + TILE]
        tile_max = tile.max(dim=-1, keepdim=True).values
        new_max = torch.maximum(running_max, tile_max)

        # rescale what we already have to the new maximum
        correction = torch.exp(running_max - new_max)
        correction = torch.nan_to_num(correction, nan=0.0)

        e = torch.exp(tile - new_max)
        running_sum = running_sum * correction + e.sum(dim=-1, keepdim=True)
        acc[:, :start] *= correction
        acc[:, start:start + TILE] = e
        running_max = new_max

    return acc / running_sum

def reference(x):
    return torch.softmax(x, dim=-1)

def bytes_moved(x):
    return x.numel() * x.element_size() * 4

def flops(x):
    return x.numel() * 5
`}]},

{
 name: "Inference on ten gigabytes",
 blurb: "Four lessons. Where the theory collides with the capacity of your actual board. This is the track that changes what you build.",
 lessons: [
 {
  id:"5.1", t:"What actually fits", mins:8,
  hook:"Before optimising anything, find out what your card can hold.",
  act:"Run it. It prints a budget table, no GPU work needed.",
  watch:"Which rows say FITS.",
  then:"An 8B model in fp16 is 15 GB — it doesn't fit, full stop. At 4-bit it's 4.1 GB and you have room for a real KV cache. On a 10 GB card, quantisation isn't a performance tweak, it's the difference between running and not running.",
  code:`import torch

VRAM = 10 * 1024**3
RESERVED = 0.8 * 1024**3            # CUDA context + fragmentation headroom

MODELS = [("Llama-3-8B", 8.03e9), ("Mistral-7B", 7.25e9),
          ("Phi-3-mini", 3.82e9), ("TinyLlama-1.1B", 1.10e9)]

def make_inputs():
    print(f"  {'model':<16}{'fp16':>10}{'int8':>10}{'4-bit':>10}")
    for name, p in MODELS:
        cells = []
        for bpw in (2, 1, 0.55):
            gb = p * bpw / 1024**3
            cells.append(f"{gb:.1f}G" + ("" if gb < (VRAM - RESERVED) / 1024**3 else "!"))
        print(f"  {name:<16}{cells[0]:>10}{cells[1]:>10}{cells[2]:>10}")
    print("\\n  ! = does not fit before you have loaded a single token of KV cache")
    return {"x": torch.zeros(1, device="cuda")}

def run(x):
    return x

def bytes_moved(x):
    return 4
`},
 {
  id:"5.2", t:"KV cache, and why GQA saved you", mins:10,
  hook:"At long context the cache outgrows the weights, and nobody warns you.",
  act:"Run it and read the comparison.",
  watch:"Multi-head vs grouped-query cache size.",
  then:"Llama-2 used 32 KV heads; Llama-3 uses 8. Same model size, quarter the cache. At 8K context that's 1 GB instead of 4 — on your card, the difference between working and OOM. When you're choosing a model to run locally, KV head count matters as much as parameter count.",
  code:`import torch

def kv_per_token(layers, kv_heads, head_dim, bytes_per):
    return 2 * layers * kv_heads * head_dim * bytes_per

def make_inputs():
    cfgs = [("Llama-2-7B (MHA, 32 kv)", 32, 32, 128),
            ("Llama-3-8B (GQA,  8 kv)", 32,  8, 128),
            ("Qwen2.5-7B (GQA,  4 kv)", 28,  4, 128)]
    for name, L, KV, D in cfgs:
        per = kv_per_token(L, KV, D, 2)
        print(f"  {name:<26} {per/1024:6.0f} KB/token"
              f"   8K ctx = {per*8192/1024**3:5.2f} GB"
              f"   32K = {per*32768/1024**3:5.2f} GB")
    print("\\n  int8 cache halves all of these. int4 quarters them.")
    return {"x": torch.zeros(1, device="cuda")}

def run(x):
    return x

def bytes_moved(x):
    return 4
`},
 {
  id:"5.3", t:"Quantisation moves both curves", mins:10,
  hook:"The one lever that helps twice. Most people only know about the first half.",
  act:"Run it and read both columns.",
  watch:"The intensity column, not just the size column.",
  then:"Everyone knows 4-bit weights free VRAM. The half people miss: fewer bytes per weight means more FLOPs per byte, so quantisation also pushes you rightward on the roofline. Smaller weights let you fit a bigger batch AND each sequence in that batch is more compute-dense. Both curves move toward each other.",
  code:`import torch

RIDGE = 78.3                        # your card's fp16 tensor ridge point

def make_inputs():
    print(f"  {'weights':<10}{'8B size':>10}{'FLOP/byte':>12}{'batch to ridge':>16}")
    for name, bpw in [("fp16", 2), ("int8", 1), ("4-bit", 0.55)]:
        ai_per_seq = 2 / bpw
        print(f"  {name:<10}{8.03e9*bpw/1024**3:9.1f}G"
              f"{ai_per_seq:12.1f}{RIDGE/ai_per_seq:16.0f}")
    print("\\n  Left column: what fits. Right column: how hard it is to")
    print("  reach compute-bound. Quantisation improves both at once.")
    return {"x": torch.zeros(1, device="cuda")}

def run(x):
    return x

def bytes_moved(x):
    return 4
`},
 {
  id:"5.4", t:"The batch wall", mins:10,
  hook:"The specific reason your 3080 cannot batch its way to compute-bound. Worth internalising.",
  act:"Run it.",
  watch:"Batch needed vs batch that fits.",
  then:"During decode, arithmetic intensity is essentially the batch size. Batching walks you toward the ridge point — but every sequence needs its own KV cache, and you have 10 GB. At int8 weights and 2K context you need batch 39 and can hold 6. That's not a tuning failure, it's the capacity of the board, and it should shape what you attempt. The one escape is quantisation, which is why 5.3 came first.",
  code:`import torch

VRAM = 10 * 1024**3
RESERVED = 0.8 * 1024**3
RIDGE = 78.3
PARAMS = 8.03e9
KV_PER_TOKEN = 2 * 32 * 8 * 128 * 2          # Llama-3-8B, fp16 cache

def make_inputs():
    print(f"  {'weights':<8}{'ctx':>7}{'need':>7}{'fits':>7}   verdict")
    for name, bpw in [("fp16", 2), ("int8", 1), ("4-bit", 0.55)]:
        for ctx in (512, 2048, 8192):
            need = RIDGE / (2 / bpw)
            head = VRAM - RESERVED - PARAMS * bpw
            fits = int(head / (ctx * KV_PER_TOKEN)) if head > 0 else 0
            mark = "compute-bound!" if fits >= need else f"{min(100, fits/need*100):.0f}% of the way"
            print(f"  {name:<8}{ctx:>7}{need:>7.0f}{fits:>7}   {mark}")
    return {"x": torch.zeros(1, device="cuda")}

def run(x):
    return x

def bytes_moved(x):
    return 4
`}]},

{
 name: "Advanced",
 blurb: "Five lessons. Diminishing returns per hour, but this is where the remaining performance lives. Do these when the earlier tracks feel obvious.",
 lessons: [
 {
  id:"6.1", t:"Software pipelining and cp.async", mins:15,
  hook:"Ampere's answer to Hopper's TMA, and you get it by changing one number.",
  act:"Run it, then change num_stages from 2 to 4 in every config and run again.",
  watch:"Bandwidth at each depth.",
  then:"num_stages controls how many loop iterations of loads are in flight before the compute that consumes them. Triton lowers this to cp.async — Ampere's asynchronous global-to-shared copy that bypasses registers entirely. More stages hides more latency but burns more shared memory, so past a point occupancy drops and you lose. This is the deepest lever your generation offers.",
  code:`import torch
import triton
import triton.language as tl

ROWS, COLS = 8192, 4096

@triton.autotune(
    configs=[triton.Config({"BLOCK": 1024}, num_warps=4, num_stages=s)
             for s in (1, 2, 3, 4, 5)],
    key=["n_cols"],
)
@triton.jit
def _rowsum(x_ptr, y_ptr, stride, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, n_cols, BLOCK):       # the pipelined loop
        cols = start + tl.arange(0, BLOCK)
        acc += tl.load(x_ptr + row * stride + cols, mask=cols < n_cols, other=0.0)
    tl.store(y_ptr + row, tl.sum(acc, axis=0))

def make_inputs():
    return {"x": torch.randn(ROWS, COLS, device="cuda", dtype=torch.float32)}

def run(x):
    y = torch.empty(x.shape[0], device="cuda", dtype=torch.float32)
    _rowsum[(x.shape[0],)](x, y, x.stride(0), x.shape[1])
    return y

def reference(x):
    return x.sum(dim=-1)

def bytes_moved(x):
    return x.numel() * x.element_size()

def flops(x):
    return x.numel()
`},
 {
  id:"6.2", t:"Coalescing, measured", mins:15,
  hook:"You met this in 3.4. Now quantify it, because the number is worse than you'd guess.",
  act:"Run at STRIDE = 1, then 2, then 8, then 32.",
  watch:"Bandwidth collapsing.",
  then:"At stride 32 with 4-byte elements, every lane lands in a different 32-byte sector. You fetch 32 bytes to use 4 and discard the rest, so effective bandwidth drops toward a thirtieth of peak. Nothing in the source code hints at this. It's why layout decisions — NCHW vs NHWC, row vs column major, head-dim placement — dominate kernel performance.",
  code:`import torch
import triton
import triton.language as tl

N = 8 * 1024 * 1024
STRIDE = 1                          # try 1, 2, 8, 32

@triton.jit
def _gather(x_ptr, y_ptr, n, S: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs * S, mask=mask, other=0.0)
    tl.store(y_ptr + offs, x * 2.0, mask=mask)

def make_inputs():
    return {"x": torch.randn(N * STRIDE, device="cuda", dtype=torch.float32)}

def run(x):
    y = torch.empty(N, device="cuda", dtype=torch.float32)
    BLOCK = 1024
    _gather[(triton.cdiv(N, BLOCK),)](x, y, N, S=STRIDE, BLOCK=BLOCK)
    return y

def reference(x):
    return x[::STRIDE][:N] * 2.0

def bytes_moved(x):
    # what you asked for, not what the bus actually moved — that's the point
    return N * 4 * 2
`},
 {
  id:"6.3", t:"Occupancy is not the goal", mins:12,
  hook:"The most over-optimised metric in GPU programming. Sometimes lower is faster.",
  act:"Run at num_warps 1, 2, 4, 8, 16.",
  watch:"Where it peaks — probably not at the highest.",
  then:"Occupancy is how many warps are resident to hide latency with. But more warps means fewer registers each, and register spilling to local memory is catastrophic. A kernel with lots of independent work per thread (instruction-level parallelism) can run fast at low occupancy. Chase time, not occupancy — Nsight will happily show you 'low occupancy' warnings on your fastest kernel.",
  code:`import torch
import triton
import triton.language as tl

N = 16 * 1024 * 1024
WARPS = 4                           # try 1, 2, 4, 8, 16

@triton.jit
def _heavy(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    a, b, c, d = x, x * 1.1, x * 1.2, x * 1.3      # four independent chains
    for _ in range(8):
        a = a * 1.001 + 0.1
        b = b * 1.002 + 0.2
        c = c * 1.003 + 0.3
        d = d * 1.004 + 0.4
    tl.store(y_ptr + offs, a + b + c + d, mask=mask)

def make_inputs():
    return {"x": torch.randn(N, device="cuda", dtype=torch.float32)}

def run(x):
    y = torch.empty_like(x)
    BLOCK = 1024
    _heavy[(triton.cdiv(x.numel(), BLOCK),)](x, y, x.numel(),
                                             BLOCK=BLOCK, num_warps=WARPS)
    return y

def bytes_moved(x):
    return x.numel() * x.element_size() * 2

def flops(x):
    return x.numel() * 4 * 8 * 2
`},
 {
  id:"6.4", t:"Matmul from scratch", mins:20,
  hook:"The kernel everything else is built from. Set aside a proper block of time for this one.",
  act:"Read it fully before running. Then run.",
  watch:"Percent of peak FLOPS — this is your first compute-bound kernel.",
  then:"Each block computes a BLOCK_M × BLOCK_N output tile by looping over K, loading tiles of A and B into SRAM and accumulating in registers. Every element loaded gets reused BLOCK_N times, which is where the arithmetic intensity comes from — this is why matmul is compute-bound while everything in tracks 1 and 2 was not. tl.dot maps onto the tensor cores directly.",
  stuck:"Expect roughly 50–70% of cuBLAS. Closing that last gap is months of work and the reason cuBLAS exists.",
  code:`import torch
import triton
import triton.language as tl

M, K, N = 2048, 2048, 2048

@triton.jit
def _matmul(a_ptr, b_ptr, c_ptr, M, N, K,
            sam, sak, sbk, sbn, scm, scn,
            BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    a_ptrs = a_ptr + offs_m[:, None] * sam + offs_k[None, :] * sak
    b_ptrs = b_ptr + offs_k[:, None] * sbk + offs_n[None, :] * sbn

    acc = tl.zeros((BM, BN), dtype=tl.float32)     # accumulator in registers
    for k in range(0, K, BK):
        a = tl.load(a_ptrs, mask=offs_k[None, :] < K - k, other=0.0)
        b = tl.load(b_ptrs, mask=offs_k[:, None] < K - k, other=0.0)
        acc += tl.dot(a, b)                        # -> tensor cores
        a_ptrs += BK * sak
        b_ptrs += BK * sbk

    c_ptrs = c_ptr + offs_m[:, None] * scm + offs_n[None, :] * scn
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(c_ptrs, acc.to(tl.float16), mask=mask)

def make_inputs():
    return {"a": torch.randn(M, K, device="cuda", dtype=torch.float16),
            "b": torch.randn(K, N, device="cuda", dtype=torch.float16)}

def run(a, b):
    c = torch.empty((M, N), device="cuda", dtype=torch.float16)
    BM = BN = 64
    BK = 32
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    _matmul[grid](a, b, c, M, N, K,
                  a.stride(0), a.stride(1), b.stride(0), b.stride(1),
                  c.stride(0), c.stride(1),
                  BM=BM, BN=BN, BK=BK, num_warps=4)
    return c

def reference(a, b):
    return a @ b

def bytes_moved(a, b):
    return (a.numel() + b.numel() + M * N) * 2

def flops(a, b):
    return 2 * M * N * K
`},
 {
  id:"6.5", t:"Reading Nsight for real", mins:15,
  hook:"Your byte accounting has been guesswork. Time to check it against the driver.",
  act:"Save any kernel with the Save .py button, then profile it from a terminal.",
  watch:"dram__bytes.sum against your bytes_moved() estimate.",
  then:"If the counter disagrees with your estimate, your mental model is wrong somewhere — and that gap is the most valuable thing in this whole course. Common culprits: a tensor you forgot was being written, an unexpected dtype conversion, or L2 serving reads you assumed came from VRAM. Trust the counter, fix the model.",
  stuck:"Consumer cards need elevated privileges for counters. Run as root, or enable counter access in the NVIDIA control panel and reboot."
 }]}
];

/* Command reference for lesson 6.5, kept out of the lesson body so it stays short. */
const NCU_HELP = `ncu --set full --kernel-name regex:_chain -o prof python kernel.py

ncu --metrics dram__bytes.sum,\\
dram__throughput.avg.pct_of_peak_sustained_elapsed,\\
sm__throughput.avg.pct_of_peak_sustained_elapsed,\\
lts__t_sector_hit_rate.pct python kernel.py`;
