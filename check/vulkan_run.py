#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Drake Stapleton <drake@aienos.com>
# Atlas at the direction of Drake Stapleton
"""Runs SPIR-V compute kernels through the installed Vulkan driver. Python standard library only.

  vulkan_run.py --list
  vulkan_run.py --device N kernel.spv WORK_ITEMS OUT_FLOATS out.bin in0.bin [in1.bin ...]
  vulkan_run.py --distance a.bin b.bin      largest difference, in units of the last place

Put -- between kernels to run several on one open device. Storage buffers are bound in order: the
inputs, then the output. The group size is 64. Exit 75 means the driver would not open the device,
which happens when the GPU is full or busy; it says nothing about the kernels."""
import array, ctypes as C, os, sys, time
from ctypes import c_uint32 as u32, c_uint64 as u64, c_void_p as vp, c_char_p as cs, c_float as f32, c_size_t as sz

def S(name, *fields): return type(name, (C.Structure,), {"_fields_": [(n, t) for n, t in fields]})
H = ("sType", u32), ("pNext", vp)
App = S("App", *H, ("name", cs), ("ver", u32), ("eng", cs), ("ever", u32), ("api", u32))
Inst = S("Inst", *H, ("flags", u32), ("app", vp), ("nl", u32), ("l", vp), ("ne", u32), ("e", vp))
Que = S("Que", *H, ("flags", u32), ("fam", u32), ("n", u32), ("prio", vp))
Dev = S("Dev", *H, ("flags", u32), ("nq", u32), ("q", vp), ("nl", u32), ("l", vp), ("ne", u32), ("e", vp), ("feat", vp))
Fam = S("Fam", ("flags", u32), ("n", u32), ("ts", u32), ("g", u32 * 3))
MT = S("MT", ("flags", u32), ("heap", u32)); MH = S("MH", ("size", u64), ("flags", u32))
Mem = S("Mem", ("nt", u32), ("t", MT * 32), ("nh", u32), ("h", MH * 16))
Buf = S("Buf", *H, ("flags", u32), ("size", u64), ("use", u32), ("share", u32), ("nf", u32), ("f", vp))
Req = S("Req", ("size", u64), ("align", u64), ("bits", u32))
Alloc = S("Alloc", *H, ("size", u64), ("type", u32))
Mod = S("Mod", *H, ("flags", u32), ("size", sz), ("code", vp))
Bind = S("Bind", ("b", u32), ("type", u32), ("n", u32), ("stage", u32), ("samp", vp))
SetL = S("SetL", *H, ("flags", u32), ("n", u32), ("b", vp))
PipL = S("PipL", *H, ("flags", u32), ("ns", u32), ("s", vp), ("np", u32), ("p", vp))
Stage = S("Stage", *H, ("flags", u32), ("stage", u32), ("mod", u64), ("name", cs), ("spec", vp))
Pipe = S("Pipe", *H, ("flags", u32), ("stage", Stage), ("lay", u64), ("base", u64), ("bi", C.c_int32))
PSz = S("PSz", ("type", u32), ("n", u32))
Pool = S("Pool", *H, ("flags", u32), ("max", u32), ("n", u32), ("s", vp))
SetA = S("SetA", *H, ("pool", u64), ("n", u32), ("l", vp))
BI = S("BI", ("buf", u64), ("off", u64), ("rng", u64))
Wr = S("Wr", *H, ("set", u64), ("b", u32), ("el", u32), ("n", u32), ("type", u32), ("img", vp), ("bi", vp), ("tv", vp))
CPool = S("CPool", *H, ("flags", u32), ("fam", u32))
CAl = S("CAl", *H, ("pool", u64), ("level", u32), ("n", u32))
Beg = S("Beg", *H, ("flags", u32), ("inh", vp))
Bar = S("Bar", *H, ("src", u32), ("dst", u32))
Sub = S("Sub", *H, ("nw", u32), ("w", vp), ("ws", vp), ("nc", u32), ("c", vp), ("ns", u32), ("s", vp))

if sys.argv[1:2] == ["--distance"]:
    a, b = (array.array("i", open(f, "rb").read()) for f in sys.argv[2:4]); o = lambda x: x if x >= 0 else -(x & 0x7fffffff)
    if len(a) != len(b): sys.exit("different sizes")
    print(max(abs(o(x) - o(y)) for x, y in zip(a, b))); sys.exit(0)
vk = C.CDLL("libvulkan.so.1" if sys.platform != "darwin" else "libvulkan.1.dylib")
def call(name, *a):
    r = getattr(vk, name)(*a)
    if r: sys.exit(f"VULKAN FAIL {name} returned {r}")
ref = C.byref
def addr(x): return C.cast(C.pointer(x), vp)

app = App(0, None, b"spir-blood", 1, b"omega", 1, (1 << 22) | (1 << 12))
keep = os.dup(2); os.dup2(os.open(os.devnull, os.O_WRONLY), 2)  # drivers for absent GPUs print while the loader probes them
inst = vp(); ci = Inst(1, None, 0, addr(app), 0, None, 0, None); call("vkCreateInstance", ref(ci), None, ref(inst))
n = u32(); call("vkEnumeratePhysicalDevices", inst, ref(n), None); ds = (vp * n.value)(); call("vkEnumeratePhysicalDevices", inst, ref(n), ds)
os.dup2(keep, 2)
def describe(d):
    b = C.create_string_buffer(4096); vk.vkGetPhysicalDeviceProperties(vp(d), b)
    api, drv, ven, dev, kind = (u32 * 5).from_buffer(b); return C.string_at(C.addressof(b) + 20).decode(), ("other", "integrated GPU", "discrete GPU", "virtual GPU", "CPU")[kind]
args = sys.argv[1:]
if args[:1] == ["--list"]:
    for i, d in enumerate(ds): print(i, *describe(d), sep="\t")
    sys.exit(0)
pick = 0
if args[:1] == ["--device"]: pick = int(args[1]); args = args[2:]
jobs = [[]]
for x in args:
    if x == "--": jobs.append([])
    else: jobs[-1].append(x)
if any(len(j) < 5 or int(j[1]) % 64 for j in jobs): sys.exit(__doc__)
if pick >= len(ds): sys.exit("no such Vulkan device")
pd = vp(ds[pick]); k = u32(); vk.vkGetPhysicalDeviceQueueFamilyProperties(pd, ref(k), None); fs = (Fam * k.value)(); vk.vkGetPhysicalDeviceQueueFamilyProperties(pd, ref(k), fs)
fam = next(i for i, f in enumerate(fs) if f.flags & 2)
pr = f32(1.0); q = Que(2, None, 0, fam, 1, addr(pr)); dc = Dev(3, None, 0, 1, addr(q), 0, None, 0, None, None); dev = vp(); 
for wait in (0.5, 1, 2, 4, 0):
    r = vk.vkCreateDevice(pd, ref(dc), None, ref(dev))
    if not r: break
    time.sleep(wait)
if r: print(f"device {pick} would not open, code {r}", file=sys.stderr); sys.exit(75)
que = vp(); vk.vkGetDeviceQueue(dev, fam, 0, ref(que)); mp = Mem(); vk.vkGetPhysicalDeviceMemoryProperties(pd, ref(mp))
radeon = '7900 XT' in describe(ds[pick])[0]
local = os.getenv('SPIR_LOCAL', '1' if radeon else '0') == '1'
bench = os.getenv('SPIR_BENCH') == '1'
def run(spv, work, nout, out, *ins):
    work, nout = int(work), int(nout)
    data = [open(f, "rb").read() for f in ins] + [b"\xa5" * (4 * nout)]; bufs = []
    for d in data:
        b = u64(); bc = Buf(12, None, 0, len(d), 0x20, 0, 0, None); call("vkCreateBuffer", dev, ref(bc), None, ref(b))
        r = Req(); vk.vkGetBufferMemoryRequirements(dev, b, ref(r))
        # Prefer coherent mapped VRAM, but a small BAR can fill up.
        types = [i for i in range(mp.nt) if r.bits >> i & 1 and mp.t[i].flags & 6 == 6]
        if local:
            types.sort(key=lambda i: not (mp.t[i].flags & 1))
        m = u64()
        for t in types:
            al = Alloc(5, None, r.size, t)
            rc = vk.vkAllocateMemory(dev, ref(al), None, ref(m))
            if not rc: break
            if rc != -2: sys.exit(f'vkAllocateMemory: {rc}')
        else: sys.exit('no coherent mapped memory available')
        call("vkBindBufferMemory", dev, b, m, u64(0))
        p = vp(); call("vkMapMemory", dev, m, u64(0), u64(len(d)), 0, ref(p)); C.memmove(p, d, len(d)); bufs.append((b, p, len(d), m))
    code = open(spv, "rb").read(); cb = C.create_string_buffer(code, len(code))
    L = int.from_bytes(code[12:16], "little"); w = memoryview(code).cast("I"); i, name = 5, None
    while i < len(w):
        c, op = w[i] >> 16, w[i] & 0xffff
        if op == 15: name = code[4 * i + 12:].split(b"\0")[0]; break
        i += c
    sm = u64(); mc = Mod(16, None, 0, len(code), C.cast(cb, vp)); call("vkCreateShaderModule", dev, ref(mc), None, ref(sm))
    N = len(bufs); bs = (Bind * N)(*[Bind(i, 7, 1, 0x20, None) for i in range(N)]); sl = u64(); lc = SetL(32, None, 0, N, addr(bs)); call("vkCreateDescriptorSetLayout", dev, ref(lc), None, ref(sl))
    pl = u64(); pc = PipL(30, None, 0, 1, addr(sl), 0, None); call("vkCreatePipelineLayout", dev, ref(pc), None, ref(pl))
    pipe = u64(); xc = Pipe(29, None, 0, Stage(18, None, 0, 0x20, sm.value, name, None), pl.value, 0, -1); call("vkCreateComputePipelines", dev, u64(0), 1, ref(xc), None, ref(pipe))
    ps = PSz(7, N); dp = u64(); oc = Pool(33, None, 0, 1, 1, addr(ps)); call("vkCreateDescriptorPool", dev, ref(oc), None, ref(dp))
    st = u64(); sa = SetA(34, None, dp.value, 1, addr(sl)); call("vkAllocateDescriptorSets", dev, ref(sa), ref(st))
    infos = [BI(b.value, 0, n) for b, _, n, _ in bufs]; ws = (Wr * N)(*[Wr(35, None, st.value, i, 0, 1, 7, None, addr(infos[i]), None) for i in range(N)]); vk.vkUpdateDescriptorSets(dev, N, ws, 0, None)
    cp = u64(); cc = CPool(39, None, 0, fam); call("vkCreateCommandPool", dev, ref(cc), None, ref(cp)); cmd = vp(); ca = CAl(40, None, cp.value, 0, 1); call("vkAllocateCommandBuffers", dev, ref(ca), ref(cmd))
    bg = Beg(42, None, 0 if bench else 1, None); call("vkBeginCommandBuffer", cmd, ref(bg)); vk.vkCmdBindPipeline(cmd, 1, pipe); vk.vkCmdBindDescriptorSets(cmd, 1, pl, 0, 1, ref(st), 0, None); vk.vkCmdDispatch(cmd, work // 64, 1, 1)
    br = Bar(46, None, 0x40, 0x2000); vk.vkCmdPipelineBarrier(cmd, 0x800, 0x4000, 0, 1, ref(br), 0, None, 0, None); call("vkEndCommandBuffer", cmd)
    sb = Sub(4, None, 0, None, None, 1, addr(cmd), 0, None); call("vkQueueSubmit", que, 1, ref(sb), u64(0)); call("vkQueueWaitIdle", que)
    if bench:
        samples = []
        for _ in range(51):
            start = time.perf_counter_ns()
            call('vkQueueSubmit', que, 1, ref(sb), u64(0)); call('vkQueueWaitIdle', que)
            samples.append(time.perf_counter_ns() - start)
        print(spv, 'output type', t, 'median submit+wait us', sorted(samples)[25]/1000)
    open(out, "wb").write(C.string_at(bufs[-1][1], bufs[-1][2])); print("ran", name.decode(), "on", *describe(ds[pick]))
    for b, _, _, m in bufs: vk.vkDestroyBuffer(dev, b, None); vk.vkFreeMemory(dev, m, None)

for j in jobs: run(*j)
