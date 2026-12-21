#!/usr/bin/env python3
"""
moepack: one-read experts for PS5LM --moe-stream.

A GGUF keeps each expert tensor of a layer (ffn_gate_exps, ffn_up_exps, ffn_down_exps)
as one block, so the same expert sits in three places in the file and a missed expert
costs three reads. This writes a side file, the MoE pack, where expert e of all the
expert tensors of a layer sit next to each other: one read per missed expert.

PS5LM uses it when env.txt has LLAMA_MOE_PACK=<path of the pack> and the model runs with
--moe-stream. The model file is not changed and is still needed. If the pack does not
match the model, PS5LM says so in llama.log and reads the model file as before.

    python moepack.py                      opens a window (Windows: double-click)
    python moepack.py MODEL.gguf [OUT]     writes OUT (default: MODEL name + .moepack)
    python moepack.py --check MODEL.gguf PACK   compares every expert of the pack with the model

For a split model give the first part (...-00001-of-0000N.gguf): the other parts are found
next to it. Only the Python standard library is used.

Pack format (little-endian), version 1:
    "MOEPACK1", u32 version, u32 n_entries, u64 data_start, u64 reserved
    n_entries times: u16 name_len, name, u64 base, u64 stride, u64 sub, u64 expert_size, u32 n_expert
    expert e of tensor `name` is at base + e*stride + sub, expert_size bytes
"""

import os
import re
import struct
import sys
import time

VERSION = 1
ALIGN_BLOCK = 4096
DATA_START_ALIGN = 65536
CHUNK_BYTES = 64 * 1024 * 1024

# ggml type -> (block size, bytes per block), from gguf-py GGML_QUANT_SIZES of the pinned llama.cpp
GGML_SIZES = {
    0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34), 9: (32, 36),
    10: (256, 84), 11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210), 15: (256, 292),
    16: (256, 66), 17: (256, 74), 18: (256, 98), 19: (256, 50), 20: (32, 18), 21: (256, 110),
    22: (256, 82), 23: (256, 136), 24: (1, 1), 25: (1, 2), 26: (1, 4), 27: (1, 8), 28: (1, 8),
    29: (256, 56), 30: (1, 2), 34: (256, 54), 35: (256, 66), 39: (32, 17), 40: (64, 36),
    41: (128, 18), 42: (64, 18), 43: (1, 1),
}

EXPERT_RE = re.compile(r"^blk\.(\d+)\.ffn_(gate_up|gate|up|down)_exps\.weight$")
ORDER = {"gate_up": 0, "gate": 1, "up": 2, "down": 3}


class GGUFError(Exception):
    pass


def _read_gguf_tensors(path):
    """Tensor infos of one GGUF file: list of (name, dims, type, absolute data offset)."""
    with open(path, "rb") as f:
        def rd(fmt):
            n = struct.calcsize(fmt)
            b = f.read(n)
            if len(b) != n:
                raise GGUFError(f"{path}: file ends early")
            return struct.unpack("<" + fmt, b)

        def rd_str():
            (n,) = rd("Q")
            b = f.read(n)
            if len(b) != n:
                raise GGUFError(f"{path}: file ends early")
            return b.decode("utf-8", "replace")

        scalar = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

        def rd_val(t):
            if t in scalar:
                return rd(scalar[t])[0]
            if t == 8:
                return rd_str()
            if t == 9:
                (it,) = rd("I")
                (n,) = rd("Q")
                if it in scalar:
                    size = struct.calcsize(scalar[it])
                    f.seek(size * n, 1)  # arrays are skipped, only general.alignment is needed
                    return None
                for _ in range(n):
                    rd_val(it)
                return None
            raise GGUFError(f"{path}: unknown metadata type {t}")

        if f.read(4) != b"GGUF":
            raise GGUFError(f"{path} is not a GGUF file")
        (version,) = rd("I")
        if version < 2:
            raise GGUFError(f"{path}: GGUF version {version} is too old")
        n_tensors, n_kv = rd("QQ")
        alignment = 32
        for _ in range(n_kv):
            key = rd_str()
            (t,) = rd("I")
            v = rd_val(t)
            if key == "general.alignment" and isinstance(v, int) and v > 0:
                alignment = v
        infos = []
        for _ in range(n_tensors):
            name = rd_str()
            (n_dims,) = rd("I")
            dims = list(rd("Q" * n_dims)) if n_dims else []
            (ttype,) = rd("I")
            (offs,) = rd("Q")
            infos.append((name, dims, ttype, offs))
        pos = f.tell()
        data_start = (pos + alignment - 1) // alignment * alignment
    return [(name, dims, ttype, data_start + offs) for name, dims, ttype, offs in infos]


def model_parts(first):
    """All the files of a split model, or [first]."""
    m = re.match(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", first)
    if not m:
        return [first]
    prefix, _, count = m.group(1), m.group(2), m.group(3)
    parts = [f"{prefix}-{i:05d}-of-{count}.gguf" for i in range(1, int(count) + 1)]
    missing = [p for p in parts if not os.path.exists(p)]
    if missing:
        raise GGUFError("missing model parts: " + ", ".join(os.path.basename(p) for p in missing))
    return parts


def find_experts(model):
    """{layer: [(name, part path, data offset, expert_size, n_expert)]} for the routed expert tensors."""
    layers = {}
    for part in model_parts(model):
        for name, dims, ttype, offs in _read_gguf_tensors(part):
            m = EXPERT_RE.match(name)
            if not m or len(dims) != 3:
                continue
            if ttype not in GGML_SIZES:
                raise GGUFError(f"{name}: tensor type {ttype} is not known to this tool")
            blck, tsize = GGML_SIZES[ttype]
            ne0, ne1, ne2 = dims
            if ne0 % blck:
                raise GGUFError(f"{name}: row size {ne0} is not a multiple of the block size {blck}")
            expert_size = ne0 // blck * tsize * ne1
            layers.setdefault(int(m.group(1)), []).append((m.group(2), name, part, offs, expert_size, ne2))
    if not layers:
        raise GGUFError("no routed expert tensors (blk.N.ffn_*_exps.weight) in this model")
    out = {}
    for il, ts in layers.items():
        ts.sort(key=lambda t: ORDER[t[0]])
        n_expert = {t[5] for t in ts}
        if len(n_expert) != 1:
            raise GGUFError(f"layer {il}: expert tensors with different expert counts")
        out[il] = [t[1:] for t in ts]
    return out


def _header_size(layers):
    size = 8 + 4 + 4 + 8 + 8
    for ts in layers.values():
        for name, *_ in ts:
            size += 2 + len(name.encode()) + 8 * 4 + 4
    return size


def plan(layers):
    """(data_start, entries, layer blocks) of the pack."""
    data_start = (_header_size(layers) + DATA_START_ALIGN - 1) // DATA_START_ALIGN * DATA_START_ALIGN
    pos = data_start
    entries = []
    blocks = []
    for il in sorted(layers):
        ts = layers[il]
        stride = sum(t[3] for t in ts)
        n_expert = ts[0][4]
        sub = 0
        for name, part, offs, expert_size, _ in ts:
            entries.append((name, pos, stride, sub, expert_size, n_expert))
            sub += expert_size
        blocks.append((il, pos, stride, n_expert, ts))
        pos = (pos + stride * n_expert + ALIGN_BLOCK - 1) // ALIGN_BLOCK * ALIGN_BLOCK
    return data_start, entries, blocks, pos


def write_pack(model, out, progress=None):
    layers = find_experts(model)
    data_start, entries, blocks, total = plan(layers)
    tmp = out + ".part"
    handles = {}
    try:
        with open(tmp, "wb") as w:
            w.write(b"MOEPACK1")
            w.write(struct.pack("<IIQQ", VERSION, len(entries), data_start, 0))
            for name, base, stride, sub, expert_size, n_expert in entries:
                nb = name.encode()
                w.write(struct.pack("<H", len(nb)) + nb)
                w.write(struct.pack("<QQQQI", base, stride, sub, expert_size, n_expert))
            done = 0
            t0 = time.time()
            for il, base, stride, n_expert, ts in blocks:
                w.seek(base)
                per = max(1, CHUNK_BYTES // stride)
                for e0 in range(0, n_expert, per):
                    n = min(per, n_expert - e0)
                    pieces = []
                    for name, part, offs, expert_size, _ in ts:
                        if part not in handles:
                            handles[part] = open(part, "rb")
                        h = handles[part]
                        h.seek(offs + e0 * expert_size)
                        b = h.read(n * expert_size)
                        if len(b) != n * expert_size:
                            raise GGUFError(f"{name}: the model file ends early")
                        pieces.append((b, expert_size))
                    buf = bytearray(n * stride)
                    for e in range(n):
                        p = e * stride
                        for b, es in pieces:
                            buf[p:p + es] = b[e * es:(e + 1) * es]
                            p += es
                    w.write(buf)
                    done += n * stride
                    if progress:
                        progress(done, total - data_start, time.time() - t0)
            w.truncate(total)
        os.replace(tmp, out)
    finally:
        for h in handles.values():
            h.close()
        if os.path.exists(tmp):
            os.remove(tmp)
    return len(entries), total


def check_pack(model, pack, progress=None):
    """Compares every expert in the pack with the model. Returns the number of tensors checked."""
    layers = find_experts(model)
    want = {}
    for ts in layers.values():
        for name, part, offs, expert_size, n_expert in ts:
            want[name] = (part, offs, expert_size, n_expert)
    with open(pack, "rb") as p:
        if p.read(8) != b"MOEPACK1":
            raise GGUFError(f"{pack} is not a MoE pack")
        version, n_entries, data_start, _ = struct.unpack("<IIQQ", p.read(24))
        if version != VERSION:
            raise GGUFError(f"{pack}: pack version {version}, this tool writes {VERSION}")
        entries = []
        for _ in range(n_entries):
            (n,) = struct.unpack("<H", p.read(2))
            name = p.read(n).decode()
            entries.append((name,) + struct.unpack("<QQQQI", p.read(36)))
        handles = {}
        try:
            total = sum(e[4] * e[5] for e in entries)
            done = 0
            t0 = time.time()
            for name, base, stride, sub, expert_size, n_expert in entries:
                if name not in want:
                    raise GGUFError(f"{name} is in the pack but not in the model")
                part, offs, es, ne = want[name]
                if (es, ne) != (expert_size, n_expert):
                    raise GGUFError(f"{name}: sizes differ from the model")
                if part not in handles:
                    handles[part] = open(part, "rb")
                h = handles[part]
                for e in range(n_expert):
                    h.seek(offs + e * expert_size)
                    p.seek(base + e * stride + sub)
                    if h.read(expert_size) != p.read(expert_size):
                        raise GGUFError(f"{name}: expert {e} differs from the model")
                    done += expert_size
                if progress:
                    progress(done, total, time.time() - t0)
        finally:
            for h in handles.values():
                h.close()
    return len(entries)


def _default_out(model):
    base = re.sub(r"-\d{5}-of-\d{5}\.gguf$", "", model)
    base = re.sub(r"\.gguf$", "", base)
    return base + ".moepack"


def _gui():
    import threading
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    root = tk.Tk()
    root.title("One-read experts for PS5LM")
    root.geometry("620x300")
    model_v, out_v, status_v = tk.StringVar(), tk.StringVar(), tk.StringVar(value="Pick your model file (.gguf). For a split model pick part 00001.")
    frm = ttk.Frame(root, padding=14)
    frm.pack(fill="both", expand=True)

    def pick_model():
        p = filedialog.askopenfilename(title="Model file", filetypes=[("GGUF model", "*.gguf")])
        if p:
            model_v.set(p)
            out_v.set(_default_out(p))
            try:
                layers = find_experts(p)
                _, _, _, total = plan(layers)
                status_v.set(f"{len(layers)} layers with experts. The pack will be about {total / 2**30:.1f} GB.")
            except Exception as e:
                status_v.set(f"This model cannot be packed: {e}")

    def pick_out():
        p = filedialog.asksaveasfilename(title="Save pack as", defaultextension=".moepack", initialfile=os.path.basename(out_v.get() or "model.moepack"))
        if p:
            out_v.set(p)

    ttk.Label(frm, text="Model").grid(row=0, column=0, sticky="w")
    ttk.Entry(frm, textvariable=model_v, width=60).grid(row=0, column=1, sticky="we")
    ttk.Button(frm, text="Browse", command=pick_model).grid(row=0, column=2, padx=4)
    ttk.Label(frm, text="Pack").grid(row=1, column=0, sticky="w", pady=6)
    ttk.Entry(frm, textvariable=out_v, width=60).grid(row=1, column=1, sticky="we")
    ttk.Button(frm, text="Browse", command=pick_out).grid(row=1, column=2, padx=4)
    bar = ttk.Progressbar(frm, maximum=1000)
    bar.grid(row=2, column=0, columnspan=3, sticky="we", pady=10)
    ttk.Label(frm, textvariable=status_v, wraplength=580, justify="left").grid(row=3, column=0, columnspan=3, sticky="w")
    buttons = ttk.Frame(frm)
    buttons.grid(row=4, column=0, columnspan=3, pady=12, sticky="w")
    frm.columnconfigure(1, weight=1)

    def set_progress(done, total, secs, verb):
        frac = done / total if total else 1
        left = secs / frac - secs if frac > 0 else 0
        root.after(0, lambda: (bar.configure(value=int(frac * 1000)),
                               status_v.set(f"{verb} {done / 2**30:.1f} of {total / 2**30:.1f} GB, about {int(left // 60)} min left")))

    def run(job, done_msg):
        for b in buttons.winfo_children():
            b.state(["disabled"])

        def work():
            try:
                msg = job()
                root.after(0, lambda: (status_v.set(msg), messagebox.showinfo("Done", msg)))
            except Exception as e:
                err = str(e)
                root.after(0, lambda: (status_v.set("Stopped: " + err), messagebox.showerror("Stopped", err)))
            finally:
                root.after(0, lambda: [b.state(["!disabled"]) for b in buttons.winfo_children()])
        threading.Thread(target=work, daemon=True).start()

    def make():
        m, o = model_v.get(), out_v.get()
        if not m or not o:
            messagebox.showwarning("Missing", "Pick the model and where to save the pack.")
            return

        def job():
            n, total = write_pack(m, o, lambda d, t, s: set_progress(d, t, s, "Packed"))
            return (f"Pack ready: {os.path.basename(o)} ({total / 2**30:.1f} GB, {n} expert tensors). "
                    "Copy it to the PS5 next to the model and add LLAMA_MOE_PACK=<its path> to env.txt.")
        run(job, "")

    def check():
        m, o = model_v.get(), out_v.get()
        if not m or not o or not os.path.exists(o):
            messagebox.showwarning("Missing", "Pick the model and an existing pack.")
            return

        def job():
            n = check_pack(m, o, lambda d, t, s: set_progress(d, t, s, "Checked"))
            return f"The pack matches the model: all experts of {n} tensors are the same."
        run(job, "")

    ttk.Button(buttons, text="Make pack", command=make).pack(side="left")
    ttk.Button(buttons, text="Check pack", command=check).pack(side="left", padx=8)
    root.mainloop()


def main(argv):
    def prog(done, total, secs):
        frac = done / total if total else 1
        sys.stderr.write(f"\r{done / 2**30:7.2f} / {total / 2**30:.2f} GB ({100 * frac:5.1f}%), {secs:6.0f} s")
        sys.stderr.flush()

    if len(argv) == 0:
        _gui()
        return 0
    if argv[0] == "--check":
        if len(argv) != 3:
            print(__doc__)
            return 2
        n = check_pack(argv[1], argv[2], prog)
        sys.stderr.write("\n")
        print(f"ok: the pack matches the model ({n} expert tensors)")
        return 0
    if argv[0] in ("-h", "--help") or len(argv) > 2:
        print(__doc__)
        return 0 if argv[0] in ("-h", "--help") else 2
    out = argv[1] if len(argv) > 1 else _default_out(argv[0])
    n, total = write_pack(argv[0], out, prog)
    sys.stderr.write("\n")
    print(f"wrote {out}: {n} expert tensors, {total / 2**30:.2f} GB")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except GGUFError as e:
        print(f"moepack: {e}", file=sys.stderr)
        sys.exit(1)
