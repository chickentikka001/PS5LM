#!/usr/bin/env python3
"""Read only the GGUF headers of DeepSeek V4.1-Flash-1214 quants on Unsloth's official repo (HTTP range requests, a few MB),
and report: architecture, keys/tensor names the PS5LM llama.cpp (d2bceda + PS5LM patches) may not know,
and how much of each quant is always-loaded vs experts vs the big word/Engram table."""
import json, os, re, struct, sys, urllib.request
import gguf
REPO = "unsloth/DeepSeek-V4.1-Flash-1214-GGUF"
QUANTS = ["UD-IQ1_S", "UD-IQ1_M", "UD-IQ2_XXS"]
SIZES = {int(k): v for k, v in gguf.GGML_QUANT_SIZES.items()}
def get(url, rng=None):
    req = urllib.request.Request(url, headers={"User-Agent": "ps5lm-header-check"})
    if rng: req.add_header("Range", "bytes=%d-%d" % rng)
    with urllib.request.urlopen(req, timeout=120) as r: return r.read()
class Short(Exception): pass
class R:
    def __init__(s, b): s.b, s.p = b, 0
    def take(s, n):
        if s.p + n > len(s.b): raise Short()
        v = s.b[s.p:s.p+n]; s.p += n; return v
    def u(s, f): return struct.unpack("<" + f, s.take(struct.calcsize(f)))[0]
    def st(s): return s.take(s.u("Q")).decode("utf-8", "replace")
    def val(s, t):
        if t == 8: return s.st()
        if t == 9:
            it, n = s.u("I"), s.u("Q")
            return [s.val(it) for _ in range(n)]
        f = {0:"B",1:"b",2:"H",3:"h",4:"I",5:"i",6:"f",7:"?",10:"Q",11:"q",12:"d"}[t]
        return s.u(f)
def header(url):
    n = 4 << 20
    while n <= 256 << 20:
        b = get(url, (0, n - 1))
        try:
            r = R(b)
            assert r.take(4) == b"GGUF"
            r.u("I"); nt, nkv = r.u("Q"), r.u("Q")
            kv = {}
            for _ in range(nkv):
                k = r.st(); t = r.u("I"); v = r.val(t)
                kv[k] = v if not isinstance(v, list) or len(v) < 64 else "[array %d]" % len(v)
            ts = []
            for _ in range(nt):
                name = r.st(); nd = r.u("I"); dims = [r.u("Q") for _ in range(nd)]; ty = r.u("I"); r.u("Q")
                ts.append((name, dims, ty))
            return kv, ts
        except Short:
            if len(b) < n: raise
            n *= 2
    raise RuntimeError("header too big")
def nbytes(dims, ty):
    ne = 1
    for d in dims: ne *= d
    if ty not in SIZES: return None
    bs, tsz = SIZES[ty]; return ne // bs * tsz
def known_strings(root):
    txt = ""
    for p in ["src/llama-arch.cpp"]:
        txt += open(os.path.join(root, p), encoding="utf-8", errors="replace").read()
    for d in [os.path.join(root, "..", "patches")]:
        if os.path.isdir(d):
            for f in os.listdir(d):
                if f.endswith(".patch"): txt += open(os.path.join(d, f), encoding="utf-8", errors="replace").read()
    return txt
def main():
    out = []
    p = lambda *a: out.append(" ".join(str(x) for x in a))
    known = known_strings(sys.argv[1]) if len(sys.argv) > 1 else ""
    for q in QUANTS:
        files = json.loads(get("https://huggingface.co/api/models/%s/tree/main/%s" % (REPO, q)))
        files = sorted(f["path"] for f in files if f["path"].endswith(".gguf"))
        cat = {"experts": 0, "big table (token/Engram)": 0, "always loaded": 0, "unknown type": 0}
        types, arch, unk_keys, unk_tensors, biggest = {}, None, set(), set(), []
        for i, f in enumerate(files):
            kv, ts = header("https://huggingface.co/%s/resolve/main/%s" % (REPO, f))
            arch = arch or kv.get("general.architecture")
            if i == 0 and known:
                for k in kv:
                    kk = k.replace(str(arch) + ".", "%s.") if arch else k
                    if k.startswith(("general.", "tokenizer.", "split.", "quantize.")): continue
                    if ('"' + kk + '"') not in known and kk.split(".", 1)[-1] not in known: unk_keys.add(k)
            for name, dims, ty in ts:
                tn = gguf.GGMLQuantizationType(ty).name if ty in SIZES else str(ty)
                n = nbytes(dims, ty)
                base = re.sub(r"^blk\.\d+\.", "blk.%d.", name).rsplit(".", 1)[0]
                if known and base.split(".")[-1] not in known: unk_tensors.add(base)
                if n is None: cat["unknown type"] += 1; continue
                if "_exps" in name: c = "experts"
                elif any(x in name for x in ("token_embd", "per_layer", "engram", "ple")) or n > 4e9: c = "big table (token/Engram)"
                else:
                    c = "always loaded"; biggest.append((n, name, tn))
                cat[c] += n; types[(c, tn)] = types.get((c, tn), 0) + n
        p("==", q, "files:", len(files), "architecture:", arch)
        for c, v in cat.items(): p("  %-26s %8.2f GB" % (c, v / 1e9) if c != "unknown type" else "  tensors with unknown type: %d" % v)
        p("  always-loaded by type:", ", ".join("%s %.2f GB" % (t, v / 1e9) for (c, t), v in sorted(types.items()) if c == "always loaded"))
        p("  largest always-loaded tensors:", ", ".join("%s %s %.0f MB" % (nm, tn, n / 1e6) for n, nm, tn in sorted(biggest, reverse=True)[:8]))
        if known:
            p("  keys not found in PS5LM's llama.cpp text:", sorted(unk_keys) or "none")
            p("  tensor names not found:", sorted(unk_tensors)[:40] or "none")
    s = "\n".join(out); print(s)
    os.makedirs("results", exist_ok=True); open("results/summary.txt", "w").write(s + "\n")
main()
