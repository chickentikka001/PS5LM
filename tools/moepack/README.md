# moepack: one-read experts for `--moe-stream`

A GGUF stores each expert tensor of a layer (`ffn_gate_exps`, `ffn_up_exps`, `ffn_down_exps`)
as one block, so one routed expert sits in three places in the file and a missed expert costs
three reads. `moepack.py` writes a side file, the MoE pack, where expert *e* of all the expert
tensors of a layer sit next to each other. With `LLAMA_MOE_PACK=<pack path>` in `env.txt`,
`patches/0108-moe-pack-one-read-experts.patch` reads a missed expert (and runs of consecutive
experts) with one `preadv` straight into the cache banks.

- The model file is unchanged and still needed. The pack only holds a second copy of the experts.
- PS5LM checks the pack at load (names, sizes, and the bytes of the first and last expert of each
  tensor). If anything differs, llama.log says `the MoE pack ... is not used` and the model file is read as before.
- Not used when the experts are read through APR (the pack is not in the package): APR keeps its own path.

## Make the pack (Windows)
Double-click `Make pack.bat`, pick the model (part 00001 of a split model), press **Make pack**.
**Check pack** compares every expert in the pack with the model.

Command line: `python moepack.py MODEL.gguf [OUT.moepack]`, `python moepack.py --check MODEL.gguf PACK`.

## Use it
1. Copy the pack to the PS5, e.g. `/data/PS5LM/models/`.
2. Add `LLAMA_MOE_PACK=/data/PS5LM/models/<name>.moepack` to `/data/PS5LM/env.txt`, restart.
3. llama.log shows `load_moe_pack: MoE pack ...: N expert tensors read from the pack`, and at exit
   `llama_moe_cache: read from file: ... ranges`: about a third of the ranges for the same misses.

## Tested
`LLAMA_TEST_MOEPACK=tools/moepack/moepack.py test-llama-archs -a deepseek2` on Vulkan (llvmpipe):
logits identical to the in-memory MoE cache, in both the direct-VRAM path (PS5 default) and the
staging path (`LLAMA_MOE_DIRECT_VRAM=0`); 2 read ranges became 1. Speed on PS5 not measured yet.
