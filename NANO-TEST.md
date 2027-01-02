# PS5LM Nano (test build)

Separate test app for NemoChonk Nano 95B (A7B, preview), made for ISTA's mixed 3-bit GSQ-RCO files, 3 January 2027. It sits beside the other PS5LM apps and does not use their files.

| | This test app |
|---|---|
| Title ID | PPSA99579 |
| Folder on the PS5 | /data/PS5LM-Nano |
| Branch | nano-app, from minicpm5-app (PS5LM v0.13.0) |

Changes:
- patches/0114: NemoChonk support, backported from llama.cpp 80ca635e1 (#35028) to the pinned version. The graph calls were adapted to this version's extra scale tensors; the word table can stay on the SSD (LLAMA_STREAM_TOK_EMBD).
- patches/0114 also changes how the expert cache is shared. ISTA's files pick a quantization per tensor, which gives 12 kinds of expert layer, some with a single layer. Each kind now gets at least the slots one batch needs; before, the smallest ones were refused. Models whose kinds all had enough keep the same split.
- The planner streams this model with batches of 16 and at most 32k context, and keeps the word table on the SSD.
- Own title ID, name and data folder.

Not in this build: pictures, and the MTP draft model.

Checked on a normal computer only, with small random models: same tokens and scores as llama.cpp 80ca635e1 on the CPU, including ISTA's IQ3_XXS layout; on a software Vulkan device, experts read from disk give exactly the same scores as experts in memory. Not yet run on a console, and not with the real model.
All PS5LM apps use port 8081, so run one at a time.
