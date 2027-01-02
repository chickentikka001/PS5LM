# PS5LM MiniCPM (test build)

Separate test app for MiniCPM5-15B-A2.5B, made 2 January 2027. It sits beside the other PS5LM apps and does not use their files.

| | This test app |
|---|---|
| Title ID | PPSA99578 |
| Folder on the PS5 | /data/PS5LM-MiniCPM |
| Branch | minicpm5-app, from glimmer-1.5-test (PS5LM v0.13.0) |

Changes:
- patches/0113: MiniCPM5 MoE support, backported from llama.cpp e18d1b2 (#32644) to the pinned version. Only the graph calls were adapted: this version's build_attn and build_ffn take an extra scale tensor, passed as NULL.
- Own title ID, name and data folder.

Checked on a normal computer only: a small random model gives the same tokens and scores as llama.cpp e18d1b2 itself. Not yet run on a console, and not with the real model.
All PS5LM apps use port 8081, so run one at a time.
