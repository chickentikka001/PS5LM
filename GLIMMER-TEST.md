# PS5LM Glimmer (test build)

Separate test app for Muse Glimmer 1.5, made 28 December 2026. It sits beside the main PS5LM and does not use its files.

| | This test app | Working Qwen package |
|---|---|---|
| Title ID | PPSA99576 | PPSA99575 |
| Folder on the PS5 | /data/PS5LM-Glimmer | /data/PS5LM |
| Branch | glimmer-1.5-test | working-qwen35b-dec22 (672c139) |

Based on cobanov/PS5LM v0.13.0. Changes:
- patches/0111: Glimmer 1.5 image and video input, from llama.cpp b4db4eb (#35153), 998b409 (#35170), d01252f (#35195), adapted by hand to the pinned version.
- Planner: Glimmer's image models use the smaller prompt batch, since llama.cpp decodes their images causally.
- Own title ID, name and data folder.

Status: static build checks only. Not yet run on a console.
Both apps use port 8081, so run one at a time.
