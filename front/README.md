# front: sFNX's front end

The HTTP side of sFNX: OpenAI chat completions and responses, Anthropic messages, tools and strict tools, JSON
formats, pictures (through `bin/sfnx-vision`), the conversation cache's keep points, and the web app (Chat, Monitor,
About). It turns requests into token ids for `bin/sfnx` over its line protocol and streams the text back.

RM400 runs `front.server` on port 8080 with the [RM400 profile](../docs/config.md).
The service permits loopback and the configured gateway only. The web UI is
available at `http://127.0.0.1:8080/` from the host. API clients use authentication.

For front-end tests with the test dependencies installed, run
`.venv/bin/python -m pytest -q front/` from the project root.

## Where it came from

Copied on 2026-10-23 from Strata's `serve/` (github.com/Niko1221/Strata, MIT, `LICENSE` here) at `f487003a` on the
`responses-port-0221` branch (upstream `011c9e60` plus this box's Responses, literal-stop and batch-slot fixes), with
the Monitor tab's per-slot strip from that tree's working copy. Changes since: the package is `front` (not `serve`),
the engine choice is `--engine sfnx`, the web app has sFNX's name, logo and colours, and logs say `[sfnx]`. On
2026-10-26 everything this box does not use went: other platforms and engines, Strata's engine flags and tunings,
image generation, MCP, Prometheus, load/unload, aliases, CORS, the settings view, queue bounds and the opt-in reply
heuristics. The deployed settings are in
[docs/config.md](../docs/config.md).

`vendor/` holds the one Strata module the server still imports: `strata_tokenizer.py` (the tokenizer and its prompt
encoder), with its test.

The data the config names (`data/`, not in git except as noted): `data/tokenizer` (vocab, merges, token types and the
chat template, exported from the GGUF by Strata's tokenizer tool), `data/draft_vocab_en.bin` (the draft layer's
vocabulary) and `data/mtp-rt` (the draft layer's weights in the engine's format: Strata's `mtp_rt.py` files, plus
`experts-q4_0.bin`, its routed experts as Q4_0 made by `tools/mtp_experts.py q4_0` from the BF16 checkpoint tensors that
Strata's `mtp_fetch.py` saves; the engine reads it by default, `FNX_MTP_EXPERTS=q2_0` reads Strata's Q2_0 instead).
