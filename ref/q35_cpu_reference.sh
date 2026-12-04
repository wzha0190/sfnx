#!/usr/bin/env bash
# Make teacher-forced controls without loading a CUDA backend or writing model files.
set -euo pipefail
umask 027
if [[ $# != 4 ]]; then
    echo "usage: $0 CPU_LOGREF MODEL.gguf PROMPTS_DIR NEW_EVIDENCE_DIR" >&2
    exit 2
fi
ref=$(realpath -e "$1")
model=$(realpath -e "$2")
prompts=$(realpath -e "$3")
out=$4
root=$(cd "$(dirname "$0")"/.. && pwd)

if [[ $(stat -c %s "$model") != 36007915136 ]]; then
    echo "incorrect pinned trunk byte count" >&2
    exit 1
fi
printf '%s  %s\n' 064e8f1ca0dd253ca8e6ee0120824aec43c005163654e69f7f770bf640197dea "$model" | sha256sum -c
if ! ldd "$ref" | grep -q 'libggml-cpu'; then
    echo "the pinned CPU-only build is required" >&2
    exit 1
fi
if ldd "$ref" | grep -E 'lib(cuda|ggml-cuda)|not found'; then
    echo "the reference must not load CUDA or have unresolved libraries" >&2
    exit 1
fi
(cd "$prompts"; sha256sum -c <<'CHECKSUMS'
1cb1b0e62b1f50ca2fc1c53bd21a4b7bb713a24302411d48fff04e2b3d3293b2  publisher-code.bin
7a2b15602c32bbc5f04a88e53177684f67d6cb6efded0862057aabf80b035553  control-text.bin
5ab73475948100df64d0ee84c9a5107c04b6aa3e92ad1892091ec094d1353402  qsa-table.bin
CHECKSUMS
)
mkdir "$out"
date -Iseconds > "$out/cpu-reference-start.txt"
sha256sum "$ref" > "$out/cpu-reference-bin.sha256"
for name in publisher-code control-text qsa-table; do
    common=(env -i PATH=/usr/bin:/bin OMP_WAIT_POLICY=PASSIVE FNX_LOGREF_GPU=0 FNX_LOGREF_FULL=1 FNX_LOGREF_THREADS=8)
    nice -n 15 "${common[@]}" FNX_LOGREF_UBATCH=512 \
        "$ref" "$model" "$prompts/$name.bin" 16 "$out/$name.cpu.lgr" > "$out/$name.cpu.log" 2>&1
    if [[ $name != qsa-table ]]; then
        nice -n 15 "${common[@]}" FNX_LOGREF_UBATCH=1 "$ref" "$model" "$prompts/$name.bin" 16 \
            "$out/$name.cpu-incremental.lgr" "$out/$name.cpu.lgr" > "$out/$name.cpu-incremental.log" 2>&1
        python3 "$root/ref/full_lgrcmp.py" 248320 "$out/$name.cpu.lgr" \
            "$out/$name.cpu-incremental.lgr" > "$out/$name.cpu-incremental.cmp"
    else
        python3 "$root/ref/full_lgrcmp.py" 248320 "$out/$name.cpu.lgr" \
            "$out/$name.cpu.lgr" > "$out/$name.cpu-integrity.cmp"
    fi
done
(cd "$out"; sha256sum ./*.lgr > cpu-logits.sha256)
