# vLLM 0.18.1: wrong RoPE base for transformers-5 Llama3 checkpoints

## Symptom
The therapist is fine for the first ~10 turns, then collapses:
- bare "Hi!"/"Hello." turns
- role-label leaks ("Hi, how about the patient: Hi!")
- token soup ("I I I I... care care care...")
- `400 ... maximum context length is 8192 tokens` errors, because degenerate replies fill the context

CTRS drops to around 1.3, and the patient comments on it ("are we having some kind of technical issue?").

## Cause
The checkpoint was merged with transformers 5.x (unsloth 2026.x), which writes only
`"rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"}` to `config.json`.

Since 2026-10-12 the environment runs vLLM 0.18.1 + transformers 4.57.6. There, `LlamaConfig` falls back to its default
`rope_theta = 10000.0`, and vLLM's `patch_rope_parameters` (transformers-v4 branch) copies that 10000 over the
correct value in `rope_parameters`.

vLLM 0.21.0 with transformers 5, the stack before 2026-10-12, reads these configs correctly.

## Check
```bash
python -c "from transformers import AutoConfig; from vllm.transformers_utils.config import patch_rope_parameters as p; c=AutoConfig.from_pretrained('CHECKPOINT'); p(c); print(c.rope_parameters)"
```
Llama3 must print `'rope_theta': 500000.0`. A value of `10000.0` means the checkpoint is affected.

## Fix: RoPE-fixed config view (works with the unchanged runner)
Do not edit `ft_models/`. Build a view outside it: symlinks to every file, plus a copied `config.json` that adds the top-level key.
```bash
SRC=/ReasonCBT/ft_models/CKPT/merged_model
DST=/outs/local/ropefix_models/CKPT/merged_model
mkdir -p $DST && for f in $SRC/*; do [ "$(basename $f)" != config.json ] && ln -sfn $f $DST/$(basename $f); done
python -c "import json; c=json.load(open('$SRC/config.json')); c['rope_theta']=c['rope_parameters']['rope_theta']; json.dump(c, open('$DST/config.json','w'), indent=4)"
```
Then:
- Point the YAML's `therapist.model_id` at `$DST`.
- Re-run the check on `$DST`.
- Write outputs to a new folder; keep any broken run as evidence.

For a manual `vllm serve`, `--hf-overrides '{"rope_theta": 500000.0}'` is equivalent. vLLM applies overrides before
the RoPE patch. The runner has no flag for this, so use the view with the runner.

## Tokenizer
On transformers 4.57, the transformers-5 `tokenizer_config.json` (`"tokenizer_class": "TokenizersBackend"`) fails to load
in vLLM, which was the `*-failed-tokenizer` runs. Pass
`--tokenizer /ReasonCBT/ft_models/Llama3-8B-Instruct-turns-wo_r-ODRA-G2C/merged_model`. Its `tokenizer.json` and chat
template are byte-identical to the transformers-5 Llama3 checkpoints. Confirm with `cmp` before relying on it.

## Affected checkpoints (scan of ft_models/ on 2026-10-16)
All `Llama3-8B-Instruct-turns-*`:
- CACTUS, G2C, MAGNET
- ODRA, sysshort-ODRA, w_r-ODRA, w_r-syslong-ODRA, wor-think-ODRA, wr-think-ODRA
- tm-CACTUS, tm-MAGNET, tm-MIRROR, tm-SQP-QWEN
- wor-wot-MIRROR, wor-wot-SQP, wor-wot-SQP-QWEN

Not affected: `*-ODRA-G2C`, saved with transformers 4.57.2, which has a top-level `rope_theta`.

## Evidence (2026-10-16)
- **MIRROR wor on G2C test:**
  - Served as-is, CTRS mean was 1.28: 93/150 sessions had "Hi" turns, 5 hit context errors, 14.6 words/turn.
  - With the view, CTRS mean was 4.37: 0 "Hi" turns, 150/150 sessions, 24.2 words/turn.
  - Outputs are in `/outs/local/cross_dataset/*MIRROR-g2c_test{,-ropefix}`.
- **A/B replay on identical contexts:** per-token NLL of healthy replies was about 6.5 as-is vs 0.7 fixed, from about 20 messages on.

## Comparability
Keep one serving stack per comparison table. Upgrading back to vLLM 0.21 + transformers 5 also fixes this, but rows
served on 0.18.1 would then need re-running.
