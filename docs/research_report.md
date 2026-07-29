# Resume Intelligence LLM - Technical Research Report

## Objective

I need to replace GPT-4 Mini with an open-source model for resume parsing, candidate evaluation, and backend API serving. The target deployment pattern is local or private-cloud inference with strict JSON outputs.

## Candidate Models Compared

| Model | Params | Context Length | License | Typical Single-GPU Inference Footprint (4-bit) | Notes |
|---|---:|---:|---|---|---|
| Qwen2.5-1.5B-Instruct | 1.5B | 32K | Apache 2.0 (Qwen family open license terms) | ~2-3 GB VRAM | Strong instruction following for size class, cost-efficient |
| Qwen2.5-3B-Instruct | 3B | 32K | Apache 2.0 (Qwen family open license terms) | ~4-6 GB VRAM | Better reasoning/structure consistency than 1.5B |
| Llama 3.2 3B Instruct | 3B | 128K (variant dependent) | Llama community license | ~5-7 GB VRAM | Excellent ecosystem, license restrictions for some enterprise use-cases |
| Gemma 2 2B/9B Instruct | 2B / 9B | 8K-32K (variant dependent) | Gemma license | ~3-5 GB (2B), ~10-14 GB (9B) | Good safety tuning, 9B quality is strong but heavier |
| Phi-3.5 Mini Instruct | ~3.8B | 128K (variant dependent) | MIT-style (check exact model card) | ~5-8 GB VRAM | Very strong compact reasoning and coding behavior |
| Mistral 7B Instruct (v0.3 class) | 7B | 32K | Apache 2.0 | ~10-14 GB VRAM | Strong generation quality, higher infra cost |

Notes:
- Exact context length and license terms must be validated against the specific model card revision in your registry.
- VRAM estimates vary by framework (Transformers/vLLM), KV cache usage, batch size, and max sequence length.

## Hardware Considerations

### Development and Evaluation

- CPU-only smoke tests: possible for API logic, not practical for full LLM throughput.
- Minimum practical GPU for Qwen2.5-1.5B 4-bit: 6 GB VRAM.
- Comfortable GPU for Qwen2.5-3B 4-bit plus moderate context: 8-12 GB VRAM.
- Fine-tuning with QLoRA:
  - 1.5B: 12-16 GB VRAM preferred.
  - 3B: 16-24 GB VRAM preferred.

### Production Serving

- Low-latency single-tenant API for 1.5B can run on one T4/L4 class GPU.
- Multi-tenant or high-concurrency workloads should use request batching and async worker pools.
- For strict structured output reliability, reserve compute for re-try logic and post-validation.

## Structured Resume Parsing Fit

### Qwen2.5 Family

Pros:
- Strong instruction adherence at small parameter sizes.
- Good multilingual parsing behavior.
- Effective with JSON-first prompts and low-temperature decoding.
- Efficient cost-performance for private deployment.

Cons:
- Smaller variants may still hallucinate sparse fields under noisy OCR text.
- Requires schema-constrained post-processing for enterprise reliability.

### Llama 3.2

Pros:
- High-quality instruction and broad tooling support.
- Long context variants can help with very large CVs and portfolio text.

Cons:
- License constraints may impact some commercial deployment paths.
- Larger memory use compared with compact alternatives at similar quality tiers.

### Gemma

Pros:
- Good safety profile and robust short-form instruction handling.
- Strong quality in larger variants.

Cons:
- Smaller variants may underperform on complex nested extraction.
- Context limits and throughput vary by variant.

### Phi-3.5

Pros:
- Strong compact reasoning and extraction reliability.
- Often competitive with larger models in structured tasks.

Cons:
- Behavior can be prompt-sensitive for strict schema outputs.
- Requires careful evaluation for multilingual CV edge cases.

### Mistral 7B

Pros:
- Strong general generation quality and consistency.
- Good option when higher extraction quality is needed.

Cons:
- Higher infra cost and slower latency than 1.5B-3B options.
- May be excessive if resume parsing is mostly deterministic.

## Recommendation

### Primary Model Choice

- Start with Qwen2.5-1.5B-Instruct for baseline deployment and rapid iteration.
- Keep Qwen2.5-3B-Instruct as quality-upgrade fallback where extraction recall is below target.

### Why This Choice

- Best cost-to-quality trade-off for structured extraction with private hosting.
- Supports lightweight QLoRA fine-tuning for domain adaptation.
- Practical VRAM profile for both pilot and production rollout.

## Evaluation Plan

Use a reproducible evaluation suite with:

- JSON Syntax Validity Score: ratio of parseable outputs.
- Schema Precision/Recall: field-level extraction correctness.
- Hallucination Score: values not grounded in source text.
- Regression Testing: block deployments when critical metrics degrade.

Target release thresholds (initial):

- JSON validity >= 0.98
- Schema precision >= 0.92
- Schema recall >= 0.90
- Hallucination rate <= 0.08

## Risk Register

- OCR noise can reduce extraction recall on phone numbers, dates, and institutions.
- Long resumes may require chunking and merge logic.
- Resume domain drift (new role titles/skills) requires periodic data refresh.
- Inference latency under load requires queueing and autoscaling policy.

## Final Decision

Proceed with:

1. Qwen2.5-1.5B-Instruct + QLoRA domain tuning as default path.
2. Evaluation-gated promotion flow.
3. Optional escalation route to Qwen2.5-3B-Instruct for hard samples.
