Chunk-plan evaluation lives here.

Use `evaluate_chunk_plans.py` against one or more trace folders:

```bash
myenv/bin/python evaluate_chunk_plans.py run_traces
myenv/bin/python evaluate_chunk_plans.py run_traces/0e37f7c1-9919-45d7-828a-553cc87ebe21
myenv/bin/python evaluate_chunk_plans.py run_traces --gold-set evaluation/gold_sets/sample.json
```

Recommended workflow:

1. Run `/ingest`.
2. Inspect `run_traces/<job_id>/document_structure.json`, `strategy.json`, and `chunk_plan.json`.
3. Add gold expectations for representative documents in `evaluation/gold_sets/`.
4. Re-run the evaluator after planner changes.

Gold-set keys should match the trace directory name or job id.
Supported fields per gold entry:

- `expected_profile.document_family`
- `expected_profile.primary_driver`
- `expected_profile.secondary_driver`
- `expected_split_after_block_ids`
- `must_keep_together`
