Create JSON files here to capture expected planner behavior.

Example:

```json
{
  "0e37f7c1-9919-45d7-828a-553cc87ebe21": {
    "expected_profile": {
      "document_family": "technical_manual",
      "primary_driver": "section",
      "secondary_driver": "procedure_group"
    },
    "expected_split_after_block_ids": ["p4-b7", "p9-b3"],
    "must_keep_together": [
      ["p12-b4", "p12-b5"],
      ["p20-b1", "p20-b2", "p20-b3"]
    ]
  }
}
```

Use `must_keep_together` for tables, figures, or procedure steps that should remain in the same chunk.
