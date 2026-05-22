import json
import sys
from pathlib import Path

from utils.supabase import get_supabase_client


def main() -> int:
    if len(sys.argv) != 2:
        print("Usage: myenv/bin/python export_extraction_result.py <job_id>")
        return 1

    job_id = "8da5d044-c89d-45aa-ac67-77f37eb1d49e"
    client = get_supabase_client()
    response = (
        client.table("jobs")
        .select("job_id,status,error_message,extraction_result")
        .eq("job_id", job_id)
        .limit(1)
        .execute()
    )

    if not response.data:
        print(f"Job not found: {job_id}")
        return 1

    job = response.data[0]
    output_path = Path(f"{job_id}.extraction_result.json")
    output_payload = {
        "job_id": job["job_id"],
        "status": job.get("status"),
        "error_message": job.get("error_message"),
        "extraction_result": job.get("extraction_result"),
    }
    output_path.write_text(json.dumps(output_payload, indent=2), encoding="utf-8")
    markdown_path = Path(f"{job_id}.extraction_result.md")

    extraction_result = job.get("extraction_result") or {}
    structured_text = extraction_result.get("structured_text")
    if structured_text:
        markdown_path.write_text(structured_text, encoding="utf-8")
    else:
        markdown_path.write_text("# Extraction Result\n\nNo structured text available.\n", encoding="utf-8")

    print(output_path)
    print(markdown_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
