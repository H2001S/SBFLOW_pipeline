from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from fastapi import UploadFile

from utils.config import get_settings
from utils.supabase import get_supabase_client


async def upload_to_supabase_storage(file: UploadFile) -> dict:
    payload = await file.read()
    result = upload_bytes_to_supabase_storage(
        payload=payload,
        filename=file.filename or "upload.bin",
        content_type=file.content_type,
    )
    await file.seek(0)
    return result


def upload_bytes_to_supabase_storage(
    *,
    payload: bytes,
    filename: str,
    prefix: str | None = None,
    content_type: str | None = None,
) -> dict:
    settings = get_settings()
    client = get_supabase_client()

    extension = Path(filename or "upload.bin").suffix
    date_prefix = datetime.now(UTC).strftime("%Y/%m/%d")
    prefix_path = f"{prefix.strip('/')}/" if prefix else ""
    object_name = f"{prefix_path}{date_prefix}/{uuid4()}{extension}"

    file_options: dict[str, object] = {
        "cache-control": "3600",
        "upsert": False,
    }
    if content_type:
        file_options["content-type"] = content_type

    bucket = client.storage.from_(settings.supabase_storage_bucket)
    result = bucket.upload(
        path=object_name,
        file=payload,
        file_options=file_options,
    )
    signed_url = None
    try:
        signed_response = bucket.create_signed_url(
            path=object_name,
            expires_in=settings.supabase_signed_url_ttl,
        )
        signed_url = signed_response.signedURL or signed_response.signedUrl
    except Exception:
        signed_url = None

    return {
        "storage_path": object_name,
        "upload": result,
        "signed_url": signed_url,
        "mime_type": content_type,
    }
