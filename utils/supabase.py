from functools import lru_cache

from supabase import AsyncClient, Client, acreate_client, create_client

from utils.config import get_settings


@lru_cache
def _supabase_credentials() -> tuple[str, str]:
    settings = get_settings()
    if not settings.supabase_url or not settings.supabase_key:
        raise RuntimeError("SUPABASE_URL and SUPABASE_KEY must be set before using Supabase")
    return settings.supabase_url, settings.supabase_key


@lru_cache
def get_supabase_client() -> Client:
    url, key = _supabase_credentials()
    return create_client(url, key)


_async_client: AsyncClient | None = None


async def get_supabase_realtime_client() -> AsyncClient:
    global _async_client
    if _async_client is None:
        url, key = _supabase_credentials()
        _async_client = await acreate_client(url, key)
    return _async_client
