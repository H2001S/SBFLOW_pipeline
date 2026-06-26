create extension if not exists pgcrypto;

insert into storage.buckets (id, name, public)
values ('documents', 'documents', false)
on conflict (id) do nothing;

create table if not exists public.jobs (
    job_id uuid primary key,
    client_id text,
    copilot_id text,
    goal_input jsonb,
    goal text,
    detected_format text,
    file_path text,
    document_id uuid,
    extraction_result jsonb,
    warnings jsonb not null default '[]'::jsonb,
    status text not null default 'queued'
        check (status in ('queued', 'processing', 'completed', 'failed')),
    progress integer not null default 0
        check (progress >= 0 and progress <= 100),
    quality_score numeric(5, 2),
    relevance_score numeric(5, 2),
    relevance_decision text
        check (relevance_decision in ('proceed', 'warn_wait', 'pause')),
    attempt integer not null default 0,
    error_message text,
    created_at timestamptz not null default timezone('utc', now()),
    completed_at timestamptz
);

create table if not exists public.documents (
    document_id uuid primary key default gen_random_uuid(),
    job_id uuid not null unique references public.jobs(job_id) on delete cascade,
    client_id text,
    copilot_id text,
    goal_input jsonb,
    goal text,
    name text,
    content_hash text,
    file_path text not null,
    detected_format text,
    parser text,
    page_count integer not null default 0,
    summary text,
    strategy jsonb,
    relevance_score numeric(5, 2),
    relevance_decision text
        check (relevance_decision in ('proceed', 'warn_wait', 'pause')),
    created_at timestamptz not null default timezone('utc', now()),
    updated_at timestamptz not null default timezone('utc', now())
);

alter table public.jobs add column if not exists goal_input jsonb;
alter table public.jobs add column if not exists goal text;
alter table public.jobs add column if not exists detected_format text;
alter table public.jobs add column if not exists file_path text;
alter table public.jobs add column if not exists document_id uuid;
alter table public.jobs add column if not exists extraction_result jsonb;
alter table public.jobs add column if not exists warnings jsonb not null default '[]'::jsonb;
alter table public.jobs add column if not exists relevance_score numeric(5, 2);
alter table public.jobs add column if not exists relevance_decision text;

alter table public.documents add column if not exists client_id text;
alter table public.documents add column if not exists copilot_id text;
alter table public.documents add column if not exists goal_input jsonb;
alter table public.documents add column if not exists goal text;
alter table public.documents add column if not exists file_path text;
alter table public.documents add column if not exists detected_format text;
alter table public.documents add column if not exists parser text;
alter table public.documents add column if not exists page_count integer not null default 0;
alter table public.documents add column if not exists summary text;
alter table public.documents add column if not exists strategy jsonb;
alter table public.documents add column if not exists relevance_score numeric(5, 2);
alter table public.documents add column if not exists relevance_decision text;
alter table public.documents add column if not exists updated_at timestamptz not null default timezone('utc', now());

create table if not exists public.chunks (
    id uuid primary key default gen_random_uuid(),
    chunk_id text not null,
    document_id uuid not null references public.documents(document_id) on delete cascade,
    chunk_index integer not null,
    semantic_unit text,
    page_start integer,
    page_end integer,
    heading_path jsonb not null default '[]'::jsonb,
    text text not null,
    char_count integer,
    estimated_tokens integer,
    has_tables boolean not null default false,
    has_images boolean not null default false,
    image_storage_paths jsonb not null default '[]'::jsonb,
    image_descriptions jsonb not null default '{}'::jsonb,
    vision_enriched boolean not null default false,
    boundary_signals jsonb not null default '[]'::jsonb,
    split_reason text,
    block_ids jsonb not null default '[]'::jsonb,
    contextual_prefix text not null default '',
    has_procedure boolean not null default false,
    has_warning boolean not null default false,
    has_specification boolean not null default false,
    primary_intent text not null default 'other',
    created_at timestamptz not null default timezone('utc', now())
);

alter table public.chunks add column if not exists image_descriptions jsonb not null default '{}'::jsonb;
alter table public.chunks add column if not exists vision_enriched boolean not null default false;
alter table public.chunks add column if not exists contextual_prefix text not null default '';
alter table public.chunks add column if not exists has_procedure boolean not null default false;
alter table public.chunks add column if not exists has_warning boolean not null default false;
alter table public.chunks add column if not exists has_specification boolean not null default false;
alter table public.chunks add column if not exists primary_intent text not null default 'other';

create index if not exists idx_chunks_document_id on public.chunks(document_id);
create index if not exists idx_chunks_primary_intent on public.chunks(primary_intent);
create index if not exists idx_chunks_document_intent on public.chunks(document_id, primary_intent);
create index if not exists idx_chunks_document_chunk_index on public.chunks(document_id, chunk_index);

-- name and content_hash on documents for display names and duplicate detection
alter table public.documents add column if not exists name text;
alter table public.documents add column if not exists content_hash text;

-- short_description on documents for retriever routing
alter table public.documents add column if not exists short_description text;

create table if not exists public.conversations (
    conversation_id uuid primary key default gen_random_uuid(),
    client_id text not null,
    copilot_id text not null,
    user_id text,
    title text,
    created_at timestamptz not null default timezone('utc', now()),
    updated_at timestamptz not null default timezone('utc', now())
);

create index if not exists idx_conversations_client_copilot
    on public.conversations(client_id, copilot_id);
create index if not exists idx_conversations_updated_at
    on public.conversations(updated_at desc);

create table if not exists public.messages (
    message_id uuid primary key default gen_random_uuid(),
    conversation_id uuid not null references public.conversations(conversation_id) on delete cascade,
    role text not null check (role in ('user', 'assistant')),
    content text not null,

    -- For assistant messages: trace what retrieval did
    reformulated_query text,
    query_intent text,
    routed_document_ids jsonb default '[]'::jsonb,
    retrieved_chunk_ids jsonb default '[]'::jsonb,
    citations jsonb default '[]'::jsonb,
    confidence text check (confidence in ('high', 'medium', 'low', 'none')),
    grounding_verified boolean,
    latency_ms integer,
    cost_usd numeric(10, 6),

    created_at timestamptz not null default timezone('utc', now())
);

create index if not exists idx_messages_conversation_id
    on public.messages(conversation_id, created_at);

alter table public.jobs enable row level security;
alter table public.documents enable row level security;
alter table public.chunks enable row level security;
alter table public.conversations enable row level security;
alter table public.messages enable row level security;

do $$
begin
    if not exists (
        select 1
        from pg_publication_tables
        where pubname = 'supabase_realtime'
          and schemaname = 'public'
          and tablename = 'jobs'
    ) then
        alter publication supabase_realtime add table public.jobs;
    end if;
end
$$;

do $$
begin
    if not exists (
        select 1
        from pg_policies
        where schemaname = 'public'
          and tablename = 'documents'
          and policyname = 'service-role-can-manage-documents'
    ) then
        create policy "service-role-can-manage-documents"
        on public.documents
        as permissive
        for all
        to service_role
        using (true)
        with check (true);
    end if;
end
$$;

do $$
begin
    if not exists (
        select 1
        from pg_policies
        where schemaname = 'public'
          and tablename = 'jobs'
          and policyname = 'service-role-can-manage-jobs'
    ) then
        create policy "service-role-can-manage-jobs"
        on public.jobs
        as permissive
        for all
        to service_role
        using (true)
        with check (true);
    end if;
end
$$;

do $$
begin
    if not exists (
        select 1
        from pg_policies
        where schemaname = 'public'
          and tablename = 'chunks'
          and policyname = 'service-role-can-manage-chunks'
    ) then
        create policy "service-role-can-manage-chunks"
        on public.chunks
        as permissive
        for all
        to service_role
        using (true)
        with check (true);
    end if;
end
$$;

-- ============================================================
-- Auth / tenancy tables
-- ============================================================

create table if not exists public.clients (
    client_id uuid primary key default gen_random_uuid(),
    name text not null,
    created_at timestamptz not null default timezone('utc', now())
);

create table if not exists public.profiles (
    id uuid primary key references auth.users(id) on delete cascade,
    client_id uuid not null references public.clients(client_id) on delete cascade,
    role text not null default 'member'
        check (role in ('owner', 'member')),
    email text,
    created_at timestamptz not null default timezone('utc', now())
);

create table if not exists public.copilots (
    copilot_id uuid primary key default gen_random_uuid(),
    client_id uuid not null references public.clients(client_id) on delete cascade,
    name text not null,
    created_at timestamptz not null default timezone('utc', now())
);

create index if not exists idx_profiles_client_id on public.profiles(client_id);
create index if not exists idx_copilots_client_id on public.copilots(client_id);

alter table public.clients enable row level security;
alter table public.profiles enable row level security;
alter table public.copilots enable row level security;

do $$
begin
    if not exists (
        select 1
        from pg_policies
        where schemaname = 'public'
          and tablename = 'clients'
          and policyname = 'service-role-can-manage-clients'
    ) then
        create policy "service-role-can-manage-clients"
        on public.clients
        as permissive
        for all
        to service_role
        using (true)
        with check (true);
    end if;
end
$$;

do $$
begin
    if not exists (
        select 1
        from pg_policies
        where schemaname = 'public'
          and tablename = 'profiles'
          and policyname = 'service-role-can-manage-profiles'
    ) then
        create policy "service-role-can-manage-profiles"
        on public.profiles
        as permissive
        for all
        to service_role
        using (true)
        with check (true);
    end if;
end
$$;

do $$
begin
    if not exists (
        select 1
        from pg_policies
        where schemaname = 'public'
          and tablename = 'copilots'
          and policyname = 'service-role-can-manage-copilots'
    ) then
        create policy "service-role-can-manage-copilots"
        on public.copilots
        as permissive
        for all
        to service_role
        using (true)
        with check (true);
    end if;
end
$$;
