-- Migration: Create chunks table for assembled chunk storage
-- Run this manually in your Supabase SQL editor

create table chunks (
    id uuid primary key default gen_random_uuid(),
    chunk_id text not null,
    document_id uuid not null references public.documents(document_id) on delete cascade,
    chunk_index int not null,
    semantic_unit text,
    page_start int,
    page_end int,
    heading_path jsonb default '[]',
    text text not null,
    char_count int,
    estimated_tokens int,
    has_tables boolean default false,
    has_images boolean default false,
    image_storage_paths jsonb default '[]',
    boundary_signals jsonb default '[]',
    split_reason text,
    block_ids jsonb default '[]',
    created_at timestamptz default now()
);

create index idx_chunks_document_id on chunks(document_id);
