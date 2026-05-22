-- Migration: Add image_descriptions and vision_enriched columns to chunks table
-- Run this manually in your Supabase SQL editor

alter table chunks
    add column image_descriptions jsonb not null default '{}';

alter table chunks
    add column vision_enriched boolean not null default false;
