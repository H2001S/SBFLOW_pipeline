

# import asyncio
# from uuid import UUID
# from models.retrieval import ReformulatedQuery
# from services.retriever.search import hybrid_search
# from services.retriever.reranking import rerank_chunks

# async def main():
#     reformulated = ReformulatedQuery(
#         type="single",
#         reformulated_query="How do I set up the extender for the first time using the WPS button method?",
#         intent="procedure",
#         language="en",
#     )
    
#     raw = await hybrid_search(
#         reformulated=reformulated,
#         client_id="hech_1223",
#         copilot_id="copilot_chunk test",
#         document_ids=["43434210-a557-42bb-979f-74713a59df84"],
#     )
    
#     print("=== BEFORE RERANK (top 5) ===")
#     for i, c in enumerate(raw[:5]):
#         print(f"#{i+1} chunk_index={c.chunk_index} rrf={c.rrf_score:.3f} intent={c.primary_intent}")
#         print(f"   section: {' > '.join(c.section_hierarchy)}")
#         print(f"   text: {c.text[:150]}")
#         print()
    
#     reranked = await rerank_chunks(reformulated=reformulated, chunks=raw)
    
#     print("=== AFTER RERANK (top 7) ===")
#     for i, c in enumerate(reranked):
#         print(f"#{i+1} chunk_index={c.chunk_index} rerank={c.rerank_score:.3f} boosted={c.boosted_score:.3f} intent={c.primary_intent} has_proc={c.has_procedure}")
#         print(f"   section: {' > '.join(c.section_hierarchy)}")
#         print(f"   text: {c.text[:150]}")
#         print()

# asyncio.run(main())

# # import asyncio
# # from uuid import UUID
# # from models.retrieval import ReformulatedQuery
# # from services.retriever.search import hybrid_search

# # async def main():
# #     reformulated = ReformulatedQuery(
# #         type="single",
# #         reformulated_query="How do I configure the extender via WPS?",
# #         intent="procedure",
# #         language="en",
# #     )
# #     raw = await hybrid_search(
# #         reformulated=reformulated,
# #         client_id="hech_1223",
# #         copilot_id="copilot_chunk test",
# #         document_ids=["43434210-a557-42bb-979f-74713a59df84"],
# #     )
# #     for c in raw:
# #         if c.chunk_index in [18, 54]:
# #             print(f"=== chunk_index={c.chunk_index} ===")
# #             print(f"section_hierarchy: {c.section_hierarchy}")
# #             print(f"contextual_prefix: {c.contextual_prefix!r}")
# #             print(f"text: {c.text}")
# #             print()

# # asyncio.run(main())






# import asyncio
# from uuid import UUID, uuid4
# from models.conversation import ConversationHistory
# from models.retrieval import ReformulatedQuery
# from services.retriever.search import hybrid_search
# from services.retriever.reranking import rerank_chunks
# from services.retriever.expansion import expand_neighbors
# from services.retriever.assembly import assemble_context

# async def main():
#     reformulated = ReformulatedQuery(
#         type="single",
#         reformulated_query="How do I configure the extender via WPS?",
#         intent="procedure",
#         language="en",
#     )
#     raw = await hybrid_search(
#         reformulated=reformulated,
#         client_id="hech_1223",
#         copilot_id="copilot_chunk test",
#         document_ids=["a6ac8bb5-491f-4d50-8a5f-1bb66223488b"],
#     )
#     reranked = await rerank_chunks(reformulated=reformulated, chunks=raw)
#     expanded = await expand_neighbors(reformulated=reformulated, chunks=reranked)
#     context = assemble_context(
#         original_query="How do I configure the extender via WPS?",
#         reformulated=reformulated,
#         history=ConversationHistory(conversation_id=uuid4(), messages=[], truncated=False),
#         chunks=expanded,
#         document_ids=["a6ac8bb5-491f-4d50-8a5f-1bb66223488b"],
#     )
#     # Just show the documents block and one chunk
#     print(context.user_prompt)

# asyncio.run(main())


# import asyncio
# from uuid import UUID, uuid4
# from models.conversation import ConversationHistory
# from models.retrieval import ReformulatedQuery
# from services.retriever.search import hybrid_search
# from services.retriever.reranking import rerank_chunks
# from services.retriever.expansion import expand_neighbors
# from services.retriever.assembly import assemble_context
# from services.retriever.generation import generate_answer

# async def main():
#     queries = [
#         ("How do I configure the extender via WPS button?", "procedure"),
#         ("What is the operating temperature range?", "specification"),
#         ("How do I set up the extender for the first time?", "procedure"),
#     ]
    
#     for query, intent in queries:
#         print(f"\n{'='*70}")
#         print(f"QUERY: {query}")
#         print('='*70)
        
#         reformulated = ReformulatedQuery(
#             type="single",
#             reformulated_query=query,
#             intent=intent,
#             language="en",
#         )
#         history = ConversationHistory(conversation_id=uuid4(), messages=[], truncated=False)
        
#         raw = await hybrid_search(
#             reformulated=reformulated,
#             client_id="hech_1223",
#             copilot_id="copilot_chunk test",
#             document_ids=["a6ac8bb5-491f-4d50-8a5f-1bb66223488b"],
#         )
#         reranked = await rerank_chunks(reformulated=reformulated, chunks=raw)
#         expanded = await expand_neighbors(reformulated=reformulated, chunks=reranked)
#         context = assemble_context(
#             original_query=query,
#             reformulated=reformulated,
#             history=history,
#             chunks=expanded,
#             document_ids=["a6ac8bb5-491f-4d50-8a5f-1bb66223488b"],
#         )
#         answer = await generate_answer(context)
        
#         print(f"\n--- ANSWER ---")
#         print(answer.answer)
#         print(f"\n--- CITATIONS ({len(answer.citations)}) ---")
#         for i, cit in enumerate(answer.citations, 1):
#             section = cit.section or "(no section)"
#             print(f"  [{i}] {cit.document_name} | p.{cit.page} | {section}")

# asyncio.run(main())


# import asyncio
# from uuid import UUID
# from models.retrieval import ReformulatedQuery
# from services.retriever.search import hybrid_search

# async def main():
#     reformulated = ReformulatedQuery(
#         type="single",
#         reformulated_query="SRB-1-81",
#         intent="reference",
#         language="en",
#     )
#     results = await hybrid_search(
#         reformulated=reformulated,
#         client_id="Sb-TT",
#         copilot_id="SB-TT-MAN",
#         document_ids=["5267a8ab-f217-47c0-859b-8de0caf15a0c"],
#     )
#     print(f"Got {len(results)} chunks")
#     for i, chunk in enumerate(results[:10]):
#         print(f"\n--- Chunk {i+1} (page {chunk.page_start}) ---")
#         print(chunk.text[:500])
#         print(f"...has SRB-1-81: {'SRB-1-81' in chunk.text}")

# asyncio.run(main())


import asyncio
from services.claude import reclassify_headings

result = asyncio.run(reclassify_headings([
    {"block_id": "p38-b0", "page_number": 38, "current_level": 2, "title": "Parameter settings Sensor/switch actuator, 1/1gang"},
    {"block_id": "p38-b1", "page_number": 38, "current_level": 2, "title": "Actuator settings"},
    {"block_id": "p38-b8", "page_number": 38, "current_level": 2, "title": "Sensor settings"},
    {"block_id": "p38-b11", "page_number": 38, "current_level": 2, "title": "Rocker settings"},
    {"block_id": "p38-b23", "page_number": 38, "current_level": 2, "title": "Parameter settings Sensor/switch actuator, 2/1gang"},
]))
print(result)