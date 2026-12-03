"""Test the retriever from the terminal (no chatbot yet).

    python try_search.py seecs "Sohail sir ka assignment 5 ghante late hogaya"
    python try_search.py s3h "can I submit my assignment late?"
"""
import sys
from core.retriever import search

if len(sys.argv) < 3:
    sys.exit('Usage: python try_search.py <school> "<question>"')

r = search(sys.argv[2], sys.argv[1].lower())
print(f"\nQuestion     : {r['question']}")
print(f"Search query : {r['search_query']}")
print(f"Top score    : {r['top_score']:.2f}  ->  {'FOUND' if r['found'] else 'NOT FOUND (fallback mode)'}\n")
for i, h in enumerate(r["hits"], 1):
    snippet = " ".join(h["text"].split())[:160]
    print(f"{i}. [{h['score']:.2f}] {h['school']} | {h['source']} p.{h['page']}\n   {snippet}\n")