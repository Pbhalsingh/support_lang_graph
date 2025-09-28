# In a new file: knowledge_base.py (V3 - Async with semantic search)
import aiosqlite, json, torch
import numpy as np
from sentence_transformers import SentenceTransformer, util
from typing import Optional
from models import DebugResult
import sys


DB_NAME = "debug_knowledge_vectors.db"
model = SentenceTransformer('all-MiniLM-L6-v2') # Choose a suitable model

async def init_db():
    async with aiosqlite.connect(DB_NAME) as conn:
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS knowledge (
                error_message TEXT PRIMARY KEY,
                embedding BLOB NOT NULL,
                debug_result TEXT NOT NULL
            );
        """)
        await conn.commit()

async def store_knowledge(error_msg: str, debug_result: DebugResult):
    # Encode the error message to a vector (embedding)
    embedding = model.encode(error_msg, convert_to_tensor=True).numpy().tobytes()
    async with aiosqlite.connect(DB_NAME) as conn:
        debug_json = json.dumps(debug_result.model_dump())
        await conn.execute("INSERT OR REPLACE INTO knowledge (error_message, embedding, debug_result) VALUES (?, ?, ?)",
                         (error_msg, embedding, debug_json))
        await conn.commit()

    print(f"Stored knowledge for error message: {error_msg}" ,file=sys.stderr, flush=True)

async def lookup_knowledge(query_error_msg: str) -> Optional[DebugResult]:
    query_embedding = model.encode(query_error_msg, convert_to_tensor=True)
    async with aiosqlite.connect(DB_NAME) as conn:
        # Retrieve all stored embeddings
        cursor = await conn.execute("SELECT embedding, debug_result FROM knowledge")
        rows = await cursor.fetchall()
        
        if not rows:
            return None
        
        # Convert blobs back to tensors
        # FIX: Use np.frombuffer(row[0], dtype=np.float32) to convert bytes back to np.ndarray
        corpus_embeddings = torch.stack([
            torch.from_numpy(np.frombuffer(row[0], dtype=np.float32)) 
            for row in rows
        ])

        
        # Calculate cosine similarity and find the most similar one
        cosine_scores = util.cos_sim(query_embedding, corpus_embeddings)[0]

        best_match_score, best_match_index = torch.max(cosine_scores, dim=0)

        print(f"Best match score: {best_match_score:.4f}")



        
        # We must set a similarity threshold
        # A good starting point is > 0.8
        if best_match_score > 0.8:
            debug_json = rows[best_match_index][1]
            data = json.loads(debug_json)
            print(f"Found a similar error with score: {best_match_score:.4f}",file=sys.stderr, flush=True)
            return DebugResult(**data)
    return None