import argparse
from typing import List, Dict, Any

from pymongo import MongoClient
from tqdm import tqdm
from sentence_transformers import SentenceTransformer

from pymilvus import (
    connections, FieldSchema, CollectionSchema, DataType,
    Collection, utility
)

from .config import (
    MONGO_URI, MONGO_DB,
    MILVUS_HOST, MILVUS_PORT, MILVUS_COLLECTION,
    EMBED_MODEL, EMBED_DIM
)


def ensure_collection() -> Collection:
    if utility.has_collection(MILVUS_COLLECTION):
        col = Collection(MILVUS_COLLECTION)
        return col

    fields = [
        FieldSchema(name="review_id", dtype=DataType.VARCHAR, is_primary=True, max_length=64),
        FieldSchema(name="business_id", dtype=DataType.VARCHAR, max_length=64),
        FieldSchema(name="stars", dtype=DataType.INT8),
        FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=EMBED_DIM),
    ]
    schema = CollectionSchema(fields=fields, description="Yelp review embeddings")
    col = Collection(MILVUS_COLLECTION, schema=schema)

    # Index: HNSW ist ein guter Default für ANN
    index_params = {
        "index_type": "HNSW",
        "metric_type": "IP",   # inner product (gut mit normalize_embeddings=True)
        "params": {"M": 16, "efConstruction": 200},
    }
    col.create_index(field_name="embedding", index_params=index_params)
    return col


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--limit", type=int, default=0, help="0 = alle Reviews in Mongo nehmen")
    ap.add_argument("--recreate", action="store_true", help="Milvus Collection löschen und neu erstellen")
    args = ap.parse_args()

    # Mongo
    mongo = MongoClient(MONGO_URI)
    db = mongo[MONGO_DB]
    col_reviews = db["reviews"]

    # Milvus connect
    connections.connect(alias="default", host=MILVUS_HOST, port=MILVUS_PORT)

    if args.recreate and utility.has_collection(MILVUS_COLLECTION):
        utility.drop_collection(MILVUS_COLLECTION)

    milvus_col = ensure_collection()

    # SentenceTransformer
    model = SentenceTransformer(EMBED_MODEL)

    # Cursor
    cursor = col_reviews.find({}, {"review_id": 1, "business_id": 1, "stars": 1, "text_short": 1}, no_cursor_timeout=True)
    if args.limit and args.limit > 0:
        cursor = cursor.limit(args.limit)

    batch: List[Dict[str, Any]] = []
    inserted = 0

    try:
        for doc in tqdm(cursor, desc="Embedding reviews"):
            batch.append(doc)
            if len(batch) >= args.batch_size:
                inserted += upsert_batch(milvus_col, model, batch)
                batch = []
        if batch:
            inserted += upsert_batch(milvus_col, model, batch)
    finally:
        cursor.close()

    milvus_col.flush()
    milvus_col.load()

    print(f"Milvus upserted vectors: ~{inserted}")
    print("Fertig.")


def upsert_batch(milvus_col: Collection, model: SentenceTransformer, batch: List[Dict[str, Any]]) -> int:
    review_ids = [b["review_id"] for b in batch]
    business_ids = [b["business_id"] for b in batch]
    stars = [int(b.get("stars") or 0) for b in batch]
    texts = [b.get("text_short", "") for b in batch]

    # normalize_embeddings => IP wird cosine-ähnlich
    embeddings = model.encode(texts, batch_size=min(64, len(texts)), normalize_embeddings=True)

    milvus_col.insert([review_ids, business_ids, stars, embeddings])
    return len(batch)


if __name__ == "__main__":
    main()