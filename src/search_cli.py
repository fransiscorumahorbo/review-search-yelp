from collections import defaultdict
from typing import Dict, List, Tuple

from pymongo import MongoClient
from sentence_transformers import SentenceTransformer
from pymilvus import connections, Collection

from .config import (
    MONGO_URI, MONGO_DB,
    MILVUS_HOST, MILVUS_PORT, MILVUS_COLLECTION,
    EMBED_MODEL
)


def main():
    # Mongo
    mongo = MongoClient(MONGO_URI)
    db = mongo[MONGO_DB]
    col_reviews = db["reviews"]
    col_businesses = db["businesses"]

    # Milvus
    connections.connect(alias="default", host=MILVUS_HOST, port=MILVUS_PORT)
    milvus_col = Collection(MILVUS_COLLECTION)
    milvus_col.load()

    model = SentenceTransformer(EMBED_MODEL)

    print("=== ReviewSearch (Yelp) ===")
    print("Tippe eine Suche (oder 'exit' zum Beenden)\n")

    while True:
        q = input("Query> ").strip()
        if not q:
            continue
        if q.lower() in {"exit", "quit"}:
            break

        q_vec = model.encode([q], normalize_embeddings=True)

        # TopK Reviews suchen
        top_k = 50
        search_params = {"metric_type": "IP", "params": {"ef": 128}}

        res = milvus_col.search(
            data=q_vec,
            anns_field="embedding",
            param=search_params,
            limit=top_k,
            output_fields=["review_id", "business_id", "stars"],
        )[0]

        hits = []
        for hit in res:
            rid = hit.entity.get("review_id")
            bid = hit.entity.get("business_id")
            score = float(hit.score)
            hits.append((rid, bid, score))

        # Business ranking: best score pro business + top reviews sammeln
        biz_best: Dict[str, float] = {}
        biz_reviews: Dict[str, List[Tuple[str, float]]] = defaultdict(list)

        for rid, bid, score in hits:
            if bid not in biz_best or score > biz_best[bid]:
                biz_best[bid] = score
            biz_reviews[bid].append((rid, score))

        ranked_biz = sorted(biz_best.items(), key=lambda x: x[1], reverse=True)[:5]

        if not ranked_biz:
            print("Keine Treffer.\n")
            continue

        # Für Ausgabe: Businessdaten + passende Reviews nachladen
        print("\nTop Vorschläge:\n")
        for i, (bid, best_score) in enumerate(ranked_biz, start=1):
            biz = col_businesses.find_one({"business_id": bid}, {"name": 1, "stars": 1, "review_count": 1, "city": 1, "state": 1})
            name = (biz or {}).get("name", "Unknown")
            stars = (biz or {}).get("stars", "?")
            review_count = (biz or {}).get("review_count", "?")
            city = (biz or {}).get("city", "")
            state = (biz or {}).get("state", "")

            print(f"{i}) {name}  |  ⭐ {stars}  | reviews: {review_count}  | {city}, {state}  | score: {best_score:.3f}")

            # Top 2 Review-Snippets als Begründung
            top_reviews = sorted(biz_reviews[bid], key=lambda x: x[1], reverse=True)[:2]
            review_ids = [rid for rid, _ in top_reviews]
            for r in col_reviews.find({"review_id": {"$in": review_ids}}, {"review_id": 1, "stars": 1, "text_short": 1}):
                snippet = (r.get("text_short") or "").replace("\n", " ").strip()
                if len(snippet) > 260:
                    snippet = snippet[:260] + "..."
                print(f"   - ({r.get('stars','?')} ⭐) {snippet}")
            print()

        print("-" * 60 + "\n")


if __name__ == "__main__":
    main()