import argparse
import json
from pathlib import Path
from typing import Iterable, Dict, Any, List, Set

from pymongo import MongoClient, ASCENDING
from tqdm import tqdm

from .config import MONGO_URI, MONGO_DB


def read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def batched(iterable, batch_size: int):
    batch = []
    for item in iterable:
        batch.append(item)
        if len(batch) >= batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True, help="Ordner mit review.json + business.json")
    ap.add_argument("--max_reviews", type=int, default=100_000, help="Wie viele Reviews importieren")
    ap.add_argument("--max_chars", type=int, default=900, help="Reviewtext fürs Embedding kürzen")
    ap.add_argument("--drop", action="store_true", help="Collections vorher leeren")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    review_path = data_dir / "review.json"
    business_path = data_dir / "business.json"

    if not review_path.exists() or not business_path.exists():
        raise FileNotFoundError("review.json oder business.json nicht gefunden. Prüfe --data_dir.")

    client = MongoClient(MONGO_URI)
    db = client[MONGO_DB]
    col_reviews = db["reviews"]
    col_businesses = db["businesses"]

    if args.drop:
        col_reviews.drop()
        col_businesses.drop()

    # Indexe (damit Lookups später schnell sind)
    col_reviews.create_index([("review_id", ASCENDING)], unique=True)
    col_reviews.create_index([("business_id", ASCENDING)])
    col_businesses.create_index([("business_id", ASCENDING)], unique=True)

    # 1) Reviews importieren (Subset)
    business_ids: Set[str] = set()
    inserted = 0

    review_iter = read_jsonl(review_path)
    batch_docs: List[Dict[str, Any]] = []

    for r in tqdm(review_iter, desc="Import reviews", total=args.max_reviews):
        # Stop nach max_reviews
        if inserted >= args.max_reviews:
            break

        review_id = r.get("review_id")
        business_id = r.get("business_id")
        text = r.get("text", "")

        if not review_id or not business_id or not text:
            continue

        doc = {
            "review_id": review_id,
            "business_id": business_id,
            "stars": r.get("stars"),
            "date": r.get("date"),
            "useful": r.get("useful"),
            "text": text,
            "text_short": text[: args.max_chars],
        }
        batch_docs.append(doc)
        business_ids.add(business_id)
        inserted += 1

        if len(batch_docs) >= 1000:
            col_reviews.insert_many(batch_docs, ordered=False)
            batch_docs = []

    if batch_docs:
        col_reviews.insert_many(batch_docs, ordered=False)

    print(f"Reviews importiert: {col_reviews.count_documents({})} (Subset)")
    print(f"Eindeutige Business-IDs aus Reviews: {len(business_ids)}")

    # 2) Businesses importieren (nur die, die im Review-Subset vorkommen)
    biz_batch = []
    matched = 0

    for b in tqdm(read_jsonl(business_path), desc="Import businesses (needed only)"):
        bid = b.get("business_id")
        if bid in business_ids:
            doc = {
                "business_id": bid,
                "name": b.get("name"),
                "stars": b.get("stars"),
                "review_count": b.get("review_count"),
                "city": b.get("city"),
                "state": b.get("state"),
                "categories": b.get("categories"),
                "address": b.get("address"),
            }
            biz_batch.append(doc)
            matched += 1

            if len(biz_batch) >= 1000:
                col_businesses.insert_many(biz_batch, ordered=False)
                biz_batch = []

    if biz_batch:
        col_businesses.insert_many(biz_batch, ordered=False)

    print(f"Businesses importiert: {col_businesses.count_documents({})}")
    print("Fertig.")


if __name__ == "__main__":
    main()