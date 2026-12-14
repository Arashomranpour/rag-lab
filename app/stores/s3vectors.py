"""Amazon S3 Vectors adapter (boto3 `s3vectors`). Text stays in the docstore; vectors carry tenant metadata."""

from __future__ import annotations

from app.models import Chunk, Hit


class S3VectorsStore:
    name = "s3vectors"

    def __init__(self, embedder, bucket: str | None, index: str):
        import boto3

        if not bucket:
            raise ValueError("S3VECTORS_BUCKET is not set")
        self.e, self.bucket, self.index = embedder, bucket, index
        self.c = boto3.client("s3vectors")

    def add(self, chunks: list[Chunk]) -> None:
        for i in range(0, len(chunks), 200):
            batch = chunks[i : i + 200]
            vecs = self.e.embed([c.text for c in batch])
            self.c.put_vectors(
                vectorBucketName=self.bucket,
                indexName=self.index,
                vectors=[
                    {"key": c.id, "data": {"float32": v.tolist()}, "metadata": {"tenant": c.tenant, "doc_id": c.doc_id}}
                    for c, v in zip(batch, vecs, strict=False)
                ],
            )

    def search(self, query: str, k: int, tenant: str) -> list[Hit]:
        r = self.c.query_vectors(
            vectorBucketName=self.bucket,
            indexName=self.index,
            queryVector={"float32": self.e.embed([query])[0].tolist()},
            topK=k,
            filter={"tenant": tenant},
            returnDistance=True,
        )
        return [Hit(v["key"], 1.0 - float(v.get("distance", 0.0)), "vector") for v in r.get("vectors", [])]

    def reset(self, tenant: str) -> None:
        keys, token = [], None
        while True:
            kw = {"vectorBucketName": self.bucket, "indexName": self.index, "returnMetadata": True}
            if token:
                kw["nextToken"] = token
            r = self.c.list_vectors(**kw)
            keys += [v["key"] for v in r.get("vectors", []) if v.get("metadata", {}).get("tenant") == tenant]
            token = r.get("nextToken")
            if not token:
                break
        for i in range(0, len(keys), 500):
            self.c.delete_vectors(vectorBucketName=self.bucket, indexName=self.index, keys=keys[i : i + 500])
