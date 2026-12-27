#!/usr/bin/env python3
"""Fixed-payload async load test for the Django fraud-scoring endpoint."""

import asyncio
import math
import os
import statistics
import time
import uuid

import httpx

URL = os.getenv("TARGET_URL", "http://127.0.0.1:8000/score")
CONCURRENCY = 50
TOTAL_REQUESTS = 500
WARMUP = 20

PAYLOAD = {
    "user_id": "benchmark-user",
    "amount": 100.0,
    **{f"V{index}": 0.0 for index in range(1, 29)},
}


def request_payload() -> dict:
    return {**PAYLOAD, "transaction_id": f"bench-{uuid.uuid4().hex}"}


async def one_request(
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
    latencies: list[float],
) -> None:
    async with semaphore:
        started = time.perf_counter()
        response = await client.post(URL, json=request_payload())
        response.raise_for_status()
        latencies.append((time.perf_counter() - started) * 1000)


def percentile(sorted_latencies: list[float], percentile_value: float) -> float:
    index = max(0, math.ceil(percentile_value * len(sorted_latencies)) - 1)
    return sorted_latencies[index]


async def main() -> None:
    semaphore = asyncio.Semaphore(CONCURRENCY)
    async with httpx.AsyncClient(timeout=10.0) as client:
        for _ in range(WARMUP):
            response = await client.post(URL, json=request_payload())
            response.raise_for_status()

        latencies: list[float] = []
        started = time.perf_counter()
        await asyncio.gather(
            *(
                one_request(client, semaphore, latencies)
                for _ in range(TOTAL_REQUESTS)
            )
        )
        elapsed = time.perf_counter() - started

    latencies.sort()
    print(
        f"n={TOTAL_REQUESTS} concurrency={CONCURRENCY} "
        f"rps={TOTAL_REQUESTS / elapsed:.1f} "
        f"p50={statistics.median(latencies):.1f}ms "
        f"p95={percentile(latencies, 0.95):.1f}ms "
        f"p99={percentile(latencies, 0.99):.1f}ms"
    )


if __name__ == "__main__":
    asyncio.run(main())
