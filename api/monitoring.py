"""Metricas de requests em memoria e middleware."""

from collections import Counter
from datetime import datetime
from math import ceil
from time import perf_counter

from starlette.middleware.base import BaseHTTPMiddleware


class MetricsStore:
    def __init__(self):
        self.records: list[dict] = []

    def add(self, record: dict):
        self.records.append(record)

    def snapshot(self) -> dict:
        response_times = [record["response_time_ms"] for record in self.records]
        requests_by_endpoint = Counter(record["path"] for record in self.records)
        avg_response_time_ms = (
            sum(response_times) / len(response_times) if response_times else 0.0
        )
        p95_response_time_ms = 0.0

        if response_times:
            sorted_times = sorted(response_times)
            p95_index = ceil(len(sorted_times) * 0.95) - 1
            p95_response_time_ms = sorted_times[p95_index]

        return {
            "total_requests": len(self.records),
            "avg_response_time_ms": float(avg_response_time_ms),
            "p95_response_time_ms": float(p95_response_time_ms),
            "errors": sum(1 for record in self.records if record["status_code"] >= 400),
            "requests_by_endpoint": dict(requests_by_endpoint),
        }


metrics_store = MetricsStore()


class MetricsMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        start = perf_counter()
        status_code = 500

        try:
            response = await call_next(request)
            status_code = response.status_code
            return response
        finally:
            elapsed_ms = (perf_counter() - start) * 1000
            metrics_store.add(
                {
                    "timestamp": datetime.utcnow(),
                    "path": request.url.path,
                    "method": request.method,
                    "status_code": status_code,
                    "response_time_ms": elapsed_ms,
                }
            )
