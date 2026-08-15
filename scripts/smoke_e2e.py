"""End-to-end smoke: upload PDF -> quick-mode generation -> poll -> PDF check.

Hits the running FastAPI server on http://127.0.0.1:8000.
"""

import sys
import time

import httpx

BASE = "http://127.0.0.1:8000"
PDF = r"E:\scholar-agent\examples\test_paper.pdf"


def main() -> None:
    with httpx.Client(base_url=BASE, timeout=600) as c:
        for _ in range(60):
            try:
                h = c.get("/api/health")
                if h.status_code == 200:
                    print("health:", h.json())
                    break
            except httpx.HTTPError:
                pass
            time.sleep(2)
        else:
            print("server never became ready")
            sys.exit(1)

        r = c.post(
            "/api/documents",
            files={"file": ("test_paper.pdf", open(PDF, "rb"), "application/pdf")},
        )
        r.raise_for_status()
        doc = r.json()
        print("uploaded:", {k: doc[k] for k in ("doc_id", "backend", "chunks")})

        r = c.post("/api/generate", json={"doc_id": doc["doc_id"], "instructions": ""})
        r.raise_for_status()
        task_id = r.json()["task_id"]
        print("task:", task_id)

        last = 0.0
        while True:
            time.sleep(5)
            st = c.get(f"/api/tasks/{task_id}").json()
            events = st.get("events") or []
            if time.time() - last > 15 and events:
                ev = events[-1]
                print("  ...", st["status"], "|", ev.get("event"), str(ev.get("data"))[:100])
                last = time.time()
            if st["status"] in ("success", "failed"):
                break

        print("final status:", st["status"])
        if st.get("error"):
            print("error:", st["error"])
            sys.exit(1)
        print("result:", st.get("result"))
        r = c.get(f"/api/tasks/{task_id}/pdf")
        print("pdf download:", r.status_code, len(r.content), "bytes")


if __name__ == "__main__":
    main()
