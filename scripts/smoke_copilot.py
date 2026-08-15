"""Smoke test: Copilot session + SSE chat stream.

Creates a session, sends one message asking the agent to search the library,
and prints the SSE event types as they arrive.
"""

import json
import time

import httpx

BASE = "http://127.0.0.1:8000"
PDF = r"E:\scholar-agent\examples\test_paper.pdf"


def main() -> None:
    with httpx.Client(base_url=BASE, timeout=600) as c:
        for _ in range(60):
            try:
                if c.get("/api/health").status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            time.sleep(2)

        docs = c.get("/api/documents").json().get("documents", [])
        if not docs:
            r = c.post(
                "/api/documents",
                files={"file": ("test_paper.pdf", open(PDF, "rb"), "application/pdf")},
            )
            r.raise_for_status()
            print("uploaded:", r.json()["doc_id"], r.json()["chunks"], "chunks")
        else:
            print("library already has", len(docs), "document(s)")

        sid = c.post("/api/sessions").json()["session_id"]
        print("session:", sid)

        seen: list[str] = []
        with c.stream(
            "POST",
            f"/api/sessions/{sid}/chat",
            json={"message": "Search the library for low-rank matrix recovery results and summarize in 2 sentences. Do not write a document."},
        ) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line.startswith("data: "):
                    continue
                ev = json.loads(line[6:])
                t = ev.get("type", "?")
                seen.append(t)
                payload = ev.get("data", ev.get("content", ""))
                print(f"[{t}] {str(payload)[:150]}")

        print("\nevent types seen:", sorted(set(seen)))
        assert seen, "no SSE events received"
        print("copilot SSE OK")


if __name__ == "__main__":
    main()
