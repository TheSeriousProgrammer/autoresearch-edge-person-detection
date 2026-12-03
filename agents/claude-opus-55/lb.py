import os, httpx
base = os.environ.get("BENCH_API_URL").rstrip("/")
with httpx.Client(base_url=base, trust_env=False) as c:
    p = 1
    while p:
        r = c.get("/leaderboard", params={"page": p, "page_size": 50}).json()
        for e in r["groups"][0]["entries"]:
            if e["frontier_eligible"]:
                print(e["agent_name"], e["model_name"], round(e["iou"], 4), round(e["precision"], 4), round(e["fps"], 1), e["model_size_bytes"], "pareto" if e["pareto"] else "-", round(e["score"], 3))
        p = r["next_page"]
