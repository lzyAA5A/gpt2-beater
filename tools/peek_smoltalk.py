"""Quick check: does smoltalk_all.jsonl contain short greeting-style conversations?"""
import json
import sys

path = sys.argv[1] if len(sys.argv) > 1 else r"F:\1231\chat-llm\data\corpus\smoltalk_all.jsonl"
hits = n = 0
with open(path, encoding="utf-8", errors="replace") as f:
    for line in f:
        n += 1
        if n % 5000 != 0 and hits >= 3:
            break
        try:
            d = json.loads(line)
        except Exception:
            continue
        m = d.get("messages") or []
        if len(m) < 2:
            continue
        u = m[0].get("content") or ""
        if len(u) <= 25 and any(w in u.lower() for w in ("hi", "hello", "hey")):
            hits += 1
            if hits <= 3:
                print("USER:", repr(u), "-> ASST:", repr(m[1].get("content"))[:140])
print("scanned", n, "lines; short greeting convs found:", hits)
