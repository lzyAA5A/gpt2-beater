"""下载 Project Gutenberg 英文小说文本（补 LAMBADA/叙事域）。

用法: python tools/dl_gutenberg.py [max_books] [out_MB_target]
  * 从 data/pg_catalog.csv 选 Language=en, Type=Text 的书
  * 优先 Bookshelves/Subjects 里带 Fiction / Novel / Stories 的（LAMBADA 是小说段落）
  * 下 https://www.gutenberg.org/cache/epub/{id}/pg{id}.txt
  * 去掉 PG 的 *** START/END OF THE PROJECT GUTENBERG EBOOK *** 头尾
  * 存 data/gut/{id}.txt，已存在则跳过（可断点续跑）
"""
import csv
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request

BASE = r"F:\1231\gpt2-beater"
OUT = os.path.join(BASE, "data", "gut")
CAT = os.path.join(BASE, "data", "pg_catalog.csv")
UA = {"User-Agent": "Mozilla/5.0 (research corpus build)"}
FIC = re.compile(r"fiction|novel|stor(y|ies)|romance|tales|adventure", re.I)
START = re.compile(r"\*\*\*\s*START OF (THE )?PROJECT GUTENBERG EBOOK.*", re.I)
END = re.compile(r"\*\*\*\s*END OF (THE )?PROJECT GUTENBERG EBOOK.*", re.I)

MAX_BOOKS = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
TARGET_BYTES = int(sys.argv[2]) * 1024 * 1024 if len(sys.argv) > 2 else 1500 * 1024 * 1024
WORKERS = int(sys.argv[3]) if len(sys.argv) > 3 else 6

os.makedirs(OUT, exist_ok=True)
rows = list(csv.DictReader(open(CAT, encoding="utf-8", errors="replace")))
cand = []
for r in rows:
    if (r.get("Type") or "").strip() != "Text":
        continue
    lang = (r.get("Language") or "")
    if not lang.startswith("en"):
        continue
    blob = (r.get("Bookshelves") or "") + " " + (r.get("Subjects") or "")
    score = 2 if FIC.search(blob) else (1 if "Fiction" in blob else 0)
    try:
        eid = int(r["Text#"])
    except Exception:
        continue
    if eid <= 0:
        continue
    cand.append((score, eid, (r.get("Title") or "")[:60]))
cand.sort(key=lambda t: (-t[0], t[1]))
cand = cand[:MAX_BOOKS]
print(f"candidates={len(cand)} (fiction-first); existing files={len(os.listdir(OUT))}", flush=True)

lock = threading.Lock()
done = 0
bytes_got = 0
t0 = time.time()


def clean(txt):
    m = START.search(txt)
    if m:
        txt = txt[m.end():]
    m = END.search(txt)
    if m:
        txt = txt[:m.start()]
    return txt.strip() + "\n"


def work(items):
    global done, bytes_got
    for score, eid, title in items:
        path = os.path.join(OUT, f"{eid}.txt")
        if os.path.exists(path) and os.path.getsize(path) > 2000:
            with lock:
                done += 1
                bytes_got += os.path.getsize(path)
            continue
        if bytes_got >= TARGET_BYTES:
            return
        url = f"https://www.gutenberg.org/cache/epub/{eid}/pg{eid}.txt"
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, headers=UA)
                with urllib.request.urlopen(req, timeout=45) as resp:
                    raw = resp.read()
                txt = raw.decode("utf-8", errors="replace")
                txt = clean(txt)
                if len(txt) < 5000:
                    break
                with open(path, "w", encoding="utf-8") as f:
                    f.write(txt)
                with lock:
                    done += 1
                    bytes_got += len(txt.encode())
                break
            except urllib.error.HTTPError as e:
                if e.code in (403, 429):
                    time.sleep(3 + attempt * 4)
                else:
                    break
            except Exception:
                time.sleep(1 + attempt)
        if done % 100 == 0 and done:
            print(f"  got {done} books {bytes_got/1e6:.0f} MB ({time.time()-t0:.0f}s)", flush=True)


# 交错分配，保证 fiction-first 的顺序
chunks = [cand[i::WORKERS] for i in range(WORKERS)]
ths = [threading.Thread(target=work, args=(c,)) for c in chunks]
for t in ths:
    t.start()
for t in ths:
    t.join()
n = len(os.listdir(OUT))
tot = sum(os.path.getsize(os.path.join(OUT, f)) for f in os.listdir(OUT))
print(f"DONE books={n} total={tot/1e6:.1f} MB in {time.time()-t0:.0f}s", flush=True)
