"""构建第 4 轮（针对性补短）语料目录 data/tok4。

本轮要补的三个短板(来自独立评测):
  1) WikiText-103 自然排版版 BPB 输 GPT-2 1.79%  -> 多喂「自然排版维基」
  2) LAMBADA 输 7.6 分(小说段落猜末词)           -> 喂 Project Gutenberg 小说
     (评测文本全是小写+PTB 空格风格 -> 小说分 natural / ptb 两种风格)
  3) 自留 fineweb 只薄胜 +0.07%                  -> 多喂新的 fineweb-edu 分片
同时保留一部分 PTB 维基，守住官方 WikiText-103 的排版适配。

用法: python tools/make_tok4.py [--total 1100]
"""
import argparse
import glob
import os
import shutil

BASE = r"F:\1231\gpt2-beater"
SRC = os.path.join(BASE, "data", "tok")
DST = os.path.join(BASE, "data", "tok4")
BIN_BYTES_PER_TOK = 2  # uint16


def bin_tokens(p: str) -> int:
    return os.path.getsize(p) // BIN_BYTES_PER_TOK


def take(path: str, want_tok: int, dst_dir: str, tag: str) -> tuple:
    """把 path 的前 want_tok 个 token 放进 dst_dir（整文件用硬链接，切片用复制）。"""
    have = bin_tokens(path)
    name = os.path.basename(path)
    if have <= want_tok:
        link = os.path.join(dst_dir, f"{tag}__{name}")
        if not os.path.exists(link):
            os.link(path, link)
        return have
    link = os.path.join(dst_dir, f"{tag}__slice{want_tok//1000000}M__{name}")
    if not os.path.exists(link):
        with open(path, "rb") as s, open(link, "wb") as d:
            remain = want_tok * BIN_BYTES_PER_TOK
            while remain > 0:
                buf = s.read(min(1 << 22, remain))
                if not buf:
                    break
                d.write(buf)
                remain -= len(buf)
    return want_tok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--total", type=float, default=1100.0, help="总 token 数(百万)")
    args = ap.parse_args()
    total = int(args.total * 1e6)
    shares = {
        "fw": 0.45,       # 新 fineweb-edu 分片（006+）
        "wiki": 0.27,     # 自然排版维基（en_00006+）
        "fic": 0.07,      # 小说 自然排版
        "ficptb": 0.12,   # 小说 PTB 小写排版（对齐 LAMBADA 评测文本）
        "ptb": 0.09,      # PTB 风格维基（守住官方 WikiText-103 适配）
    }
    groups = {
        "fw": sorted(glob.glob(os.path.join(SRC, "train_00[6-9]_*.bin")))
              + sorted(glob.glob(os.path.join(SRC, "train_01*_*.bin"))),
        "wiki": sorted(glob.glob(os.path.join(SRC, "wiki_en_*.bin")))[6:],  # 00006+
        "fic": sorted(glob.glob(os.path.join(SRC, "fic_*.bin"))),
        "ficptb": sorted(glob.glob(os.path.join(SRC, "ficptb_*.bin"))),
        "ptb": sorted(glob.glob(os.path.join(SRC, "ptb_*.bin"))),
    }
    if os.path.isdir(DST):
        for f in glob.glob(os.path.join(DST, "*")):
            os.remove(f)
    else:
        os.makedirs(DST)

    rows = []
    tot = 0
    for tag, share in shares.items():
        want = int(total * share)
        got = 0
        files = groups[tag]
        if not files:
            print(f"[warn] no source for {tag}")
            continue
        for p in files:
            if got >= want:
                break
            take_n = min(want - got, bin_tokens(p))
            got += take(p, take_n, DST, tag)
        rows.append((tag, want, got))
        tot += got
    for tag, want, got in rows:
        print(f"{tag:8} want {want/1e6:7.1f}M  got {got/1e6:7.1f}M  ({got/max(tot,1)*100:5.1f}% of total)")
    print(f"TOTAL {tot/1e6:.1f}M tokens in {DST} ({len(glob.glob(DST+'/*.bin'))} files)")


if __name__ == "__main__":
    main()
