"""Undo the PTB-ish spacing of wikitext-103 so we can measure how much of the
domain gap is style rather than topic. Diagnostic only - the headline protocol
stays on the unmodified wikitext-103 test text.

Usage: python tools/deptb.py data/raw/wikitext103_test.txt data/raw/wikitext103_test_natural.txt
"""
import re
import sys

HEAD = re.compile(r"^\s*=+\s*(.*?)\s*=+\s*$")


def naturalize(text: str) -> str:
    out_lines = []
    for line in text.split("\n"):
        m = HEAD.match(line)
        if m:
            out_lines.append("= " + m.group(1).strip() + " =")
            continue
        s = line
        s = s.replace(" @-@ ", "-").replace(" @-@", "-").replace("@-@ ", "-")
        s = s.replace(" @.@ ", ".").replace(" @,@ ", ",")
        s = re.sub(r"\s+([,.;:!?%)\]])", r"\1", s)
        s = re.sub(r"([(\[])\s+", r"\1", s)
        s = re.sub(r"\s+'", "'", s)
        s = re.sub(r"'(\w)\s+", r"'\1", s)
        s = re.sub(r"\s+n't", "n't", s)
        s = re.sub(r"[ \t]{2,}", " ", s)
        out_lines.append(s)
    return "\n".join(out_lines)


def main() -> None:
    src, dst = sys.argv[1], sys.argv[2]
    t = open(src, encoding="utf-8").read()
    n = naturalize(t)
    open(dst, "w", encoding="utf-8", newline="\n").write(n)
    print(f"[deptb] {len(t)} -> {len(n)} chars, {dst}")
    print(repr(n[3000:3400]))


if __name__ == "__main__":
    main()
