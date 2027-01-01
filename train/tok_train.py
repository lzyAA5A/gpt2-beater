"""Train a byte-level BPE tokenizer (vocab 32768) on a sample of the raw text.

Input : text sample file (plain utf-8, one paragraph per line)
Output: data/tok/tok.json  (tokenizers JSON)  + data/tok/tok.vocab (id<TAB>token)
"""
import argparse
import os
import time

from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers, processors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", default=r"F:\1231\gpt2-beater\data\raw\tok_sample.txt")
    ap.add_argument("--out", default=r"F:\1231\gpt2-beater\data\tok")
    ap.add_argument("--vocab", type=int, default=32768)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)

    tok = Tokenizer(models.BPE(unk_token=None, byte_fallback=True))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tok.decoder = decoders.ByteLevel()
    # no post-processor: the document separator <|endoftext|> is inserted explicitly
    # by prep.py (it must be a real token in the stream, not an auto-added suffix).

    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab,
        special_tokens=["<|endoftext|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
        max_token_length=32,
    )

    t0 = time.time()
    print(f"[tok] training BPE vocab={args.vocab} on {args.sample}", flush=True)
    tok.train([args.sample], trainer)
    print(f"[tok] trained in {time.time() - t0:.1f}s  size={tok.get_vocab_size()}", flush=True)

    out_json = os.path.join(args.out, "tok.json")
    tok.save(out_json)
    with open(os.path.join(args.out, "tok.vocab"), "w", encoding="utf-8") as f:
        for s, i in sorted(tok.get_vocab().items(), key=lambda kv: kv[1]):
            f.write(f"{i}\t{s.encode('unicode_escape').decode()}\n")

    # sanity check: compression ratio on a held-out paragraph
    probe = (
        "The city of Rome was the capital of the Roman Empire for centuries, and its "
        "population may have exceeded one million people at its height.\n"
        "def fib(n):\n    return n if n < 2 else fib(n-1) + fib(n-2)\n"
    )
    ids = tok.encode(probe).ids
    print(f"[tok] probe: {len(probe)} chars -> {len(ids)} tokens "
          f"({len(probe)/len(ids):.2f} chars/tok, {len(probe.encode())/len(ids):.2f} bytes/tok)",
          flush=True)
    eos = tok.token_to_id("<|endoftext|>")
    print(f"[tok] eos id = {eos}  vocab = {tok.get_vocab_size()}", flush=True)
    print(f"[tok] saved {out_json}", flush=True)


if __name__ == "__main__":
    main()
