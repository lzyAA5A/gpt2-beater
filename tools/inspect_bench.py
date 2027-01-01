import os
import pyarrow.parquet as pq

D = r"F:\1231\gpt2-beater\data\bench"
for f in ["wikitext2_test", "lambada_test", "arc_easy_test", "arc_challenge_test",
          "winogrande_val", "hellaswag_val", "piqa_val"]:
    if f == "wikitext2_test":
        continue
    t = pq.read_table(os.path.join(D, f + ".parquet"))
    print("===", f, t.num_rows, t.column_names)
    row = {c: t.column(c)[0].as_py() for c in t.column_names}
    print(str(row)[:600])
