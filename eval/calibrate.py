"""Pick the refusal threshold on development questions only.

71 answerable questions from part 2 and 10 that nothing covers. Also measures what
the entity rule changes. The 50 scored questions are not read here.
"""
import json
from pathlib import Path

from asktherbi import db
from asktherbi.answer import prefer_named_entity
from asktherbi.embed import FastEmbedder
from asktherbi.evaluate import first_hit_rank, read_questions, summarise
from asktherbi.rerank import CrossEncoderReranker
from asktherbi.search import search

if __name__ == "__main__":
    good = read_questions(Path("eval/questions.jsonl"))
    none = read_questions(Path("eval/dev_unanswerable.jsonl"))
    emb, rr = FastEmbedder(), CrossEncoderReranker()
    pos, neg, before, after, moved = [], [], [], [], []
    with db.connect() as conn:
        for q in good + none:
            raw = search(conn, q["question"], emb, rr, "rerank", 10, None, 30)
            hits = prefer_named_entity(q["question"], raw)
            if not q["expect"]:
                neg.append(hits[0]["score"])
                continue
            pos.append(hits[0]["score"])
            a, b = (first_hit_rank([h["doc_id"] for h in x], q["expect"]) for x in (raw, hits))
            before.append(a)
            after.append(b)
            if a != b:
                moved.append([q["id"], a, b])
    # The cut that gets the most right when both groups count equally. Ties: the lowest cut.
    cuts = sorted(set(pos + neg))
    best = max(cuts, key=lambda c: (sum(p >= c for p in pos) / len(pos) + sum(n < c for n in neg) / len(neg), -c))
    below = [c for c in cuts if c < best]
    cut = round((best + below[-1]) / 2, 2) if below else round(best, 2)
    out = {
        "threshold": cut,
        "dev_answerable_kept": f"{sum(p >= cut for p in pos)} of {len(pos)}",
        "dev_unanswerable_stopped": f"{sum(n < cut for n in neg)} of {len(neg)}",
        "answerable_scores": [round(x, 2) for x in sorted(pos)],
        "unanswerable_scores": [round(x, 2) for x in sorted(neg)],
        "right_circular_without_entity_rule": summarise(before),
        "right_circular_with_entity_rule": summarise(after),
        "right_circular_in_top3_with_rule": sum(r is not None and r <= 3 for r in after),
        "moved_by_entity_rule": moved,
    }
    Path("results/threshold.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out))
