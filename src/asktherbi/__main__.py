"""Command line: python -m asktherbi {fetch,load,stats,search,bench,eval,ask,answers,gate,update,manifest}"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

from . import db, evaluate, search
from .models import read_jsonl, write_jsonl

RAW = Path("data/raw/circulars.jsonl")
SAMPLE = Path("data/sample/circulars.sample.jsonl")


def cmd_fetch(args) -> None:
    from .fetch import PoliteClient, fetch_rbi, fetch_sebi

    client = PoliteClient(Path("data/cache"), delay=args.delay)
    docs = fetch_rbi(client, args.rbi_count) + fetch_sebi(client, args.sebi_count)
    n = write_jsonl(RAW, docs)
    print(json.dumps({"written": n, "to": str(RAW), "requests_made": client.requests_made}))


def _embedder(name: str):
    from .embed import FastEmbedder, HashEmbedder

    return HashEmbedder() if name == "hash" else FastEmbedder()


def cmd_load(args) -> None:
    path = Path(args.file) if args.file else (RAW if RAW.exists() else SAMPLE)
    embedder = _embedder(args.embedder)
    with db.connect() as conn:
        db.create_schema(conn, embedder.dim)
        t = time.perf_counter()
        stats = db.load_circulars(conn, read_jsonl(path), embedder)
        stats["seconds"] = round(time.perf_counter() - t, 1)
        stats["file"] = str(path)
        stats["totals"] = db.counts(conn)
    print(json.dumps(stats, indent=2))


def cmd_stats(args) -> None:
    with db.connect() as conn:
        print(json.dumps(db.counts(conn), indent=2))


def _reranker(name: str):
    from .rerank import CrossEncoderReranker, OverlapReranker

    return OverlapReranker() if name == "overlap" else CrossEncoderReranker()


def cmd_search(args) -> None:
    embedder = _embedder(args.embedder)
    reranker = _reranker(args.reranker) if args.mode == "rerank" else None
    with db.connect() as conn:
        hits = search.search(conn, args.query, embedder, reranker, args.mode, args.k, args.source, args.pool)
        for hit in hits:
            print(f"{hit['score']:.3f}  [{hit['source']} {hit['ref_no']} {hit['issued_on']}] {hit['title']}")
            print("       " + hit["text"][:220].replace("\n", " "))
            print("       " + hit["url"])


def cmd_eval(args) -> None:
    """Score keyword, vector, hybrid and rerank on three sets of queries.

    questions  hand-written questions, each with the circular(s) that answer it
    ref_no     the regulator's reference number typed in as the query
    title      each circular's own title (the part 1 sanity check, kept to compare)
    """
    embedder = _embedder(args.embedder)
    reranker = _reranker(args.reranker)
    with db.connect() as conn:
        docs = conn.execute("SELECT id, title, ref_no FROM documents ORDER BY id").fetchall()
        sets = {"questions": evaluate.read_questions(Path(args.questions))}
        if not args.questions_only:
            sets["ref_no"] = [
                {"id": d, "question": ref, "expect": [d]} for d, _, ref in docs if ref
            ]
            sets["title"] = [{"id": d, "question": title, "expect": [d]} for d, title, _ in docs]
        out = {
            "embedder": getattr(embedder, "model_name", type(embedder).__name__),
            "reranker": getattr(reranker, "model_name", type(reranker).__name__),
            "pool": args.pool,
            "rrf_k": search.RRF_K,
            "scored_on": f"top {evaluate.DEPTH} passages, by circular",
            "totals": db.counts(conn),
            "sets": {},
        }
        for name, qs in sets.items():
            out["sets"][name] = {}
            for mode in search.MODES:
                fn = lambda text, mode=mode: search.search(
                    conn, text, embedder, reranker, mode, evaluate.DEPTH, None, args.pool
                )
                res = evaluate.run(qs, fn)
                if name != "questions":
                    res.pop("missed_top5")
                out["sets"][name][mode] = res
                print(name, mode, {k: res[k] for k in ("n", "hit_at_1", "hit_at_5", "mrr_at_10", "ms_p50")},
                      file=sys.stderr, flush=True)
        qs = sets["questions"]
        # Is the right circular among the candidates handed to the reranker at all?
        firsts = {
            "keyword": lambda t: search.keyword_search(conn, t, args.pool),
            "vector": lambda t: search.vector_search(conn, embedder.embed_query(t), args.pool),
            "hybrid": lambda t: search.hybrid_search(conn, t, embedder.embed_query(t), args.pool, None, args.pool),
        }
        out["right_circular_in_candidates"] = {}
        for mode, fn in firsts.items():
            found = sum(
                evaluate.first_hit_rank([h["doc_id"] for h in fn(q["question"])], q["expect"]) is not None
                for q in qs
            )
            out["right_circular_in_candidates"][mode] = round(found / len(qs), 3)
        # The same reranker fed by vector search alone: what does the keyword half add?
        res = evaluate.run(qs, lambda t: search.rerank(t, firsts["vector"](t), reranker, evaluate.DEPTH))
        out["rerank_vector_candidates_only"] = {k: res[k] for k in ("hit_at_1", "hit_at_5", "mrr_at_10", "missed_top5")}
        # how many candidates to rerank: quality against time, on the questions
        out["rerank_pool_sizes"] = {}
        for pool in args.pools:
            fn = lambda text, pool=pool: search.search(
                conn, text, embedder, reranker, "rerank", evaluate.DEPTH, None, pool
            )
            res = evaluate.run(sets["questions"], fn)
            out["rerank_pool_sizes"][str(pool)] = {
                k: res[k] for k in ("hit_at_1", "hit_at_5", "mrr_at_10", "ms_p50", "ms_p95")
            }
    print(json.dumps(out, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")


def cmd_bench(args) -> None:
    """Known-item check: search for each circular by its own title.

    A sanity check that loading and the index work, not a quality score: the
    title is part of what was embedded, so this is the easy case. The real
    50-question test set is part 4.
    """
    embedder = _embedder(args.embedder)
    with db.connect() as conn:
        docs = conn.execute("SELECT id, title FROM documents ORDER BY id").fetchall()
        hit1 = hit5 = 0
        embed_ms, sql_ms = [], []
        for doc_id, title in docs:
            t0 = time.perf_counter()
            q = embedder.embed_query(title)
            t1 = time.perf_counter()
            hits = db.vector_search(conn, q, 5)
            t2 = time.perf_counter()
            embed_ms.append((t1 - t0) * 1000)
            sql_ms.append((t2 - t1) * 1000)
            ids = [h["doc_id"] for h in hits]
            hit1 += ids[:1] == [doc_id]
            hit5 += doc_id in ids
        n = len(docs)
        words = conn.execute(
            "SELECT round(avg(n_words)), max(n_words) FROM chunks"
        ).fetchone()
        out = {
            "queries": n,
            "own_circular_top1": round(hit1 / n, 3),
            "own_circular_top5": round(hit5 / n, 3),
            "embed_query_ms_p50": round(statistics.median(embed_ms), 1),
            "vector_search_ms_p50": round(statistics.median(sql_ms), 1),
            "vector_search_ms_p95": round(sorted(sql_ms)[int(0.95 * (n - 1))], 1),
            "chunk_words_avg": int(words[0]),
            "chunk_words_max": int(words[1]),
            "totals": db.counts(conn),
        }
    print(json.dumps(out, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")


def cmd_ask(args) -> None:
    from .answer import answer
    from .llm import ChatLLM

    with db.connect() as conn:
        res = answer(conn, args.question, _embedder("bge"), _reranker("minilm"), ChatLLM())
    print(res.answer)
    if res.citation:
        c = res.citation
        print(f"Source: {c['source']} {c['ref_no']} ({c['issued_on']}) {c['title']}\n{c['url']}\n> {c['extract']}")
    print(f"[{res.timing['total_s']} s{', refused: ' + res.reason if res.reason else ''}]")


def cmd_answers(args) -> None:
    """Ask the 50 questions and save every reply. Carries on from a stopped run."""
    from . import score_answers
    from .answer import load_threshold
    from .llm import ChatLLM

    qs = evaluate.read_questions(Path(args.questions))[: args.limit]
    with db.connect() as conn:
        n = score_answers.run(conn, _embedder("bge"), _reranker("minilm"), ChatLLM(), qs, Path(args.out), load_threshold())
    print(json.dumps({"asked": n, "saved_to": args.out}))


def cmd_gate(args) -> None:
    """Score the saved replies. Exit 1 if either score is under its floor."""
    from . import score_answers
    from .answer import load_threshold

    out = score_answers.score(
        evaluate.read_questions(score_answers.QUESTIONS), evaluate.read_questions(score_answers.SAVED), load_threshold())
    print(json.dumps(out, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    if out["right_answer_right_circular"] < args.min_right or out["refused_when_it_should"] < args.min_refused:
        sys.exit(f"below the floor: {args.min_right} right answers, {args.min_refused} right refusals")


def cmd_manifest(args) -> None:
    from . import update

    rows = {d.id: update.entry(d) for d in read_jsonl(RAW)}
    update.write_manifest(rows)
    print(json.dumps({"circulars": len(rows), "to": str(update.MANIFEST)}))


def cmd_update(args) -> None:
    from . import update
    from .fetch import PoliteClient

    manifest = update.read_manifest()
    embedder = _embedder("bge")
    with db.connect() as conn:
        db.create_schema(conn, embedder.dim)
        in_database = [r[0] for r in conn.execute("SELECT id FROM documents")]
    held = update.already_held(in_database, manifest)
    docs = update.fetch_new(PoliteClient(Path("data/cache"), delay=args.delay), held)
    stats = {}
    if docs:
        with db.connect() as conn:
            stats = db.load_circulars(conn, docs, embedder)
        update.write_manifest(manifest | {d.id: update.entry(d) for d in docs})
        if RAW.exists():  # keep the local copy in step
            write_jsonl(RAW, list(read_jsonl(RAW)) + [d for d in docs if d.id not in held])
    print(json.dumps({"new_circulars": len(docs), "titles": [d.title for d in docs], "load": stats}, indent=2, ensure_ascii=False))


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="asktherbi")
    sub = p.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fetch", help="download recent circulars to data/raw/")
    f.add_argument("--rbi-count", type=int, default=150, help="how many RBI ids to try, newest first")
    f.add_argument("--sebi-count", type=int, default=25, help="how many SEBI circulars, newest first")
    f.add_argument("--delay", type=float, default=2.0, help="seconds between requests")
    f.set_defaults(func=cmd_fetch)

    for name, func in (("load", cmd_load), ("stats", cmd_stats), ("search", cmd_search), ("bench", cmd_bench)):
        s = sub.add_parser(name)
        s.set_defaults(func=func)
        if name != "stats":
            s.add_argument("--embedder", choices=["bge", "hash"], default="bge")
        if name == "load":
            s.add_argument("--file", help="JSONL of circulars (default: data/raw, else the sample)")
        if name == "search":
            s.add_argument("query")
            s.add_argument("-k", type=int, default=5)
            s.add_argument("--source", choices=["RBI", "SEBI"])
            s.add_argument("--mode", choices=search.MODES, default="rerank")
            s.add_argument("--pool", type=int, default=30, help="candidates taken from each search")
            s.add_argument("--reranker", choices=["minilm", "overlap"], default="minilm")
        if name == "bench":
            s.add_argument("--out", help="also write the numbers to this JSON file")

    e = sub.add_parser("eval", help="score the four search modes")
    e.add_argument("--questions", default="eval/questions.jsonl")
    e.add_argument("--questions-only", action="store_true", help="skip the ref_no and title sets")
    e.add_argument("--embedder", choices=["bge", "hash"], default="bge")
    e.add_argument("--reranker", choices=["minilm", "overlap"], default="minilm")
    e.add_argument("--pool", type=int, default=30)
    e.add_argument("--pools", type=int, nargs="*", default=[10, 20, 50])
    e.add_argument("--out", help="also write the numbers to this JSON file")
    e.set_defaults(func=cmd_eval)

    a = sub.add_parser("ask", help="answer one question with the circular cited, or refuse")
    a.add_argument("question")
    a.set_defaults(func=cmd_ask)

    a = sub.add_parser("answers", help="ask the 50 test questions and save the replies (needs an LLM)")
    a.add_argument("--questions", default="eval/answer_questions.jsonl")
    a.add_argument("--out", default="results/answers.jsonl")
    a.add_argument("--limit", type=int)
    a.set_defaults(func=cmd_answers)

    a = sub.add_parser("gate", help="score the saved replies and fail under a floor (no LLM)")
    a.add_argument("--min-right", type=int, default=0)
    a.add_argument("--min-refused", type=int, default=0)
    a.add_argument("--out")
    a.set_defaults(func=cmd_gate)

    a = sub.add_parser("update", help="load RBI notifications newer than the manifest")
    a.add_argument("--delay", type=float, default=2.0)
    a.set_defaults(func=cmd_update)

    sub.add_parser("manifest", help="rebuild data/manifest.jsonl from data/raw/").set_defaults(func=cmd_manifest)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
