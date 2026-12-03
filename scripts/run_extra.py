"""Run the exploratory retrieval analyses A, B and C (outputs/extra/, main outputs untouched).

Usage (from the repository root):
    python scripts/run_extra.py stem          # A: BM25 + Sastrawi stemming
    python scripts/run_extra.py e5            # B: multilingual-e5-large
    python scripts/run_extra.py paraphrase    # C: needs configs/paraphrases.yaml
    python scripts/run_extra.py chunking      # R8: chunking sensitivity (BM25 and BGE-M3)

The configuration of every analysis is fixed in gizirag.extra and in this file; the main
configuration (configs/default.yaml) supplies the data paths, seed and test settings.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import pandas as pd

from gizirag import extra
from gizirag.config import load_config
from gizirag.io import write_json, write_jsonl
from gizirag.pipeline import load_workspace, retrieval_table, retrieve_all
from gizirag.preprocessing import sastrawi_stemmer
from gizirag.retrieval.bm25 import BM25Params, BM25Retriever

E5_MODEL = "intfloat/multilingual-e5-large"
E5_MAX_SEQ = 512
E5_QUERY_PREFIX = "query: "
E5_PASSAGE_PREFIX = "passage: "
BATCH_SIZE = 32


def main_table(ws, method: str) -> pd.DataFrame:
    return pd.read_csv(ws.cfg.paths.output_dir / "retrieval" / f"per_question_{method}.csv")


def save_rankings(path: Path, results, max_k: int = 10) -> None:
    write_jsonl(
        path,
        (
            {
                "qid": r.qid,
                "top_ids": r.top(max_k),
                "gold_rank": r.gold_rank,
                "gold_score": r.gold_score,
                "gold_ties": r.gold_ties,
            }
            for r in results
        ),
    )


def run_stem(ws, out: Path) -> dict:
    stemmer = sastrawi_stemmer()
    start = time.perf_counter()
    changes = {
        "corpus": extra.stem_token_changes(ws.corpus.texts(), ws.preprocessor, stemmer),
        "questions": extra.stem_token_changes(
            [item.question for item in ws.items], ws.preprocessor, stemmer
        ),
    }
    retriever = BM25Retriever(
        ws.corpus,
        extra.stemming_preprocessor(ws.preprocessor, stemmer),
        BM25Params(ws.cfg.bm25.k1, ws.cfg.bm25.b),
        "corpus",
    )
    results = retrieve_all(ws, retriever, "bm25_stem")
    table = retrieval_table(ws, results)
    table.to_csv(out / "per_question_bm25_stem.csv", index=False)
    save_rankings(out / "rankings_bm25_stem.jsonl", results)
    report = {
        "method": "bm25_stem",
        "seconds": round(time.perf_counter() - start, 1),
        "token_changes": changes,
        "summary": extra.summarize(table),
        "vs_bm25": extra.compare_tables(table, main_table(ws, "bm25"), ws),
        "vs_dense": extra.compare_tables(table, main_table(ws, "dense"), ws),
    }
    write_json(out / "report_bm25_stem.json", report)
    return report


def e5_retriever(ws, cache: Path):
    from gizirag.retrieval.dense import DenseRetriever, SentenceTransformerEncoder

    encoder = SentenceTransformerEncoder(
        E5_MODEL, ws.cfg.dense.device, E5_MAX_SEQ, ws.cfg.dense.fp16
    )
    corpus = extra.prefixed_corpus(ws.corpus, E5_PASSAGE_PREFIX)
    retriever = DenseRetriever(corpus, encoder, BATCH_SIZE, cache_dir=cache)
    return encoder, corpus, retriever


def run_e5(ws, out: Path) -> dict:
    start = time.perf_counter()
    encoder, corpus, retriever = e5_retriever(ws, out / "cache")
    tokenizer = encoder.model.tokenizer
    lengths = [
        len(tokenizer(text, add_special_tokens=True)["input_ids"]) for text in corpus.texts()
    ]
    items = extra.prefixed_items(ws.items, E5_QUERY_PREFIX)
    results = retrieve_all(ws, retriever, "e5", items)
    table = retrieval_table(ws, results)
    table.to_csv(out / "per_question_e5.csv", index=False)
    save_rankings(out / "rankings_e5.jsonl", results)
    report = {
        "method": "e5",
        "model": E5_MODEL,
        "device": encoder.device,
        "max_seq_length": E5_MAX_SEQ,
        "seconds": round(time.perf_counter() - start, 1),
        "truncation": {
            "chunks": len(lengths),
            "truncated_over_512": extra.count_truncated(lengths, E5_MAX_SEQ),
            "max_tokens": max(lengths),
        },
        "summary": extra.summarize(table),
        "vs_bm25": extra.compare_tables(table, main_table(ws, "bm25"), ws),
        "vs_dense": extra.compare_tables(table, main_table(ws, "dense"), ws),
        "note": "multilingual-e5-large is also the answer relevancy embedding model of RAGAS (J4); "
        "here it is used at the retrieval level only.",
    }
    write_json(out / "report_e5.json", report)
    return report


def run_paraphrase(ws, out: Path, path: Path) -> dict:
    from gizirag.pipeline import make_retriever

    paraphrases = extra.load_paraphrases(path)
    _, _, e5 = e5_retriever(ws, out / "cache")
    retrievers = {
        "bm25": make_retriever(ws, "bm25"), "dense": make_retriever(ws, "dense"), "e5": e5
    }
    tables: dict[str, dict[str, pd.DataFrame]] = {}
    for method, retriever in retrievers.items():
        prefix = E5_QUERY_PREFIX if method == "e5" else ""
        tables[method] = {}
        conditions = {"asli": ws.items}
        for i in range(2):
            conditions[f"p{i + 1}"] = extra.paraphrased_items(ws.items, paraphrases, i)
        for name, items in conditions.items():
            if name == "asli" and method in ("bm25", "dense"):
                tables[method][name] = main_table(ws, method)
                continue
            if name == "asli":
                tables[method][name] = pd.read_csv(out / "per_question_e5.csv")
                continue
            results = retrieve_all(ws, retriever, method, extra.prefixed_items(items, prefix))
            table = retrieval_table(ws, results)
            table.to_csv(out / f"per_question_paraphrase_{method}_{name}.csv", index=False)
            tables[method][name] = table
    order = tables["bm25"]["asli"]["qid"].to_numpy()
    docs = tables["bm25"]["asli"].set_index("qid").loc[order, "doc_id"].to_numpy()

    def rr(method: str, name: str):
        return tables[method][name].set_index("qid").loc[order, "rr"].to_numpy(float)

    rr_para = {m: (rr(m, "p1") + rr(m, "p2")) / 2 for m in retrievers}
    report = {
        "paraphrase_file": str(path),
        "summary": {
            m: {name: extra.summarize(t)["overall"] for name, t in tables[m].items()}
            for m in retrievers
        },
        "rr_paraphrase_mean": {m: float(rr_para[m].mean()) for m in retrievers},
        "drop_rr": {m: float(rr(m, "asli").mean() - rr_para[m].mean()) for m in retrievers},
        "original_vs_paraphrase": extra.paired_rr_family(
            {m: (rr(m, "asli"), rr_para[m]) for m in retrievers}, docs, ws
        ),
        "methods_under_paraphrase": extra.paired_rr_family(
            {
                "bm25_vs_dense": (rr_para["bm25"], rr_para["dense"]),
                "bm25_vs_e5": (rr_para["bm25"], rr_para["e5"]),
                "dense_vs_e5": (rr_para["dense"], rr_para["e5"]),
            },
            docs,
            ws,
        ),
    }
    write_json(out / "report_paraphrase.json", report)
    return report


def run_chunking(ws, out: Path) -> dict:
    """R8 (exploratory): BM25 and BGE-M3 on the released and the structure-aware chunking."""
    from gizirag import chunking_analysis as ca
    from gizirag.retrieval.dense import DenseRetriever, SentenceTransformerEncoder

    start = time.perf_counter()
    target = out / "chunking"
    target.mkdir(parents=True, exist_ok=True)
    d = ws.cfg.dense
    encoder = SentenceTransformerEncoder(d.model, d.device, d.max_seq_length, d.fp16)
    report: dict = {}
    for min_share in (ca.GOLD_MIN_SHARE, ca.GOLD_MIN_SHARE_CHECK):
        tag = f"gold{int(min_share * 100)}"
        views, profile = ca.chunking_views(ws, min_share)
        if min_share == ca.GOLD_MIN_SHARE:
            write_jsonl(
                target / "gold_structure.jsonl",
                ({"qid": q, "gold_ids": ids} for q, ids in sorted(views[1].gold.items())),
            )
        tables = {}
        for view in views:
            bm25 = BM25Retriever(
                view.corpus, ws.preprocessor, BM25Params(ws.cfg.bm25.k1, ws.cfg.bm25.b),
                "corpus", tokenized=view.tokenized,
            )
            # The released chunks reuse the main embedding cache (read only); the new chunks
            # get their own cache under outputs/extra/.
            sub = "cache" if view.name == "original" else "extra/cache"
            cache = ws.cfg.paths.output_dir / sub
            dense = DenseRetriever(view.corpus, encoder, d.batch_size, cache_dir=cache)
            for method, retriever in (("bm25", bm25), ("dense", dense)):
                table = ca.chunking_table(ws, view, method, retriever)
                table.to_csv(target / f"per_question_{tag}_{view.name}_{method}.csv", index=False)
                tables[(view.name, method)] = table
        report[tag] = {
            "profile": profile,
            **ca.summarize_tables(tables),
            "statistics": ca.chunking_statistics(ws, tables),
        }
        if min_share == ca.GOLD_MIN_SHARE:
            # sanity check: the released chunking must reproduce the main R1/R2 exactly
            check = {}
            for method in ("bm25", "dense"):
                ours = tables[("original", method)].set_index("qid")["rr"]
                main = main_table(ws, method).set_index("qid")["rr"]
                check[method] = float((ours - main.loc[ours.index]).abs().max())
            report["sanity_max_abs_rr_diff_vs_main"] = check
    report["seconds"] = round(time.perf_counter() - start, 1)
    report["method"] = "chunking"
    report["summary"] = {k: v["means"] for k, v in report.items() if k.startswith("gold")}
    write_json(target / "report_chunking.json", report)
    return report


def _fmt(x: float, digits: int = 4) -> str:
    return f"{x:.{digits}f}".replace(".", ",")


def _family_rows(name: str, family: dict) -> list[str]:
    rows = []
    for metric, r in family.items():
        diff = r.get("difference", r["mean_a"] - r["mean_b"])
        effect = (f"d_z {_fmt(r['cohen_dz'], 3)}" if "cohen_dz" in r
                  else f"OR {_fmt(r['odds_ratio'], 2)} (b {r['b']}, c {r['c']})")
        rows.append(f"| {name} | {metric} | {_fmt(r['mean_a'])} | {_fmt(r['mean_b'])} | "
                    f"{_fmt(diff)} | {_fmt(r['p_value'])} | {_fmt(r['p_holm'])} | "
                    f"{'ya' if r['reject_h0'] else 'tidak'} | {effect} |")
    return rows


def write_summary(out: Path) -> Path:
    """outputs/extra/RINGKASAN.md: one table per analysis, every number from a report file."""
    lines = [
        "# Ringkasan analisis tambahan (eksploratif)",
        "",
        "Chunking (R8), stemming (R9), dan E5 (R10) disetujui pembimbing sebagai analisis tambahan",
        "pada 2026-12-02; uji parafrasa belum. Konfigurasi dikunci di `outputs/RUNLOG.md`, bagian",
        "\"Analisis tambahan, eksploratif\". Dibuat otomatis oleh `scripts/run_extra.py summary`.",
        "Selisih = metode pertama dikurangi pembanding. Holm per keluarga (5 uji per pasangan).",
        "",
    ]
    header = ("| Pasangan | Metrik | Metode | Pembanding | Selisih | p | p Holm | Tolak H0 | "
              "Ukuran efek |\n|---|---|---|---|---|---|---|---|---|")
    for key, title, label in (("bm25_stem", "A. BM25 + stemming Sastrawi", "BM25+stem"),
                              ("e5", "B. multilingual-e5-large", "E5")):
        path = out / f"report_{key}.json"
        lines += [f"## {title}", ""]
        if not path.exists():
            lines += ["Belum dijalankan.", ""]
            continue
        rep = json.loads(path.read_text(encoding="utf-8"))
        lines += [f"Sumber: `outputs/extra/report_{key}.json`, "
                  f"`outputs/extra/per_question_{key}.csv`; pembanding dari "
                  "`outputs/retrieval/per_question_{bm25,dense}.csv`.", ""]
        lines += [header,
                  *_family_rows(f"{label} vs BM25 utama", rep["vs_bm25"]),
                  *_family_rows(f"{label} vs BGE-M3", rep["vs_dense"]), ""]
        lines += ["Per jenis pertanyaan (MRR, deskriptif):", "",
                  "| Jenis | MRR |", "|---|---|"]
        for qtype, vals in rep["summary"]["by_question_type"].items():
            lines.append(f"| {qtype} | {_fmt(vals['rr'], 3)} |")
        lines.append("")
        if "token_changes" in rep:
            c, q = rep["token_changes"]["corpus"], rep["token_changes"]["questions"]
            lines += [
                f"Perubahan token akibat stemming: korpus {c['changed_occurrences']} dari "
                f"{c['token_occurrences']} kemunculan token "
                f"({_fmt(100 * c['changed_occurrences'] / c['token_occurrences'], 1)}%), "
                f"{c['changed_types']} dari {c['token_types']} tipe; kosakata "
                f"{c['token_types']} menjadi {c['types_after_stemming']} tipe. Pertanyaan: "
                f"{q['changed_occurrences']} dari {q['token_occurrences']} kemunculan.", ""]
        if "truncation" in rep:
            t = rep["truncation"]
            lines += [
                f"Potongan terpotong (> 512 token termasuk token khusus): "
                f"{t['truncated_over_512']} dari {t['chunks']} (maks {t['max_tokens']} token). "
                f"Perangkat {rep['device']}.", "", f"Catatan: {rep['note']}", ""]
    lines += ["## R8. Sensitivitas chunking", ""]
    path = out / "chunking" / "report_chunking.json"
    if not path.exists():
        lines += ["Belum dijalankan.", ""]
    else:
        rep = json.loads(path.read_text(encoding="utf-8"))
        main = rep["gold30"]
        prof = main["profile"]
        lines += [
            "Sumber: `outputs/extra/chunking/report_chunking.json` dan "
            "`per_question_gold{30,50}_{original,structure}_{bm25,dense}.csv`.",
            f"Pemeriksaan kewarasan (selisih RR maksimum chunk asli vs R1/R2 utama): "
            f"{rep['sanity_max_abs_rr_diff_vs_main']}.",
            f"Rekonstruksi: {prof['rebuild']['joined_by_overlap']} dari "
            f"{prof['rebuild']['same_page_boundaries']} batas dalam halaman tersambung lewat "
            f"overlap (median {prof['rebuild']['median_overlap_chars']} karakter).",
            f"Chunk asli {prof['original']['chunks']} (tepat 1.000 karakter "
            f"{_fmt(100 * prof['original']['share_exactly_max_chars'], 1)}%, berakhir di akhir "
            f"kalimat {_fmt(100 * prof['original']['share_ending_with_sentence_mark'], 1)}%); "
            f"chunk struktur {prof['structure']['chunks']} (berakhir di akhir kalimat "
            f"{_fmt(100 * prof['structure']['share_ending_with_sentence_mark'], 1)}%). "
            f"Gold per pertanyaan pada chunk struktur: "
            f"{prof['structure_gold_chunks_per_question']}.", "",
        ]
        cols = ["rr", "recall@1", "recall@5", "coverage@75tok", "coverage@225tok",
                "coverage@375tok"]
        for tag in ("gold30", "gold50"):
            lines += [f"Rata-rata ({tag}: ambang gold {tag[4:]}%):", "",
                      "| Chunking dan metode | " + " | ".join(cols) + " |",
                      "|---" * (len(cols) + 1) + "|"]
            for key, vals in rep[tag]["means"].items():
                lines.append(f"| {key} | " + " | ".join(_fmt(vals[c]) for c in cols) + " |")
            st = rep[tag]["statistics"]
            lines += ["", f"Uji BM25 vs BGE-M3 per chunking ({tag}):", "", header]
            for chunking, fam in st["within_chunking"].items():
                lines += _family_rows(f"{chunking}: BM25 vs BGE-M3", fam)
            lines += ["", f"Efek chunking (struktur vs asli) dan interaksi ({tag}):", "", header]
            for method, fam in st["chunking_effect"].items():
                lines += _family_rows(f"efek chunking {method}", fam)
            lines += _family_rows("interaksi (selisih BM25-BGE-M3)", st["interaction"])
            same = [m for m, v in st["same_conclusion"].items() if not v]
            lines += ["", f"Kesimpulan berbeda antar-chunking pada: {same or 'tidak ada'}.", ""]
    lines += ["## C. Uji parafrasa", ""]
    path = out / "report_paraphrase.json"
    if not path.exists():
        lines += ["Menunggu `configs/paraphrases.yaml` dari Tyo.", ""]
    else:
        rep = json.loads(path.read_text(encoding="utf-8"))
        lines += ["Sumber: `outputs/extra/report_paraphrase.json` dan "
                  "`per_question_paraphrase_*.csv`.", "",
                  "| Metode | MRR asli | MRR p1 | MRR p2 | MRR rata-rata parafrasa | Penurunan |",
                  "|---|---|---|---|---|---|"]
        for m, s in rep["summary"].items():
            lines.append(f"| {m} | {_fmt(s['asli']['rr'])} | {_fmt(s['p1']['rr'])} | "
                         f"{_fmt(s['p2']['rr'])} | {_fmt(rep['rr_paraphrase_mean'][m])} | "
                         f"{_fmt(rep['drop_rr'][m])} |")
        lines += ["", "| Uji | Pasangan | Rata-rata a | Rata-rata b | Selisih | p | p Holm | "
                  "Tolak H0 | Ukuran efek |", "|---|---|---|---|---|---|---|---|---|"]
        lines += _family_rows("asli vs parafrasa", rep["original_vs_paraphrase"])
        lines += _family_rows("antarmetode (parafrasa)", rep["methods_under_paraphrase"])
        lines.append("")
    target = out / "RINGKASAN.md"
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis", choices=["stem", "e5", "paraphrase", "chunking", "summary"])
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--paraphrases", default="configs/paraphrases.yaml")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    cfg = load_config(args.config, ".")
    out = cfg.paths.output_dir / "extra"
    out.mkdir(parents=True, exist_ok=True)
    if args.analysis == "summary":
        print(write_summary(out))
        return
    ws = load_workspace(cfg)
    if args.analysis == "stem":
        report = run_stem(ws, out)
    elif args.analysis == "e5":
        report = run_e5(ws, out)
    elif args.analysis == "chunking":
        report = run_chunking(ws, out)
    else:
        path = Path(args.paraphrases)
        if not path.exists():
            raise SystemExit(f"{path} not found: waiting for the researcher's paraphrases")
        report = run_paraphrase(ws, out, path)
    print(json.dumps({k: v for k, v in report.items() if k in ("method", "seconds", "summary")},
                     indent=1, default=str)[:3000])


if __name__ == "__main__":
    main()
