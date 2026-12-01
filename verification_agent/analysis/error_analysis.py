import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# --------------------------------------------------
# 1. Define paths
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

RETRIEVAL_PATH = ROOT / (
    "total-recall-qa/run_output/wiki1_full/"
    "wikidata_test/retrieval_spladepp/"
    "evaluation_results_per_query_metrics.jsonl"
)

GENERATION_PATH = ROOT / (
    "total-recall-qa/run_output/search_o1_wiki1_smoke/"
    "wikidata_test/generation_deep_research_search_o1/"
    "evaluation_results_per_query_metrics.jsonl"
)

RESULTS_DIR = ROOT / "verification_agent/results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. Load datasets
# --------------------------------------------------

retrieval = pd.read_json(RETRIEVAL_PATH, lines=True)
generation = pd.read_json(GENERATION_PATH, lines=True)

print("\nRETRIEVAL DATA")
print("Number of queries:", len(retrieval))
print("Columns:", retrieval.columns.tolist())

print("\nGENERATION DATA")
print("Number of queries:", len(generation))
print("Columns:", generation.columns.tolist())

# --------------------------------------------------
# 3. Check query IDs
# --------------------------------------------------

retrieval_qids = set(retrieval["qid"])
generation_qids = set(generation["qid"])

common_qids = retrieval_qids & generation_qids

print("\nQUERY ID COMPARISON")
print("Common queries:", len(common_qids))
print("Retrieval-only queries:", len(retrieval_qids - generation_qids))
print("Generation-only queries:", len(generation_qids - retrieval_qids))

# --------------------------------------------------
# 4. Merge retrieval and generation results
# --------------------------------------------------

df = pd.merge(
    retrieval,
    generation,
    on="qid",
    how="inner",
    suffixes=("_retrieval", "_generation"),
    validate="one_to_one"
)

print("\nMERGED DATA")
print("Number of queries:", len(df))
print("Columns:", df.columns.tolist())

# --------------------------------------------------
# 5. Save merged results
# --------------------------------------------------

output_path = RESULTS_DIR / "merged_wiki_results.csv"

df.to_csv(output_path, index=False)

print("\nResults saved to:", output_path)

# --------------------------------------------------
# 6. Analyze search behavior
# --------------------------------------------------

import re


def count_searches(reasoning_path):
    if not isinstance(reasoning_path, list):
        return 0

    return sum(
        1 for step in reasoning_path
        if isinstance(step, dict)
        and step.get("search_query")
    )


def count_failed_searches(reasoning_path):
    if not isinstance(reasoning_path, list):
        return 0

    return sum(
        1 for step in reasoning_path
        if isinstance(step, dict)
        and step.get("search_query")
        and "no helpful information found"
        in str(step.get("reason_in_docs", "")).lower()
    )


def contains_assumptions(reasoning_path):
    if not isinstance(reasoning_path, list):
        return False

    text = " ".join(
        str(step.get("think", ""))
        for step in reasoning_path
        if isinstance(step, dict)
    )

    pattern = (
        r"\b(assume|assuming|assumption|assumptions|"
        r"hypothetical|fabricate|fabricated)\b"
    )

    return bool(re.search(pattern, text, re.IGNORECASE))


# Extract reasoning features
df["num_searches"] = df["reasoning_path"].apply(
    count_searches
)

df["num_failed_searches"] = df["reasoning_path"].apply(
    count_failed_searches
)

df["has_assumptions"] = df["reasoning_path"].apply(
    contains_assumptions
)

df["no_search"] = df["num_searches"] == 0

# --------------------------------------------------
# 7. Summary statistics
# --------------------------------------------------

print("\nSEARCH BEHAVIOR ANALYSIS")
print("Total queries:", len(df))

print("Queries without searches:",
      df["no_search"].sum())

print("Percentage without searches:",
      df["no_search"].mean() * 100)

print("Average searches per query:",
      df["num_searches"].mean())

print("Average failed searches:",
      df["num_failed_searches"].mean())

print("Queries containing assumption keywords:",
      df["has_assumptions"].sum())

print("Percentage containing assumption keywords:",
      df["has_assumptions"].mean() * 100)

# Performance with and without searches
print("\nEXACT MATCH VS SEARCH BEHAVIOR")

print(
    df.groupby("no_search")["exact_match"]
    .agg(["count", "mean"])
)

# Performance with and without assumption keywords
print("\nEXACT MATCH VS ASSUMPTION KEYWORDS")

print(
    df.groupby("has_assumptions")["exact_match"]
    .agg(["count", "mean"])
)

# Missing generation recall
print("\nMISSING GENERATION RECALL")

print(df["entity_recall_generation"].isna().sum())

# Save updated results
df.to_csv(
    RESULTS_DIR / "wiki_error_analysis.csv",
    index=False
)