import pandas as pd
from pathlib import Path

from rule_based_verifier import RuleBasedVerifier


# --------------------------------------------------
# 1. Define paths
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

GENERATION_PATH = ROOT / (
    "total-recall-qa/run_output/search_o1_wiki1_smoke/"
    "wikidata_test/generation_deep_research_search_o1/"
    "evaluation_results_per_query_metrics.jsonl"
)

RESULTS_DIR = ROOT / "verification_agent/results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. Load baseline results
# --------------------------------------------------

df = pd.read_json(GENERATION_PATH, lines=True)

print("\nBASELINE DATA")
print("Total queries:", len(df))
print("Correct answers:", (df["exact_match"] == 1).sum())
print("Incorrect answers:", (df["exact_match"] == 0).sum())


# --------------------------------------------------
# 3. Apply rule-based verifier
# --------------------------------------------------

verifier = RuleBasedVerifier()

verification_results = df["reasoning_path"].apply(
    verifier.verify
)

df["verified"] = verification_results.apply(
    lambda result: result["verified"]
)

df["flags"] = verification_results.apply(
    lambda result: result["flags"]
)

df["action"] = verification_results.apply(
    lambda result: result["action"]
)

df["num_flags"] = df["flags"].apply(len)


# --------------------------------------------------
# 4. Extract individual rule results
# --------------------------------------------------

RULES = [
    "no_search",
    "all_searches_failed",
    "assumption_keywords",
    "malformed_search",
    "no_retrieved_evidence"
]

for rule in RULES:
    df[rule] = df["flags"].apply(
        lambda flags: rule in flags
    )

df["any_rule"] = df[RULES].any(axis=1)

df["incorrect"] = df["exact_match"] == 0


# --------------------------------------------------
# 5. Evaluation metrics
# --------------------------------------------------

def evaluate_rule(predicted, actual):

    tp = int((predicted & actual).sum())
    fp = int((predicted & ~actual).sum())
    fn = int((~predicted & actual).sum())
    tn = int((~predicted & ~actual).sum())

    precision = tp / (tp + fp) if tp + fp else 0

    recall = tp / (tp + fn) if tp + fn else 0

    specificity = tn / (tn + fp) if tn + fp else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    balanced_accuracy = (
        recall + specificity
    ) / 2

    return {
        "triggered": int(predicted.sum()),
        "trigger_rate": predicted.mean(),
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "balanced_accuracy": balanced_accuracy
    }


# --------------------------------------------------
# 6. Evaluate individual and combined rules
# --------------------------------------------------

results = []

for rule in RULES + ["any_rule"]:

    metrics = evaluate_rule(
        df[rule],
        df["incorrect"]
    )

    results.append({
        "rule": rule,
        **metrics
    })


# Reference: flag every query

metrics = evaluate_rule(
    pd.Series(True, index=df.index),
    df["incorrect"]
)

results.append({
    "rule": "always_flag",
    **metrics
})

summary = pd.DataFrame(results)

print("\nRULE-BASED VERIFICATION RESULTS")

print(
    summary.round(4).to_string(index=False)
)


# --------------------------------------------------
# 7. Rule overlap
# --------------------------------------------------

print("\nRULE OVERLAP")

overlap = (
    df[RULES].astype(int).T
    @ df[RULES].astype(int)
)

print(overlap.to_string())


# --------------------------------------------------
# 8. Invalid reasoning paths
# --------------------------------------------------

print("\nINVALID REASONING PATHS")

print(
    (df["action"] == "inspect_trace").sum()
)


# --------------------------------------------------
# 9. Save individual rule results
# --------------------------------------------------

summary.to_csv(
    RESULTS_DIR / "rule_evaluation_summary.csv",
    index=False
)

df.to_csv(
    RESULTS_DIR / "rule_evaluation_per_query.csv",
    index=False
)

overlap.to_csv(
    RESULTS_DIR / "rule_overlap.csv"
)


# --------------------------------------------------
# 10. Verification strategies
# --------------------------------------------------

# Group redundant signals

df["missing_evidence"] = (
    df["no_search"]
    | df["no_retrieved_evidence"]
)

INDEPENDENT_RULES = [
    "missing_evidence",
    "all_searches_failed",
    "assumption_keywords",
    "malformed_search"
]

df["independent_flags"] = (
    df[INDEPENDENT_RULES].sum(axis=1)
)


# Define different intervention strategies

strategies = {

    # Only high-priority signals
    "conservative": (
        df["all_searches_failed"]
        | df["malformed_search"]
    ),

    # Evidence and search-related problems
    "evidence_based": (
        df["missing_evidence"]
        | df["all_searches_failed"]
        | df["malformed_search"]
    ),

    # Potential unsupported assumptions
    "assumption_based": (
        df["assumption_keywords"]
    ),

    # Any detected problem
    "aggressive": (
        df[INDEPENDENT_RULES].any(axis=1)
    ),

    # At least two distinct warning signals
    "multiple_signals": (
        df["independent_flags"] >= 2
    ),

    # Always intervene
    "always_retry": pd.Series(
        True, index=df.index
    ),

    # Never intervene
    "never_retry": pd.Series(
        False, index=df.index
    )
}


# --------------------------------------------------
# 11. Evaluate verification strategies
# --------------------------------------------------

strategy_results = []

for name, predicted in strategies.items():

    df[f"strategy_{name}"] = predicted

    metrics = evaluate_rule(
        predicted,
        df["incorrect"]
    )

    strategy_results.append({
        "strategy": name,
        **metrics
    })

strategy_summary = pd.DataFrame(
    strategy_results
)

print("\nVERIFICATION STRATEGY COMPARISON")

print(
    strategy_summary.round(4).to_string(index=False)
)


# --------------------------------------------------
# 12. Distribution of distinct warning signals
# --------------------------------------------------

print("\nINDEPENDENT FLAGS DISTRIBUTION")

flag_distribution = (
    df.groupby("independent_flags")["exact_match"]
    .agg(["count", "mean"])
    .rename(columns={"mean": "exact_match_rate"})
)

print(flag_distribution.to_string())


# --------------------------------------------------
# 13. Save strategy results
# --------------------------------------------------

strategy_summary.to_csv(
    RESULTS_DIR / "strategy_evaluation_summary.csv",
    index=False
)

df.to_csv(
    RESULTS_DIR / "strategy_evaluation_per_query.csv",
    index=False
)

flag_distribution.to_csv(
    RESULTS_DIR / "flag_distribution.csv"
)

print("\nAll results saved to:", RESULTS_DIR)