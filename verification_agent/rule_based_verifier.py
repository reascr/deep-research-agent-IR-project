import re


class RuleBasedVerifier:

    BEGIN_SEARCH_QUERY = "<|begin_search_query|>"
    END_SEARCH_QUERY = "<|end_search_query|>"

    ASSUMPTION_PATTERN = re.compile(
        r"\b(assume|assuming|assumption|assumptions|"
        r"hypothetical|fabricate|fabricated)\b",
        re.IGNORECASE
    )

    # R1: No search
    def check_no_search(self, steps):
        return not any(
            step.get("search_query")
            for step in steps
        )

    # R2: All searches failed
    def check_all_searches_failed(self, steps):

        searches = [
            step for step in steps
            if step.get("search_query")
        ]

        return bool(searches) and all(
            "no helpful information found"
            in str(step.get("reason_in_docs", "")).lower()
            for step in searches
        )

    # R3: Assumption keywords
    def check_assumptions(self, steps):

        return any(
            self.ASSUMPTION_PATTERN.search(
                str(step.get("think", ""))
            )
            for step in steps
        )

    # R4: Malformed search tokens
    def check_malformed_search(self, steps):

        for step in steps:

            text = str(step.get("think", ""))

            begin = text.count(self.BEGIN_SEARCH_QUERY)
            end = text.count(self.END_SEARCH_QUERY)

            if begin != end:
                return True

        return False

    # R5: No retrieved evidence
    def check_no_evidence(self, steps):

        return not any(
            step.get("doc_ids") or step.get("docs")
            for step in steps
        )

    # Main verification function
    def verify(self, reasoning_path):

        if not isinstance(reasoning_path, list) or not reasoning_path:
            return {
                "verified": False,
                "flags": ["invalid_reasoning_path"],
                "action": "inspect_trace"
            }

        steps = [
            step for step in reasoning_path
            if isinstance(step, dict)
        ]

        if not steps:
            return {
                "verified": False,
                "flags": ["invalid_reasoning_path"],
                "action": "inspect_trace"
            }

        rules = {
            "no_search": self.check_no_search(steps),
            "all_searches_failed": self.check_all_searches_failed(steps),
            "assumption_keywords": self.check_assumptions(steps),
            "malformed_search": self.check_malformed_search(steps),
            "no_retrieved_evidence": self.check_no_evidence(steps)
        }

        flags = [
            name for name, triggered in rules.items()
            if triggered
        ]

        return {
            "verified": not bool(flags),
            "flags": flags,
            "rules": rules,
            "num_flags": len(flags),
            "action": "search_again" if flags else "accept"
        }