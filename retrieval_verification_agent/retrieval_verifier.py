import json
import time

import torch

from .prompts.verification_prompts import (
    build_verification_prompt
)


VALID_STATUSES = {
    "sufficient",
    "insufficient",
    "uncertain"
}


class RetrievalVerifier:

    def __init__(
    self,
    generator,
    max_new_tokens=256,
    max_reformulations=2
    ):

        # Reuse the original Search-o1 generator
        self.generator = generator
        self.max_new_tokens = max_new_tokens
        self.max_reformulations = max_reformulations


    # --------------------------------------------------
    # 1. Normalize search queries
    # --------------------------------------------------

    @staticmethod
    def normalize_query(query):

        return " ".join(
            str(query).lower().strip().split()
        ).strip("\"'")


    # --------------------------------------------------
    # 2. Rule-based signals
    # --------------------------------------------------

    def extract_rule_signals(self, reasoning_path):

        searches = [
            step for step in reasoning_path
            if step.get("search_query")
        ]

        queries = [
            self.normalize_query(step["search_query"])
            for step in searches
        ]

        failed_searches = 0

        failed_queries = []
        useful_queries = []

        for step in searches:

            evidence = str(
                step.get("reason_in_docs") or ""
            ).lower().strip()

            has_documents = bool(
                step.get("docs")
                or step.get("doc_ids")
            )

            if (
                not has_documents
                or not evidence
                or evidence.startswith(
                    "no helpful information found"
                )
            ):

                failed_searches += 1

                failed_queries.append(
                    step["search_query"]
                )

            else:

                useful_queries.append(
                    step["search_query"]
                )

        reasoning = "\n".join(
            str(step.get("think") or "")
            for step in reasoning_path
        ).lower()

        assumption_keywords = [
            "let's assume",
            "we can assume",
            "we will assume",
            "i will assume",
            "hypothetical",
            "educated guess",
            "without specific information",
            "for simplicity",
            "for the sake of",
            "fabricate"
        ]

        detected_assumptions = [
            keyword
            for keyword in assumption_keywords
            if keyword in reasoning
        ]

        return {
            "no_search": len(searches) == 0,

            "total_searches": len(searches),

            "failed_searches": failed_searches,

            "useful_searches": (
                len(searches) - failed_searches
            ),

            "all_searches_failed": (
                len(searches) > 0
                and failed_searches == len(searches)
            ),

            "repeated_queries": (
                len(queries) - len(set(queries))
            ),

            "failed_queries": failed_queries,

            "useful_queries": useful_queries,

            "assumption_keywords": detected_assumptions
        }


    # --------------------------------------------------
    # 3. Prepare the research trajectory
    # --------------------------------------------------

    @staticmethod
    def prepare_trajectory(reasoning_path):

        trajectory = []

        for step in reasoning_path:

            if not step.get("search_query"):
                continue

            evidence = str(
                step.get("reason_in_docs") or ""
            )

            trajectory.append({
                "search_query": step["search_query"],
                "reported_evidence": evidence[:2000]
            })

        return trajectory


    # --------------------------------------------------
    # 4. Parse JSON output
    # --------------------------------------------------

    @staticmethod
    def parse_output(output):

        text = output.strip()

        if text.startswith("```"):

            text = text.split("\n", 1)[-1]

        if text.endswith("```"):

            text = text[:-3].strip()

        return json.loads(text)


    # --------------------------------------------------
    # 5. Validate verification decision
    # --------------------------------------------------

    def validate_result(self, result, reasoning_path):

        if not isinstance(result, dict):

            raise ValueError("Expected a JSON object")

        if result.get("completeness") not in VALID_STATUSES:

            raise ValueError("Invalid completeness status")

        if type(result.get("should_continue")) is not bool:

            raise ValueError(
                "Invalid continuation decision"
            )

        missing_information = result.get(
            "missing_information"
        )

        if not isinstance(missing_information, list):

            raise ValueError("Invalid missing information")

        if not all(
            isinstance(item, str)
            for item in missing_information
        ):

            raise ValueError("Invalid information gap")

        if not isinstance(result.get("search_query"), str):

            raise ValueError("Invalid search query")

        if not isinstance(result.get("explanation"), str):

            raise ValueError("Invalid explanation")

        query = result["search_query"].strip()

        result.pop("fallback_reason", None)

        result["requires_reformulation"] = False

        if result["should_continue"]:

            if result["completeness"] == "sufficient":

                raise ValueError(
                    "Inconsistent continuation decision"
                )

            if not any(
                item.strip()
                for item in missing_information
            ):

                raise ValueError(
                    "No specific information gap identified"
                )

            if not query:

                raise ValueError(
                    "Missing corrective search query"
                )

            previous_queries = {
                self.normalize_query(step["search_query"])
                for step in reasoning_path
                if step.get("search_query")
            }

            # Detect repeated corrective searches
            # without immediately stopping retrieval.

            if self.normalize_query(query) in previous_queries:

                result["requires_reformulation"] = True

            result["search_query"] = query

        else:

            result["search_query"] = ""

        return result


    # --------------------------------------------------
    # 6. Build a reformulation prompt
    # --------------------------------------------------

    def build_reformulation_prompt(
    self,
    question,
    trajectory,
    previous_queries,
    rejected_queries,
    missing_information,
    rule_signals
    ):

        instructions = """
    Generate a new retrieval query for the missing information.

    Avoid previous and rejected queries.
    Do not simply change or reorder words.

    Change the search strategy:
    - Target specific entities or properties.
    - Discover missing entities.
    - Separate complex constraints.
    - Use alternative terminology.

    Do not calculate the final answer.

    Return only valid JSON:

    {
        "completeness": "insufficient",
        "should_continue": true,
        "missing_information": [],
        "search_query": "",
        "explanation": ""
    }

    If no useful alternative exists, return
    should_continue=false, completeness="uncertain"
    and an empty search_query.

    Keep all fields concise.
    """

        data = {
        "question": question,
        "previous_queries": previous_queries,
        "rejected_queries": rejected_queries,
        "missing_information": missing_information,
        "failed_queries": rule_signals.get(
            "failed_queries", []
            )
        }

        return (
        instructions
        + "\nINPUT:\n"
        + json.dumps(data, ensure_ascii=False)
        )

    # --------------------------------------------------
    # 7. Generate a verification decision
    # --------------------------------------------------

    def generate_decision(
        self,
        prompt,
        reasoning_path
    ):

        messages = [
            {
                "role": "user",
                "content": prompt
            }
        ]

        output, _ = self.generator.generate(
            messages,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
            temperature=1.0
        )

        try:

            result = self.parse_output(output)

            result = self.validate_result(
                result,
                reasoning_path
            )

            result["valid_output"] = True

            result["error"] = None

        except (ValueError, TypeError) as error:

            result = {
                "valid_output": False,

                "completeness": "uncertain",

                "should_continue": False,

                "missing_information": [],

                "search_query": "",

                "explanation": (
                    "The verification output could not "
                    "be validated."
                ),

                "requires_reformulation": False,

                "fallback_reason": "invalid_output",

                "error": str(error)
            }

        return result, output


    # --------------------------------------------------
    # 8. Verify retrieval completeness
    # --------------------------------------------------

    @torch.inference_mode()
    def verify(
        self,
        question,
        reasoning_path,
        candidate_answer
    ):

        start_time = time.perf_counter()

        rule_signals = self.extract_rule_signals(
            reasoning_path
        )

        trajectory = self.prepare_trajectory(
            reasoning_path
        )

        previous_queries = [
            step["search_query"]
            for step in reasoning_path
            if step.get("search_query")
        ]

        prompt = build_verification_prompt(
            question=question,
            reasoning_path=trajectory,
            candidate_answer=candidate_answer,
            rule_signals=rule_signals
        )

        result, output = self.generate_decision(
            prompt,
            reasoning_path
        )

        initial_output = output

        initial_missing_information = list(
            result.get("missing_information", [])
        )

        reformulation_attempts = 0

        rejected_queries = []

        reformulation_history = []

        reformulation_success = False

        # ----------------------------------------------
        # Reformulate repeated queries
        # ----------------------------------------------

        while (
            result.get("valid_output")
            and result.get("should_continue")
            and result.get("requires_reformulation")
            and reformulation_attempts
            < self.max_reformulations
        ):

            rejected_queries.append(
                result["search_query"]
            )

            reformulation_attempts += 1

            reformulation_prompt = (
                self.build_reformulation_prompt(
                    question=question,
                    trajectory=trajectory,
                    previous_queries=previous_queries,
                    rejected_queries=rejected_queries,
                    missing_information=(
                        initial_missing_information
                    ),
                    rule_signals=rule_signals
                )
            )

            result, output = self.generate_decision(
                reformulation_prompt,
                reasoning_path
            )

            normalized_rejected = {
                self.normalize_query(query)
                for query in rejected_queries
            }

            # Also reject queries proposed during
            # earlier reformulation attempts.

            if (
                result.get("valid_output")
                and result.get("should_continue")
                and self.normalize_query(
                    result["search_query"]
                ) in normalized_rejected
            ):

                result["requires_reformulation"] = True

            reformulation_history.append({
                "attempt": reformulation_attempts,

                "proposed_query": result.get(
                    "search_query"
                ),

                "valid_output": result.get(
                    "valid_output"
                ),

                "requires_reformulation": result.get(
                    "requires_reformulation"
                ),

                "should_continue": result.get(
                    "should_continue"
                ),

                "explanation": result.get(
                    "explanation"
                ),

                "raw_output": output
            })

            if (
                result.get("valid_output")
                and result.get("should_continue")
                and not result.get(
                    "requires_reformulation"
                )
            ):

                reformulation_success = True

                break

        # ----------------------------------------------
        # Stop only if the reformulation budget
        # has been exhausted.
        # ----------------------------------------------

        if (
            result.get("should_continue")
            and result.get("requires_reformulation")
        ):

            result["should_continue"] = False

            result["search_query"] = ""

            result["requires_reformulation"] = False

            result["fallback_reason"] = (
                "reformulation_budget_exhausted"
            )

        elif (
            reformulation_attempts > 0
            and not reformulation_success
            and not result.get("should_continue")
            and not result.get("fallback_reason")
        ):

            result["fallback_reason"] = (
                "no_alternative_query"
            )

        # ----------------------------------------------
        # Store verification diagnostics
        # ----------------------------------------------

        result["rule_signals"] = rule_signals

        result["raw_output"] = output

        result["initial_raw_output"] = initial_output

        result["reformulation_attempts"] = (
            reformulation_attempts
        )

        result["reformulation_success"] = (
            reformulation_success
        )

        result["rejected_queries"] = rejected_queries

        result["reformulation_history"] = (
            reformulation_history
        )

        result["llm_calls"] = (
            1 + reformulation_attempts
        )

        result["inference_time"] = (
            time.perf_counter() - start_time
        )

        return result