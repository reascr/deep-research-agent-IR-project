
from utils.general_utils import passages2string


class CorrectiveActions:

    def __init__(self, model):
        self.model = model

    # ==================================================
    # FORCE SEARCH V1
    # ==================================================

    def force_search(
        self,
        question,
        reasoning_path,
        prediction,
        qid=None
    ):

        # 1. Force retrieval
        search_docs, ranked_list = self.model._search_for_step(
            question,
            qid=qid
        )

        # 2. Store additional retrieval step
        correction_step = {
            "think": "Forced retrieval by verification agent.",
            "search_query": question,
            "docs": search_docs,
            "corrective_action": "force_search"
        }

        if ranked_list is not None:
            correction_step["ranked_list"] = ranked_list

        updated_path = list(reasoning_path)
        updated_path.append(correction_step)

        # 3. Fallback if retrieval fails
        if not search_docs:
            return updated_path, prediction

        # 4. Convert documents into text
        docs_text = passages2string(search_docs)

        # 5. Build correction prompt
        prompt = rf"""
You are revising an answer to a Total Recall Question
Answering task.

Original question:
{question}

Previous answer:
{prediction}

Retrieved evidence:
{docs_text}

Instructions:
- Reconsider the previous answer using the evidence.
- Identify all relevant entities satisfying the question.
- Do not invent unsupported entities.
- Correct the previous answer if necessary.
- Respect all conditions and constraints in the question.
- If the question requires counting or aggregation,
  calculate the final value.
- Return the final answer in \boxed{{answer}} format.
"""

        messages = [
            {"role": "user", "content": prompt}
        ]

        # 6. Reuse existing LLM
        output_text, _ = self.model.generator.generate(
            messages,
            temperature=0.7
        )

        # 7. Extract corrected answer
        corrected_prediction = self.model.get_boxed_answer(
            output_text
        )

        # 8. Fallback if generation fails
        final_prediction = (
            corrected_prediction
            if corrected_prediction
            else prediction
        )

        updated_path.append({
            "think": self.model.get_last_think(output_text)
                     or output_text,
            "prediction": final_prediction,
            "corrective_action": "force_search",
            "correction_generated": bool(corrected_prediction)
        })

        return updated_path, final_prediction

    # ==================================================
    # V2: EVIDENCE CHECK
    # ==================================================

    def check_evidence(self, question, docs):

        if not docs:
            return False, None

        docs_text = passages2string(docs)

        evidence = self.model.reason_in_documents(
            [{"think": "Find evidence relevant to the question."}],
            question,
            docs_text
        )

        if not evidence or not evidence.strip():
            return False, evidence

        if "no helpful information found" in evidence.lower():
            return False, evidence

        return True, evidence

    # ==================================================
    # V2: QUERY REFORMULATION
    # ==================================================

    def reformulate_query(self, question):

        prompt = f"""
Rewrite the following question as an effective
search query for a Wikipedia retrieval system.

Question:
{question}

Instructions:
- Focus on the relevant entities and properties.
- Remove unnecessary question wording.
- Preserve important dates and constraints.
- Do not answer the question.
- Return only the reformulated search query.
"""

        messages = [
            {"role": "user", "content": prompt}
        ]

        output_text, _ = self.model.generator.generate(
            messages,
            temperature=0.1,
            max_new_tokens=128
        )

        return output_text.strip()

    # ==================================================
    # FORCE SEARCH V2
    # ==================================================

    def force_search_v2(
        self,
        question,
        reasoning_path,
        prediction,
        qid=None
    ):

        updated_path = list(reasoning_path)

        search_query = question
        useful_evidence = False
        evidence = None

        # Maximum of two additional searches
        for attempt in range(2):

            # 1. Retrieve documents
            search_docs, ranked_list = self.model._search_for_step(
                search_query,
                qid=qid
            )

            # 2. Check evidence quality
            useful_evidence, evidence = self.check_evidence(
                question,
                search_docs
            )

            # 3. Store retrieval and evidence assessment
            correction_step = {
                "think": "Forced retrieval with evidence check.",
                "search_query": search_query,
                "docs": search_docs,
                "reason_in_docs": evidence,
                "corrective_action": "force_search_v2",
                "search_attempt": attempt + 1,
                "useful_evidence": useful_evidence
            }

            if ranked_list is not None:
                correction_step["ranked_list"] = ranked_list

            updated_path.append(correction_step)

            # 4. Stop searching if evidence is useful
            if useful_evidence:
                break

            # 5. Reformulate after first unsuccessful search
            if attempt == 0:

                new_query = self.reformulate_query(question)

                if (
                    not new_query
                    or new_query.lower() == search_query.lower()
                ):
                    break

                search_query = new_query

        # 6. Keep original prediction if evidence is insufficient
        if not useful_evidence:

            updated_path.append({
                "think": "Insufficient evidence for correction.",
                "prediction": prediction,
                "corrective_action": "force_search_v2",
                "correction_generated": False,
                "fallback_reason": "insufficient_evidence"
            })

            return updated_path, prediction

        # 7. Generate revised answer using retrieved evidence
        docs_text = passages2string(search_docs)

        prompt = rf"""
You are revising an answer to a Total Recall Question
Answering task.

Original question:
{question}

Previous answer:
{prediction}

Retrieved documents:
{docs_text}

Extracted evidence:
{evidence}

Instructions:
- Reconsider the previous answer using the evidence.
- Identify all relevant entities satisfying the question.
- Verify every condition and constraint.
- Do not fabricate missing information.
- Do not interpret missing evidence as a count of zero.
- Check all numerical comparisons and calculations.
- Only change the previous answer when the evidence
  supports the correction.
- If evidence is insufficient, keep the previous answer.
- Return the final answer in \boxed{{answer}} format.
"""

        messages = [
            {"role": "user", "content": prompt}
        ]

        output_text, _ = self.model.generator.generate(
            messages,
            temperature=0.7
        )

        # 8. Extract revised prediction
        corrected_prediction = self.model.get_boxed_answer(
            output_text
        )

        # 9. Fallback if generation fails
        final_prediction = (
            corrected_prediction
            if corrected_prediction
            else prediction
        )

        # 10. Store correction results
        updated_path.append({
            "think": self.model.get_last_think(output_text)
                     or output_text,
            "prediction": final_prediction,
            "corrective_action": "force_search_v2",
            "correction_generated": bool(corrected_prediction),
            "prediction_changed": final_prediction != prediction
        })

        return updated_path, final_prediction
