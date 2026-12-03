
from .rule_based_verifier import RuleBasedVerifier
from .corrective_actions import CorrectiveActions


class VerificationPipeline:

    def __init__(self, model, version="v1"):

        if version not in ("v1", "v2"):
            raise ValueError(f"Unknown verification version: {version}")

        self.verifier = RuleBasedVerifier()
        self.actions = CorrectiveActions(model)
        self.version = version

    def run(
        self,
        query,
        reasoning_path,
        prediction,
        qid=None
    ):

        # 1. Verify original reasoning path
        verification = self.verifier.verify(reasoning_path)

        flags = verification["flags"]
        original_prediction = prediction

        # 2. Initialize verification metadata
        verification_info = {
            "version": self.version,
            "original_prediction": original_prediction,
            "original_flags": flags,
            "correction_attempted": False,
            "action_taken": "none",
            "prediction_changed": False
        }

        # 3. Apply corrective action
        if "no_search" in flags:

            verification_info["correction_attempted"] = True

            if self.version == "v1":

                verification_info["action_taken"] = "force_search"

                reasoning_path, prediction = self.actions.force_search(
                    question=query,
                    reasoning_path=reasoning_path,
                    prediction=prediction,
                    qid=qid
                )

            elif self.version == "v2":

                verification_info["action_taken"] = "force_search_v2"

                reasoning_path, prediction = self.actions.force_search_v2(
                    question=query,
                    reasoning_path=reasoning_path,
                    prediction=prediction,
                    qid=qid
                )

        # 4. Store final results
        verification_info["final_prediction"] = prediction

        verification_info["prediction_changed"] = (
            original_prediction != prediction
        )

        # 5. Verify updated reasoning path
        final_verification = self.verifier.verify(reasoning_path)

        verification_info["final_flags"] = (
            final_verification["flags"]
        )

        return reasoning_path, prediction, verification_info
