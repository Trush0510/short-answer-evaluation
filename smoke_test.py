import json
from short_answer_analyzer import ShortAnswerEvaluator

print("Starting smoke test: loading evaluator and evaluating a simple pair...")

e = ShortAnswerEvaluator()
res = e.evaluate_pair("Paris is the capital of France.", "Paris is the capital of France.")
print(json.dumps(res, indent=2))
print("Smoke test complete.")
