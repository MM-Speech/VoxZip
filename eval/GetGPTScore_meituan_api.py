import time
from openai import OpenAI, RateLimitError, APITimeoutError

class GPTScoreEvaluator:
    def __init__(self, model: str = "gpt-4.1"):
        self.model = "gpt-4o-2024-11-20"
        self.client = OpenAI(
            api_key="22044683281794908175",
            base_url="https://aigc.sankuai.com/v1/openai/native",
            timeout=60.0,   # wait at most 60 seconds per request, raise APITimeoutError immediately on timeout
            max_retries=0,  # disable internal SDK retries; controlled uniformly by our outer logic
        )

    def evaluate_model_response(self, question: str, correct_answer: str, model_output: str,
                            has_options: bool = True, options: str = None) -> dict:
        """
        Evaluate the correctness of a model response

        Args:
            question: question text
            correct_answer: correct answer
            model_output: model output
            has_options: True means the question has options, False means it is an open-ended question
            options: option string, e.g. "a. Costa Rica, b. Portugal, c. Italy, d. Thailand"
        """

        if has_options:
            if options is not None:
                prompt = (
    "You are an AI assistant tasked with judging the correctness of a model's response to a multiple-choice question. You are given the question, its answer options, the correct answer, and the model's output. \n"
    "Your evaluation must follow these rules: \n"
    "- If the model's output matches the correct answer (both option letter and content must match, case-insensitive for letters), output 'Correct'.\n"
    "- If the model's output matches one of the options but not the correct answer, output 'Incorrect'.\n"
    "Your output must be a single word chosen strictly from: {{Correct, Incorrect}}. \n"
    "Question: {question}\n"
    "Options: {options}\n"
    "Correct Answer: {correct_answer}\n"
    "Model Output: {model_output}\n"
    )
                print(f"[has options - separated] question: {question}")
                print(f"options: {options}")
            else:
                prompt = (
    "You are an AI assistant who will help me to judge whether a model's answer to a multiple-choice question is correct.\n"
    "You are provided with a question, the correct answer, and the model's output.\n"
    "Your task is to compare the model's output with the correct answer, and determine:\n"
    "- If the model's output matches the correct answer, output 'Correct'.\n"
    "- If the model's output does not match the correct answer, output 'Incorrect'.\n"
    "Your output should be a single word among the following 2 choices: Correct, Incorrect.\n"
    "Question: {question}\n"
    "Correct Answer: {correct_answer}\n"
    "Model Output: {model_output}\n"
    )
                print(f"[has options - embedded] question: {question}")
        else:
            prompt = (
    "You are an AI assistant who will help me to judge whether a model's answer to a multiple-choice question is correct.\n"
    "You are provided with a question, the correct answer, and the model's output.\n"
    "Your task is to compare the model's output with the correct answer, and determine:\n"
    "- If the model's output matches the correct answer, output 'Correct'.\n"
    "- If the model's output does not match the correct answer, output 'Incorrect'.\n"
    "Your output should be a single word among the following 2 choices: Correct, Incorrect.\n"
    "Question: {question}\n"
    "Correct Answer: {correct_answer}\n"
    "Model Output: {model_output}\n"
    )

            print(f"[No options question]: {question}")

        print(f"correct answer: {correct_answer}")
        print(f"model output: {model_output}")

        if has_options and options is not None:
            final_prompt = prompt.format(question=question, options=options, correct_answer=correct_answer, model_output=model_output)
        else:
            final_prompt = prompt.format(question=question, correct_answer=correct_answer, model_output=model_output)

        deadline = time.time() + 7200  # 2h timeout
        max_retries = 10
        retry_count = 0

        while retry_count < max_retries:
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": final_prompt}],
                )
                evaluation = response.choices[0].message.content.strip()
                break
            except RateLimitError as e:
                retry_count += 1
                if retry_count >= max_retries or time.time() >= deadline:
                    raise RuntimeError(f"Rate limit retry exceeded (retries={retry_count}, deadline={'hit' if time.time() >= deadline else 'ok'}): {e}")
                print(f"  warning: rate limit triggered, retrying after 60 seconds... ({retry_count}/{max_retries})")
                time.sleep(60)
            except APITimeoutError as e:
                retry_count += 1
                if retry_count >= max_retries or time.time() >= deadline:
                    raise RuntimeError(f"Request timed out, max retries or 2h deadline reached (retries={retry_count}): {e}")
                print(f"  warning: request timed out, retrying after 5 seconds... ({retry_count}/{max_retries})")
                time.sleep(5)
            except Exception as e:
                retry_count += 1
                if retry_count >= max_retries or time.time() >= deadline:
                    raise RuntimeError(f"API call failed, max retries or 2h deadline reached (retries={retry_count}): {e}")
                print(f"  warning: API call error: {e}, retrying after 5 seconds... ({retry_count}/{max_retries})")
                time.sleep(5)

        print(f"evaluation result: '{evaluation}'")

        if evaluation == "Correct":
            score = 1.0
        elif evaluation in ["Incorrect", "Unknown"]:
            score = 0.0
        else:
            evaluation_clean = evaluation.replace('"', '').replace("'", "").strip()
            if evaluation_clean == "Correct":
                score = 1.0
                evaluation = "Correct"
            else:
                score = 0.0
                evaluation = "Unknown"

        return {
            "evaluation": evaluation,
            "score": score,
            "success": True,
            "error": None,
            "has_options": has_options,
            "options_provided": options is not None
        }


if __name__ == '__main__':
    data = {
        "id": 1,
        "question": "Which Portuguese treat did I mention being most excited to look for on the trip?",
        "correct_answer": "c. Pastel de nata",
        "model_output": " Sounds like you've got quite the list of must-try treats! All those are fantastic options, but if I had to pick a favorite, it would be pastel de nata. It's those flaky, creamy, and sweet pastries that are just hard to resist. I bet you'll find a spot to enjoy it just about everywhere you go in Lisbon. Enjoy trying them all, and have a blast on your trip! If you need more tips or just want to chat, I'm here. Enjoy every bite",
        "options": "a. Cataplana, b. Bacalhau, c. Pastel de nata, d. Bifana",
        "has_options": True
    }

    ScoreEvaluator = GPTScoreEvaluator()
    result = ScoreEvaluator.evaluate_model_response(
        question=data["question"],
        correct_answer=data["correct_answer"],
        model_output=data["model_output"],
        has_options=data["has_options"],
        options=data["options"]
    )
    print(result)
