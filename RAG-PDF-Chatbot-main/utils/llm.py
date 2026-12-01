import time
from google.genai import types
from google.genai.errors import ClientError, ServerError

def generate_answer(client, context, question):
    system_prompt = """You are a helpful AI assistant.
Answer the question ONLY from the provided context.
If the answer is not present in the context, reply:
"I couldn't find the answer in the provided document." """

    user_prompt = f"""Context:
{context}

------------------------
Question:
{question}"""

    # Tries primary model first, falls back to Flash-Lite if overloaded
    models_to_try = ["gemini-3.8-flash", "gemini-3.5-flash-lite"]

    for model_name in models_to_try:
        for attempt in range(3):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=user_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_prompt,
                        temperature=0.0,  # Keeps answers strictly factual to the context
                    ),
                )
                return response.text
            except ClientError as e:
                if e.code == 429:
                    break  # Quota/rate limit hit; fall back to next model
                raise
            except ServerError as e:
                if e.code == 503:
                    time.sleep(2 ** (attempt + 1))  # Waits 2s, 4s, then 8s
                    continue
                raise

    return "Service is temporarily busy or quota exceeded. Please try again in a moment."
