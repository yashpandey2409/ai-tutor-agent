
import os
import httpx
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

BASE_URL = os.getenv(
    "LLM_BASE_URL",
    "http://127.0.0.1:11434/v1"
)

MODEL = os.getenv("LLM_MODEL", "qwen2.5:3b")

print("BASE URL:", BASE_URL)
print("MODEL:", MODEL)

try:
    http_client = httpx.Client(
        trust_env=False,
        timeout=180.0
    )

    client = OpenAI(
        base_url=BASE_URL,
        api_key="ollama",
        http_client=http_client,
        max_retries=0
    )

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "user",
                "content": "Explain RAG in two sentences."
            }
        ],
        temperature=0.3
    )

    print("\nSUCCESS!")
    print(response.choices[0].message.content)

except Exception as e:
    print("\nFAILED!")
    print("Error type:", type(e).__name__)
    print("Error:", repr(e))

    if e.__cause__:
        print("Underlying cause:", repr(e.__cause__))

