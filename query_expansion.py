import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    base_url="https://router.huggingface.co/v1",
    api_key=os.environ["HF_TOKEN"],
)

prompt_file = "query_expander_prompt.txt"

with open(prompt_file, "r", encoding="utf-8") as f:
    base_prompt = f.read()

user_query = input("Enter your query: ")

full_prompt = base_prompt + "\nUser Query: " + user_query

completion = client.chat.completions.create(
    model="Qwen/Qwen2.5-1.5B-Instruct:featherless-ai",
    messages=[
        {
            "role": "user",
            "content": full_prompt
        }
    ],
)

expanded_query = completion.choices[0].message.content
print(expanded_query)
print('--------------------')