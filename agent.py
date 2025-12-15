import json
from config import HF_CLIENT, valid_questions_collection, google_collection
from google_search import search_google
from chroma_store import search_chroma

def load_prompt(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        return f.read()

async def run_agent(user_query, prompt_file="question_generator_prompt.txt"):
    system_prompt = load_prompt(prompt_file)

    tools = [
        {
            "type": "function",
            "function": {
                "name": "search_chroma",
                "description": "Retrieve relevant legal/regulation context from ChromaDB.",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "search_google",
                "description": "Fallback search when ChromaDB has no relevant context.",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "lookup_valid_questions",
                "description": "Find relevant missing-information questions from the valid questions DB",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"]
                }
            }
        }
    ]

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_query}
    ]

    completion = HF_CLIENT.chat.completions.create(
        model="Qwen/Qwen2.5-7B-Instruct",
        messages=messages,
        tools=tools,
        tool_choice="auto",
        temperature=0.2
    )

    msg = completion.choices[0].message
    messages.append(msg)

    if msg.tool_calls:
        for call in msg.tool_calls:
            args = json.loads(call.function.arguments)
            tool_name = call.function.name

            if tool_name == "search_chroma":
                text = await search_chroma(args["query"], google_collection)
                if not text:
                    text = await search_google(args["query"])
                messages.append({"role": "tool", "tool_call_id": call.id, "content": text})

            elif tool_name == "search_google":
                text = await search_google(args["query"])
                messages.append({"role": "tool", "tool_call_id": call.id, "content": text})

            elif tool_name == "lookup_valid_questions":
                text = await search_chroma(args["query"], valid_questions_collection)
                messages.append({"role": "tool", "tool_call_id": call.id, "content": text})

    final = HF_CLIENT.chat.completions.create(
        model="Qwen/Qwen2.5-7B-Instruct",
        messages=messages,
        temperature=0.2
    )

    print(final.choices[0].message.content)
    return final.choices[0].message.content, messages
