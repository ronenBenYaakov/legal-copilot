"""
LawPilot End-to-End Pipeline Script
Dependencies:
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install transformers sentence-transformers accelerate
pip install langchain langgraph langchain-community
pip install chromadb langchain-chroma
pip install neo4j google-search-results
pip install pydantic tiktoken
"""

from typing import List, Dict, Any
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline, BitsAndBytesConfig
from langchain_community.llms import HuggingFacePipeline

# ----------------------------
# Query Expansion (QE) Setup
# ----------------------------
MODEL_ID_QE = "Qwen/Qwen2.5-1.5B-Instruct"
DEVICE = "cuda"

tokenizer_qe = AutoTokenizer.from_pretrained(MODEL_ID_QE, trust_remote_code=True)
model_qe = AutoModelForCausalLM.from_pretrained(
    MODEL_ID_QE,
    device_map="auto" if DEVICE == "cuda" else None,
    torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
    trust_remote_code=True,
)

gen_pipe_qe = pipeline(
    "text-generation",
    model=model_qe,
    tokenizer=tokenizer_qe,
    max_new_tokens=64,
    do_sample=False,
    temperature=0.0,
    return_full_text=False,
)

qwen_llm = HuggingFacePipeline(pipeline=gen_pipe_qe)

_QE_INSTRUCTIONS = """
You are a query-expansion model. Your ONLY job is to rephrase the user query.

Rules:
DO NOT hallucinate information.
ONLY rewrite the user's query.

Output:
ONLY a rephrased query. No lines like "Expand on this question:".
"""

def expand_query(user_situation: str) -> str:
    prompt = _QE_INSTRUCTIONS + "\n\nUser situation:\n" + user_situation.strip()
    return qwen_llm.invoke(prompt)

print("Qwen wrapped for LangChain:", MODEL_ID_QE)

# ----------------------------
# Solver Setup (4-bit quantization)
# ----------------------------
SOLVER_MODEL_ID = "Equall/Saul-7B-Instruct-v1"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
)

solver_tokenizer = AutoTokenizer.from_pretrained(SOLVER_MODEL_ID, trust_remote_code=True)
solver_model = AutoModelForCausalLM.from_pretrained(
    SOLVER_MODEL_ID,
    device_map="auto",
    quantization_config=bnb_config,
    trust_remote_code=True,
)

solver_pipe = pipeline(
    "text-generation",
    model=solver_model,
    tokenizer=solver_tokenizer,
    max_new_tokens=450,
    do_sample=False,
    return_full_text=False,
)

solver_llm = HuggingFacePipeline(pipeline=solver_pipe)
print("Solver (4-bit) wrapped for LangChain:", SOLVER_MODEL_ID)

# ----------------------------
# Neo4j Wiring (optional)
# ----------------------------
from neo4j import GraphDatabase
from neo4j.exceptions import ServiceUnavailable

NEO4J_URI = "bolt://127.0.0.1:7687"
NEO4J_USER = "neo4j"
NEO4J_PASSWORD = "password"

driver = None
try:
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    with driver.session() as session:
        session.run("RETURN 1").single()
    print("Neo4j connected:", NEO4J_URI)
except Exception as e:
    driver = None
    print("Neo4j NOT available. Baseline will use empty communities.")
    print(repr(e))

def fetch_communities(expanded_query: str, limit: int = 5) -> List[Dict[str, Any]]:
    if driver is None:
        return []
    try:
        with driver.session() as session:
            rec = session.run("MATCH (n) RETURN n LIMIT 1").single()
            if rec is None:
                return []
        return []
    except ServiceUnavailable:
        return []

# ----------------------------
# Solver Instructions
# ----------------------------
_SOLVER_INSTRUCTIONS = """
You are LawPilot, an informational legal assistant (NOT a lawyer)
You must:
- Use ONLY the provided context (expanded query + communities)
- Separate Federal vs State references when you use them
- Analyze the user's situation and the relevant laws and provide practical next steps
- Avoid definitive legal conclusions; use cautious language ("may", "often", "depends")

Output includes:
1) Summary of situation (1-2 lines)
2) Likely legal issues (bullets)
3) What to do next (ordered checklist)
4) Deadlines/time-sensitive points (ONLY IF IN CONTEXT)
"""

def solve(user_situation: str) -> str:
    expanded_query = expand_query(user_situation).strip()
    communities = fetch_communities(expanded_query)

    prompt = (
        _SOLVER_INSTRUCTIONS
        + "\n\nExpanded query:\n" + expanded_query
        + "\n\nCommunities (may be empty):\n" + str(communities)
        + "\n\nNow produce the answer."
    )
    return solver_llm.invoke(prompt)

# ----------------------------
# End-to-End Pipeline Test
# ----------------------------
if __name__ == "__main__":
    user_input = """
    yo so my landlord just kept my deposit, i moved out like 45 days ago,
    im in maryland and he wont answer. can he do that? what should i do
    """

    print("=== USER INPUT ===")
    print(user_input.strip())

    expanded_query = expand_query(user_input).strip()
    print("\n=== EXPANDED QUERY ===")
    print(expanded_query)

    communities = fetch_communities(expanded_query)
    print("\n=== COMMUNITIES ===")
    print(communities)

    answer = solve(user_input)
    print("\n=== SOLVER OUTPUT ===")
    print(answer)
