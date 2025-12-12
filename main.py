import asyncio
from agent import run_agent
from query_expansion import expanded_query


if __name__ == "__main__":
    asyncio.run(run_agent(expanded_query))
