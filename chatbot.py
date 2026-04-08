import requests
from pydantic import BaseModel

from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain.agents import create_agent
from langgraph.checkpoint.memory import MemorySaver


# --------------------------------------------------------------------------- #
# Structured models
# --------------------------------------------------------------------------- #


class PokemonInfo(BaseModel):
    name: str
    id: int
    types: list[str]
    abilities: list[str]
    height_m: float
    weight_kg: float
    base_stats: dict[str, int]


class ChatResponse(BaseModel):
    """Structured response returned by the agent for every message."""

    answer: str
    """The main reply to show the user."""
    pokemon_referenced: list[str]
    """Names of any Pokemon mentioned or looked up in this response."""
    fun_fact: str | None
    """An optional fun fact about the Pokemon(s) discussed, if relevant."""


# --------------------------------------------------------------------------- #
# Tool
# --------------------------------------------------------------------------- #


@tool
def get_pokemon(name: str) -> str:
    """Fetch details about a Pokemon from the PokeAPI by name or Pokedex ID."""
    response = requests.get(
        f"https://pokeapi.co/api/v2/pokemon/{name.lower().strip()}",
        timeout=10,
    )
    if response.status_code == 404:
        return f"Pokemon '{name}' was not found. Please check the name or ID."
    response.raise_for_status()

    data = response.json()
    info = PokemonInfo(
        name=data["name"].capitalize(),
        id=data["id"],
        types=[t["type"]["name"] for t in data["types"]],
        abilities=[a["ability"]["name"] for a in data["abilities"]],
        height_m=data["height"] / 10,
        weight_kg=data["weight"] / 10,
        base_stats={s["stat"]["name"]: s["base_stat"] for s in data["stats"]},
    )
    return info.model_dump_json(indent=2)


# --------------------------------------------------------------------------- #
# LLM + agent with built-in memory (MemorySaver)
# --------------------------------------------------------------------------- #

llm = ChatOllama(
    model="llama3.2:latest",
)

SYSTEM_PROMPT = (
    "You are a helpful assistant with access to live Pokemon data. "
    "When the user asks about a Pokemon, use the get_pokemon tool to fetch accurate data, "
    "to fetch accurate data, then present the results in a clean, "
    "readable format. Remember the context of the whole conversation."
)

agent = create_agent(
    model=llm,
    tools=[get_pokemon],
    system_prompt=SYSTEM_PROMPT,
    checkpointer=MemorySaver(),
)

config = {"configurable": {"thread_id": "default"}}


# --------------------------------------------------------------------------- #
# CLI loop
# --------------------------------------------------------------------------- #

print("Chatbot ready! Ask me about any Pokemon (e.g. 'Tell me about Pikachu').")
print("Type 'exit' or 'quit' to stop.\n")

while True:
    user_input = input("You: ").strip()
    if not user_input:
        continue
    if user_input.lower() in ("exit", "quit"):
        print("Goodbye!")
        break
    result = agent.invoke(
        {"messages": [HumanMessage(content=user_input)]}, config=config
    )
    print(f"Bot: {result['messages'][-1].content}\n")
