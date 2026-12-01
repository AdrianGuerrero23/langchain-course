from typing import List

# Dar formato a la salida de la herramienta de búsqueda con Pydantic y con Field para definir los campos de la clase de salida
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_tavily import TavilySearch # Herramienta de búsqueda de Tavily implementada en langchain

# Importa la clase TavilyClient desde el paquete tavily y crea una instancia de TavilyClient llamada tavily.
"""
from tavily import TavilyClient
tavily = TavilyClient()
"""
@tool
def search_agent(query: str) -> str:
    """
    Tool that searches over internet
    Args:
        query: The query to search for
    Returns:
        The search results
    """
    print(f"Search results for: {query}")
    return tavily.search(query=query)



class Source(BaseModel): # Fuente de datos para la herramienta de búsqueda
    """Schema for a source used by the agent"""

    url: str = Field(..., description="The url of the source")

class AgentResponse(BaseModel): # Resultado de la herramienta de búsqueda
    """Schema for the agent response"""

    answer: str = Field(..., description="The agent's answer to the query")
    sources: List[Source] = Field(default_factory=list, description="The list of sources used by the agent to generate the answer")


#llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0.0)
#llm = ChatGroq(model="qwen/qwen3.8-27b", temperature=0.0)
llm = ChatOllama(model="gemma4:12b", temperature=0.0)

#tools = [search_agent]
tools = [TavilySearch()] #Herramienta de búsqueda de Tavily implementada en langchain

agent =create_agent(model=llm, tools=tools, response_format=AgentResponse)

def main() -> None:
    print("Hello from search-agent!")
    #result = agent.invoke({"messages": [HumanMessage(content="What is the weather in Tokyo?")]})
    result = agent.invoke({"messages": [HumanMessage(content="search for 3 job postings for an ai engineer using langchain in madrid area on linkedin and list their details")]} )

    print(result)

if __name__ == "__main__":
    main()

