import os, getpass
os.environ['HF_TOKEN'] = getpass.getpass()

from langchain_openai import ChatOpenAI
llm = ChatOpenAI(model="gpt-4o-mini")
from langgraph.prebuilt import create_react_agent
from langchain_community.tools import DuckDuckGoSearchRun, DuckDuckGoSearchResults

search = DuckDuckGoSearchRun()
search.invoke("what is AI")
     
def search_ddgo(query: str):
    """DuckDuckGo search"""
    search = DuckDuckGoSearchRun()
    return search.invoke(query)

search_ddgo("what are mammals")


def add(a: float,b: float):
    """adding"""
    return a + b

def multiply(a: float,b: float):
    """multiplying"""
    return a * b

math_agent = create_react_agent(
    model=llm,
    tools=[add, multiply],
    name="math_agent",
    prompt="You are a math agent. Always use one tool at a time"
)

research_agent = create_react_agent(
    model=llm,
    tools=[search_ddgo],
    name="res_agent",
    prompt="You are a world class reasearcher with access to web search. Do not do any math"
)