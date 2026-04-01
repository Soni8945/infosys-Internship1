# import os
# from dotenv import load_dotenv
# load_dotenv()
# os.getenv("HF_TOKEN")

import os
import getpass
os.environ['HF_TOKEN'] = getpass.getpass()

from  langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_community.utilities import WikipediaAPIWrapper
from langchain_community.tools import WikipediaQueryRun
from langgraph.prebuilt import create_react_agent
from langchain_core.messages import HumanMessage

api_wrapper = WikipediaAPIWrapper(top_k_results=1, doc_content_chars_max=100)

wiki_tool = WikipediaQueryRun(api_wrapper=api_wrapper)

wiki_tool.run({"query": "AI Agents"})

llm = ChatHuggingFace(llm=HuggingFaceEndpoint(repo_id='openai/gpt-oss-20b'))

tools = [wiki_tool]
llm_with_tools = llm.bind_tools([wiki_tool])
result = llm_with_tools.invoke("hello world")
result.content

res = llm_with_tools.invoke("who invented internet ?")
res.content

agent_executor = create_react_agent(llm, tools)
response = agent_executor.invoke({"messages": [HumanMessage(content="Hi!")]})
response['messages'][-1].content

res = agent_executor.invoke({"messages": [HumanMessage(content="What is agentic AI ?")]})
print(res)
print(res['messages'][-1].content)
