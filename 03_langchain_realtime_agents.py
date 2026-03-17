
import os
from langchain_openai import ChatOpenAI
from langchain.tools import tool
from langchain.agents import initialize_agent
from ddgs import DDGS
from dotenv import load_dotenv

load_dotenv()

llm=ChatOpenAI(model="openai/gpt-4o-mini",
               base_url="https://openrouter.ai/api/v1",
               api_key=os.environ.get("OPENROUTER_API_KEY"))

@tool
def web_search(query:str):
    with DDGS() as ddgs:
        return str([r["body"] for r in ddgs.text(query,max_results=3)])

@tool
def calculator(expr:str):
    return str(eval(expr))

tools=[web_search,calculator]

agent=initialize_agent(tools,llm,agent="zero-shot-react-description",verbose=True)

if __name__=="__main__":
    while True:
        q=input("User: ")
        print(agent.run(q))
