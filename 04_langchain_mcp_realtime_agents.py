
import os
from langchain_openai import ChatOpenAI
from langchain.tools import Tool
from langchain.agents import initialize_agent
from dotenv import load_dotenv

load_dotenv()

llm=ChatOpenAI(model="openai/gpt-4o-mini",
               base_url="https://openrouter.ai/api/v1",
               api_key=os.environ.get("OPENROUTER_API_KEY"))

class MCPServer:
    def __init__(self):
        self.tools={}
    def register(self,name,func):
        self.tools[name]=func
    def call(self,name,arg):
        return self.tools[name](arg)

server=MCPServer()

def stock_price(company):
    data={"apple":190,"nvidia":900,"tesla":250}
    return data.get(company.lower(),"unknown")

server.register("stock_price",stock_price)

def stock_tool(company):
    return server.call("stock_price",company)

tools=[Tool(name="Stock Tool",func=stock_tool,description="Get stock price")]

agent=initialize_agent(tools,llm,agent="zero-shot-react-description",verbose=True)

if __name__=="__main__":
    while True:
        q=input("User: ")
        print(agent.run(q))
