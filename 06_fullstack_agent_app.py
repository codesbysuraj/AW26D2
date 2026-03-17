
import os, json
from fastapi import FastAPI
from pydantic import BaseModel
from openai import OpenAI
from ddgs import DDGS
from dotenv import load_dotenv

load_dotenv()

client=OpenAI(base_url="https://openrouter.ai/api/v1",
              api_key=os.environ.get("OPENROUTER_API_KEY"))

MODEL="openai/gpt-4o-mini"

class MCPServer:
    def __init__(self):
        self.tools={}
    def register(self,name,func):
        self.tools[name]=func
    def call(self,name,args):
        return self.tools[name](**args)

server=MCPServer()

def web_search(query):
    with DDGS() as ddgs:
        results=[r["body"] for r in ddgs.text(query,max_results=3)]
    return "\n".join(results)

def calculator(expression):
    return str(eval(expression))

server.register("web_search",web_search)
server.register("calculator",calculator)

tool_schema=[
{"name":"web_search","description":"search","parameters":{"type":"object","properties":{"query":{"type":"string"}},"required":["query"]}},
{"name":"calculator","description":"math","parameters":{"type":"object","properties":{"expression":{"type":"string"}},"required":["expression"]}}
]

memory=[]

def run_agent(query):
    memory.append({"role":"user","content":query})
    response=client.chat.completions.create(
        model=MODEL,
        messages=memory,
        tools=[{"type":"function","function":t} for t in tool_schema]
    )

    msg=response.choices[0].message

    if msg.tool_calls:
        memory.append(msg)
        call=msg.tool_calls[0]
        name=call.function.name
        args=json.loads(call.function.arguments)
        result=server.call(name,args)

        memory.append({"role":"tool", "tool_call_id": call.id, "name": name, "content":result})

        final=client.chat.completions.create(model=MODEL,messages=memory)
        answer=final.choices[0].message.content
        memory.append({"role":"assistant","content":answer})
        return answer

    answer=msg.content
    memory.append({"role":"assistant","content":answer})
    return answer

app=FastAPI()

class ChatRequest(BaseModel):
    message:str

@app.post("/chat")
def chat(req:ChatRequest):
    return {"response":run_agent(req.message)}
