
import os
from langchain_openai import ChatOpenAI
from ddgs import DDGS
from langgraph.graph import StateGraph
from dotenv import load_dotenv

load_dotenv()

llm=ChatOpenAI(model="openai/gpt-4o-mini",
               base_url="https://openrouter.ai/api/v1",
               api_key=os.environ.get("OPENROUTER_API_KEY"))

def web_search(query):
    with DDGS() as ddgs:
        results=[r["body"] for r in ddgs.text(query,max_results=3)]
    return "\n".join(results)

def calculator(expr):
    return str(eval(expr))

def planner_agent(query):
    prompt=f"Decide if this requires research or calculation: {query}"
    return llm.invoke(prompt).content

def research_agent(query):
    results=web_search(query)
    return llm.invoke(f"Use this info {results} to answer {query}").content

def tool_agent(query):
    if any(x in query for x in ["+","-","*","/","calculate"]):
        expr=query.replace("calculate","").strip()
        return calculator(expr)
    return None

class AgentState(dict):
    pass

def router(state):
    plan=planner_agent(state["query"]).lower()
    if "research" in plan:
        return "research"
    if "calculation" in plan:
        return "tool"
    return "answer"

def research_node(state):
    return {"result":research_agent(state["query"])}

def tool_node(state):
    return {"result":tool_agent(state["query"])}

def answer_node(state):
    return {"result":llm.invoke(state["query"]).content}

graph=StateGraph(AgentState)
graph.add_node("research",research_node)
graph.add_node("tool",tool_node)
graph.add_node("answer",answer_node)
graph.set_conditional_entry_point(router)
graph.set_finish_point("answer")

app=graph.compile()

if __name__=="__main__":
    while True:
        q=input("User: ")
        result=app.invoke({"query":q})
        print("Agent:",result["result"])
