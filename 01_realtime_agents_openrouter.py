
import os, json
from openai import OpenAI
from ddgs import DDGS
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ.get("OPENROUTER_API_KEY"))
MODEL="openai/gpt-4o-mini"

def is_weather_query(query):
    q = query.lower()
    return "weather" in q or "temperature" in q or "forecast" in q

def web_search(query):
    with DDGS() as ddgs:
        results=[r["body"] for r in ddgs.text(query,max_results=3)]
    return "\n".join(results)

def calculator(expression):
    return str(eval(expression))

TOOLS={"web_search":web_search,"calculator":calculator}

tool_schema=[
{"name":"web_search","description":"search internet","parameters":{"type":"object","properties":{"query":{"type":"string"}},"required":["query"]}},
{"name":"calculator","description":"math","parameters":{"type":"object","properties":{"expression":{"type":"string"}},"required":["expression"]}}
]

memory=[]

def agent(query):
    memory.append({"role":"user","content":query})
    request_args = {
        "model": MODEL,
        "messages": memory,
        "tools": [{"type":"function","function":t} for t in tool_schema]
    }
    if is_weather_query(query):
        request_args["tool_choice"] = {"type": "function", "function": {"name": "web_search"}}

    response=client.chat.completions.create(
        **request_args
    )
    msg=response.choices[0].message

    if msg.tool_calls:
        memory.append(msg)
        call=msg.tool_calls[0]
        name=call.function.name
        args=json.loads(call.function.arguments)
        result=TOOLS[name](**args)

        memory.append({"role":"tool", "tool_call_id": call.id, "name": name, "content":result})
        final=client.chat.completions.create(model=MODEL,messages=memory)

        answer=final.choices[0].message.content
        memory.append({"role":"assistant","content":answer})
        return answer

    answer=msg.content
    memory.append({"role":"assistant","content":answer})
    return answer

if __name__ == "__main__":
    while True:
        try:
            user_input = input("\nYou: ")
            if user_input.lower() in ("exit", "quit"):
                break
            print(f"Agent: {agent(user_input)}")
        except KeyboardInterrupt:
            break
