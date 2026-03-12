import os
import asyncio
import markdown
import warnings

# Suppress LangChain agent deprecation (LangGraph recommendation)
warnings.filterwarnings("ignore", category=DeprecationWarning, module="langchain.*")
warnings.filterwarnings("ignore", message=".*LangChain agents will continue.*")
warnings.filterwarnings("ignore", message=".*LangGraph.*")
# Suppress duckduckgo_search rename and backend deprecation (from langchain_community)
warnings.filterwarnings("ignore", module="langchain_community.utilities.duckduckgo_search")
warnings.filterwarnings("ignore", message=".*renamed to `ddgs`.*")
warnings.filterwarnings("ignore", message=".*backend='api' is deprecated.*")

from dotenv import load_dotenv


from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from sse_starlette.sse import EventSourceResponse

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from fastapi import FastAPI, Form, Query, Request
from langchain.agents import initialize_agent, AgentType
from langchain.callbacks.base import BaseCallbackHandler
from langchain_community.tools import DuckDuckGoSearchResults

from langchain.tools import Tool

from starlette.templating import Jinja2Templates


# ---------------------------
# Extra functions
# ---------------------------

def build_agent_with_queue(queue: asyncio.Queue, loop=None):
    ddg = DuckDuckGoSearchResults(output_format="list")

    def duckduckgo_search(query: str) -> str:
        if loop is not None:
            asyncio.run_coroutine_threadsafe(
                queue.put({
                    "event": "status",
                    "data": "searching DuckDuckGo..."
                }),
                loop
            )

        results = ddg.invoke(query)

        if isinstance(results, list):
            trimmed = []
            for item in results[:5]:
                if not isinstance(item, dict):
                    continue

                title = item.get("title", "")
                link = item.get("link", "")
                snippet = item.get("snippet", "")

                trimmed.append(
                    f"Title: {title}\nLink: {link}\nSnippet: {snippet}"
                )
            return "\n\n".join(trimmed)

        return str(results)

    tools = [
        Tool(
            name="DuckDuckGoSearch",
            func=duckduckgo_search,
            description="""
            Search the internet using DuckDuckGo.

            Use this tool whenever the question involves:
            - cricket 
            - sports 
            - recent news
            - sports results
            - elections
            - current events
            - facts after 2023
            - anything requiring fresh or real-time information
            """
        )
    ]

    llm = build_llm()

    agent = initialize_agent(
        tools=tools,
        llm=llm,
        agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
        verbose=True,
        handle_parsing_errors=True
    )

    return agent


class SSETokenCallbackHandler(BaseCallbackHandler):
    def __init__(self, queue: asyncio.Queue):
        self.queue = queue

    def on_llm_new_token(self, token: str, **kwargs):
        if token:
            try:
                self.queue.put_nowait({"event": "token", "data": token})
            except Exception:
                pass

# -----------------------------
# Environment
# -----------------------------

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")


# -----------------------------
# FastAPI App
# -----------------------------

app = FastAPI()
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")


# -----------------------------
# LLM Setup
# -----------------------------


def build_llm(streaming=False, callbacks=None):
    return ChatOpenAI(
        model="gpt-4o-mini",
        api_key=OPENAI_API_KEY,
        max_tokens=1000,
        streaming=streaming,
        callbacks=callbacks or []
    )





# -----------------------------
# Streaming Route
# -----------------------------

@app.get("/stream")
async def stream(query: str = Query(...)):

    queue = asyncio.Queue(maxsize=1000)

    token_handler = SSETokenCallbackHandler(queue)

    streaming_llm = build_llm(
        streaming=True,
        callbacks=[token_handler]
    )

    async def run_pipeline():
        try:
            await queue.put({
                "event": "status",
                "data": "routing question..."
            })

            loop = asyncio.get_running_loop()
            agent = build_agent_with_queue(queue, loop)

            await queue.put({
                "event": "status",
                "data": "thinking..."
            })

            agent_result = await asyncio.to_thread(agent.invoke, {"input": query})
            agent_result = agent_result["output"]

            await queue.put({
                "event": "status",
                "data": "constructing final response..."
            })

            prompt = f"""You are answering the user's question using fresh search results when relevant.

                User question:
                {query}

                Agent result:
                {agent_result}

                Write a concise, direct, helpful answer.
                If the search result is uncertain, say so clearly.
                """

            await queue.put({
                "event": "status",
                "data": "generating answer..."
            })    

            await streaming_llm.ainvoke([HumanMessage(content=prompt)])

            await queue.put({
                "event": "token",
                "data": ""
            })

            await queue.put({
                "event": "done",
                "data": "completed"
            })

        except Exception as e:
            await queue.put({
                "event": "error",
                "data": str(e)
            })

    async def event_generator():
        task = asyncio.create_task(run_pipeline())
        stream_done = False

        try:
            while not stream_done:
                try:
                    message = await asyncio.wait_for(queue.get(), timeout=30)
                except asyncio.TimeoutError:
                    yield {"event": "ping", "data": "", "retry": 15000}
                    continue

                yield {
                    "event": message["event"],
                    "data": message.get("data", ""),
                    "retry": 15000
                }

                if message["event"] in ["done", "error"]:
                    stream_done = True

            try:
                await asyncio.wait_for(task, timeout=1)
            except (asyncio.TimeoutError, asyncio.CancelledError, Exception):
                pass
        except Exception as e:
            yield {"event": "error", "data": str(e), "retry": 15000}

    return EventSourceResponse(
        event_generator(),
        ping=15,
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )


# -----------------------------
# Homepage
# -----------------------------

@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


# -----------------------------
# Non-Streaming Fallback
# -----------------------------

@app.post("/search", response_class=HTMLResponse)
def search(request: Request, query: str = Form(...)):
    agent = build_agent_with_queue(asyncio.Queue(), loop=None)
    result = agent.invoke({"input": query})["output"]
    result_html = markdown.markdown(
        result,
        extensions=["fenced_code", "codehilite"]
    )
    return templates.TemplateResponse(
        "search_result.html",
        {
            "request": request,
            "query": query,
            "result_html": result_html,
        },
    )

