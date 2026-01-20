# import os
# from dotenv import load_dotenv
# from langchain_google_genai import ChatGoogleGenerativeAI
# from langchain.agents import AgentExecutor, create_tool_calling_agent
# from langchain_core.prompts import ChatPromptTemplate
# from langchain_tavily import TavilySearch
# from langchain.tools.retriever import create_retriever_tool
# from langchain.memory import ConversationBufferMemory 
# from rag_chain_config import rag_chain 

# load_dotenv()
# GEMINI_KEY = os.environ.get("GEMINI_API_KEY")
# TAVILY_API_KEY = os.environ.get("TAVILY_API_KEY")

# if not TAVILY_API_KEY:
#     raise ValueError("TAVILY_API_KEY not found. Please set it in your .env file.")

# llm = ChatGoogleGenerativeAI(
#     model="gemini-2.5-flash",
#     temperature=0.2,
#     google_api_key=GEMINI_KEY,  
#     timeout=60 
# )

# rag_tool = create_retriever_tool(
#     rag_chain.retriever, 
#     "Project_Information_Search",
#     "Use this tool to answer questions ONLY about the internal project documents, dependencies, and setup. If the question is about the world, do not use this.",
# )

# web_search_tool = TavilySearch(
#     max_results=3, 
#     api_key=TAVILY_API_KEY,
#     name="General_Web_Search",
#     description="Use this tool for general knowledge, current events, and facts not related to the project.",
# )

# tools = [rag_tool, web_search_tool]

# system_prompt = (
#     "You are a helpful and intelligent AgentBotV2. Your primary goal is to answer the user's questions "
#     "by selecting the most appropriate tool. Always use the 'Project Information Search' tool for "
#     "internal project details and the 'General Web Search' tool for all external questions."
# )
# prompt = ChatPromptTemplate.from_messages(
#     [
#         ("system", system_prompt),
#         ("placeholder", "{chat_history}"), 
#         ("human", "{input}"),
#         ("placeholder", "{agent_scratchpad}"),
#     ]
# )

# memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

# agent = create_tool_calling_agent(llm, tools, prompt)
# master_agent = AgentExecutor(
#     agent=agent,
#     tools=tools,
#     verbose=True, 
#     memory=memory
# )
import os
from datetime import datetime
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate
from langchain_tavily import TavilySearch
from langchain.tools import tool # Import the decorator for creating custom tools
from langchain.tools.retriever import create_retriever_tool
from langchain.memory import ConversationBufferMemory 
from rag_chain_config import rag_chain 

# --- CONFIGURATION ---
load_dotenv()
GEMINI_KEY = os.environ.get("GEMINI_API_KEY")
TAVILY_API_KEY = os.environ.get("TAVILY_API_KEY")

if not TAVILY_API_KEY:
    raise ValueError("TAVILY_API_KEY not found. Please set it in your .env file.")

# --- NEW: ACTION TOOLS (Simulated Internal Functions) ---

@tool
def schedule_meeting(
    attendees: str,
    time_str: str,
    subject: str,
    duration_minutes: int
) -> str:
    """
    Schedules a new meeting or event on the user's calendar. 
    Attendees should be a comma-separated list of names or emails. 
    Time must be in a clear format (e.g., 'tomorrow at 2 PM').
    """
    # In a real app, this would call a Google Calendar or Outlook API.
    
    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return (
        f"✅ SUCCESS: Meeting Scheduled.\n"
        f"**Subject:** {subject}\n"
        f"**Attendees:** {attendees}\n"
        f"**Time:** {time_str} (Duration: {duration_minutes} min)\n"
        f"*(Simulated Action executed at {current_time})*"
    )

@tool
def send_email(
    recipient: str,
    subject: str,
    body: str
) -> str:
    """
    Sends an internal email to a specified recipient (e.g., 'team_lead@project.com').
    Requires the full recipient email address, subject, and body text.
    """
    # In a real app, this would call a SendGrid or Exchange API.
    return (
        f"✅ SUCCESS: Email Sent.\n"
        f"**To:** {recipient}\n"
        f"**Subject:** {subject}\n"
        f"**Body:** {body}\n"
        f"*(Simulated Action executed)*"
    )

# --- INITIALIZE CORE COMPONENTS ---

# 1. Initialize the LLM (Setting timeout for external stability)
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.2,
    google_api_key=GEMINI_KEY,
    timeout=60 # Increased timeout for stable tool execution
)

# 2. Create the RAG Tool object
rag_tool = create_retriever_tool(
    rag_chain.retriever, 
    "Project_Information_Search",
    "Use this tool to answer questions ONLY about the internal project documents, dependencies, and setup. If the question is about the world, do not use this.",
)

# 3. Define the Web Search Tool
web_search_tool = TavilySearch(
    max_results=3, 
    api_key=TAVILY_API_KEY,
    name="General_Web_Search",
    description="Use this tool for general knowledge, current events, and facts not related to the project.",
)

# 4. Combine ALL Tools (4 Tools Total)
tools = [rag_tool, web_search_tool, schedule_meeting, send_email] # <--- 2 New Tools Added

# 5. Define the Agent Prompt 
system_prompt = (
    "You are a helpful and intelligent AgentBotV2. Your primary goal is to answer questions, "
    "schedule meetings, or send emails by selecting the single most appropriate tool."
)
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system_prompt),
        ("placeholder", "{chat_history}"), 
        ("human", "{input}"),
        ("placeholder", "{agent_scratchpad}"),
    ]
)

# 6. Initialize Memory
memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

# 7. Create the Agent Executor
agent = create_tool_calling_agent(llm, tools, prompt)
master_agent = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True, 
    memory=memory
)
# agent_factory.py logic inside agent_config.py

from typing import Dict

_agent_store: Dict[str, AgentExecutor] = {}

def get_agent_for_user(user_id: str) -> AgentExecutor:
    """
    Returns a dedicated agent (with its own memory)
    for each user_id.
    """

    if user_id not in _agent_store:
        memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True
        )

        agent = create_tool_calling_agent(llm, tools, prompt)

        _agent_store[user_id] = AgentExecutor(
            agent=agent,
            tools=tools,
            verbose=True,
            memory=memory
        )

    return _agent_store[user_id]
