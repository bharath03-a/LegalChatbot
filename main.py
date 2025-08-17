import os
import json
import logging
import tempfile
from typing import TypedDict, List, Any

from dotenv import load_dotenv
import streamlit as st
from pypdf import PdfReader

from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import JsonOutputParser
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langgraph.graph import StateGraph, END

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain.tools.retriever import create_retriever_tool

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

st.set_page_config(page_title="⚖️ Deep Legal Research Bot", layout="wide")

load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

if not TAVILY_API_KEY or not GEMINI_API_KEY:
    st.error("API keys for Tavily and Google Gemini must be set in your environment variables.")
    st.stop()

llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0.1, google_api_key=GEMINI_API_KEY)
tavily_tool = TavilySearchResults(max_results=5, api_key=TAVILY_API_KEY)


def create_knowledge_base(uploaded_files):
    all_texts = []
    for uploaded_file in uploaded_files:
        try:
            # Save to a temporary file to read
            with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                tmp_file_path = tmp_file.name

            # Extract text based on file type
            if uploaded_file.type == "application/pdf":
                reader = PdfReader(tmp_file_path)
                text = "".join(page.extract_text() for page in reader.pages if page.extract_text())
            else: # For .txt, .md, etc.
                with open(tmp_file_path, "r", encoding="utf-8") as f:
                    text = f.read()

            all_texts.append(text)
            os.remove(tmp_file_path) # Clean up the temporary file

        except Exception as e:
            st.error(f"Error processing file {uploaded_file.name}: {e}")
            logger.error(f"Error processing file {uploaded_file.name}: {e}")

    if not all_texts:
        return None

    logger.info(f"Processing text from {len(all_texts)} documents.")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=200)
    chunks = text_splitter.create_documents(all_texts)
    
    logger.info(f"Split documents into {len(chunks)} chunks.")
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vector_store = FAISS.from_documents(documents=chunks, embedding=embeddings)
    
    return vector_store.as_retriever(search_kwargs={"k": 5})

class AgentState(TypedDict):
    messages: List[BaseMessage]
    next: str
    user_query: str
    retriever: Any | None # The retriever is now a primary part of the state
    completed_agents: List[str]

def create_agent(llm, tools, system_prompt: str):
    prompt = ChatPromptTemplate.from_messages([("system", system_prompt), MessagesPlaceholder(variable_name="messages"), MessagesPlaceholder(variable_name="agent_scratchpad"),])
    agent = create_tool_calling_agent(llm, tools, prompt)
    return AgentExecutor(agent=agent, tools=tools, verbose=True, handle_parsing_errors=True)

document_analyst_prompt = """You are a specialized document analyst. Your role is to meticulously analyze the provided legal documents using the `search_documents` tool.
This tool searches the knowledge base created from user-uploaded files. Extract all key facts, identify parties, summarize legal arguments, and note specific clauses relevant to the user's main query.
You must use the `search_documents` tool to answer questions about the provided context."""

case_law_analyst = create_agent(llm, [tavily_tool], """You are an expert case law analyst. Your job is to find and interpret relevant legal precedents. Use the web search tool to find court cases that are relevant to the user's query and the provided document context. Summarize the holdings and reasoning of the most important cases.""")
statutory_analyst = create_agent(llm, [tavily_tool], """You are a statutory and regulatory analyst. Your purpose is to identify and explain relevant statutes, laws, and regulations. Use the web search tool to find federal, state, or local laws that apply to the situation described in the user's query and any provided documents. Provide citations and explain the law's impact.""")
critique_agent = create_agent(llm, [], """You are a senior legal strategist. Review all research findings and provide strategic insights. Identify gaps, suggest additional research areas, and provide recommendations.""")

def agent_node(state: AgentState, agent, name: str):
    logger.info(f"Agent {name} starting execution")
    result = agent.invoke({"messages": state["messages"]})
    logger.info(f"Agent {name} completed execution")
    
    # Ensure we have a valid output
    output_content = result.get("output", "No output generated")
    if isinstance(output_content, str):
        # If it's already a string, use it directly
        content = output_content
    else:
        # If it's a dict or other object, convert to JSON
        try:
            content = json.dumps(output_content, indent=2)
        except (TypeError, ValueError):
            content = str(output_content)
    
    return {
        "messages": [HumanMessage(content=content, name=name)], 
        "completed_agents": state.get("completed_agents", []) + [name]
    }

def document_analysis_node(state: AgentState):
    logger.info("Executing Document Analysis Node")
    if not state.get("retriever"):
        return {
            "messages": [HumanMessage(content="No documents have been loaded. Skipping document analysis.", name="System")],
            "completed_agents": state.get("completed_agents", []) + ["DocumentAnalyst"]
        }

    retriever_tool = create_retriever_tool(
        state["retriever"], "search_documents", "Searches the knowledge base of uploaded legal documents."
    )
    dynamic_document_analyst = create_agent(llm, [retriever_tool], document_analyst_prompt)
    
    # Pass a specific instruction to the analyst
    query_for_analyst = f"Using the available documents, analyze them in relation to this user query: {state['user_query']}"
    modified_state = {**state, "messages": [HumanMessage(content=query_for_analyst)]}
    return agent_node(modified_state, dynamic_document_analyst, "DocumentAnalyst")

def case_law_node(state: AgentState): return agent_node(state, case_law_analyst, "CaseLawAnalyst")
def statutory_node(state: AgentState): return agent_node(state, statutory_analyst, "StatutoryAnalyst")
def critique_node(state: AgentState): return agent_node(state, critique_agent, "CritiqueAgent")

def memo_writer_node(state: AgentState):
    logger.info("Executing Final Memo Writer Node")
    synthesis_prompt = f"""Synthesize all research into a final, professional memo. 
    
    Research History:
    {json.dumps([msg.content for msg in state['messages']], indent=2)}
    
    Create a comprehensive legal research memo with clear sections."""
    final_memo = llm.invoke(synthesis_prompt)
    return {"messages": [final_memo]}

def supervisor_node(state: AgentState):
    logger.info("Executing Supervisor Node")
    completed = state.get("completed_agents", [])
    # The supervisor now checks for a retriever and if the DocumentAnalyst has run
    if state.get("retriever") and "DocumentAnalyst" not in completed:
        next_agent = "DocumentAnalyst"
    elif "CaseLawAnalyst" not in completed:
        next_agent = "CaseLawAnalyst"
    elif "StatutoryAnalyst" not in completed:
        next_agent = "StatutoryAnalyst"
    else: # Logic for critique and finishing remains the same
        last_message = state["messages"][-1]
        if last_message.name == "CritiqueAgent":
            try:
                critique_output = json.loads(last_message.content)
                if critique_output.get("next_step") == "FINISH":
                    next_agent = "MemoWriter"
                else:
                    next_agent = "CaseLawAnalyst" if "case law" in critique_output.get("next_step", "").lower() else "StatutoryAnalyst"
            except (json.JSONDecodeError, KeyError):
                next_agent = "CritiqueAgent"
        else:
            next_agent = "CritiqueAgent"
    
    logger.info(f"Supervisor Decision: Next Agent is {next_agent}")
    return {"next": next_agent}

graph = StateGraph(AgentState)
graph.add_node("DocumentAnalyst", document_analysis_node)
graph.add_node("CaseLawAnalyst", case_law_node)
graph.add_node("StatutoryAnalyst", statutory_node)
graph.add_node("CritiqueAgent", critique_node)
graph.add_node("Supervisor", supervisor_node)
graph.add_node("MemoWriter", memo_writer_node)
graph.add_edge("DocumentAnalyst", "Supervisor")
graph.add_edge("CaseLawAnalyst", "Supervisor")
graph.add_edge("StatutoryAnalyst", "Supervisor")
graph.add_edge("CritiqueAgent", "Supervisor")
graph.add_conditional_edges("Supervisor", lambda x: x["next"], {"DocumentAnalyst": "DocumentAnalyst", "CaseLawAnalyst": "CaseLawAnalyst", "StatutoryAnalyst": "StatutoryAnalyst", "CritiqueAgent": "CritiqueAgent", "MemoWriter": "MemoWriter"})
graph.add_edge("MemoWriter", END)
graph.set_entry_point("Supervisor")
legal_agent_graph = graph.compile()

def run_legal_research_agent(query: str, retriever: Any):
    initial_state = {
        "user_query": query,
        "messages": [HumanMessage(content=query)],
        "retriever": retriever,
        "completed_agents": [],
    }

    # Stream the graph execution
    for step in legal_agent_graph.stream(initial_state, {"recursion_limit": 25}):
        step_name = list(step.keys())[0]
        if step_name != "__end__":
            # Handle different step structures
            step_data = step[step_name]
            if 'messages' in step_data and step_data['messages']:
                step_output = step_data['messages'][-1]
                trace_content = f"### 🕵️‍♂️ Agent: `{step_name}`\n\n"
                try:
                    # Try to parse as JSON first
                    parsed_content = json.loads(step_output.content)
                    trace_content += f"```json\n{json.dumps(parsed_content, indent=2)}\n```"
                except (json.JSONDecodeError, TypeError):
                    # If not JSON, display as plain text
                    trace_content += f"```\n{step_output.content}\n```"
                yield {"type": "trace", "content": trace_content}
            else:
                # Handle case where step doesn't have messages
                trace_content = f"### 🕵️‍♂️ Agent: `{step_name}`\n\n```\nStep completed\n```"
                yield {"type": "trace", "content": trace_content}
        else:
            # Handle final step
            step_data = step[step_name]
            if 'messages' in step_data and step_data['messages']:
                final_memo_message = step_data['messages'][-1]
                if hasattr(final_memo_message, 'content'):
                    for chunk in final_memo_message.content.split():
                        yield {"type": "final_memo", "content": chunk + " "}
            else:
                # Fallback if no final message
                yield {"type": "final_memo", "content": "Research completed."}

st.title("⚖️ Unified Legal Research Bot")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "agent_trace" not in st.session_state:
    st.session_state.agent_trace = []
if "retriever" not in st.session_state:
    st.session_state.retriever = None

with st.sidebar:
    st.header("📚 Knowledge Base")
    st.markdown("Upload multiple documents (.pdf, .txt, .md) to create a searchable knowledge base for the agent.")
    
    uploaded_files = st.file_uploader(
        "Upload your documents here",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True
    )
    
    if st.button("Create Knowledge Base", type="primary"):
        if uploaded_files:
            with st.spinner("Processing documents and building vector store... This may take a moment."):
                st.session_state.retriever = create_knowledge_base(uploaded_files)
            st.success("Knowledge base created successfully!")
        else:
            st.warning("Please upload at least one document.")
    
    if st.session_state.retriever:
        st.success("Knowledge Base is active.")
    else:
        st.info("No knowledge base loaded. The agent will rely on web search only.")

    st.divider()
    st.header("⚙️ Controls")
    show_trace = st.toggle("Show Agent Workflow", value=True)
    
    if show_trace:
        st.subheader("Agent Workflow Trace")
        trace_placeholder = st.container(height=400, border=True)

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Enter your legal query here..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    st.session_state.agent_trace = []
    if show_trace:
        trace_placeholder.empty()
        with trace_placeholder: st.info("🧠 The agent is thinking...")

    with st.chat_message("assistant"):
        response_placeholder = st.empty()
        full_response = ""
        
        # Pass the retriever from session state to the agent runner
        for result in run_legal_research_agent(prompt, st.session_state.retriever):
            if result["type"] == "trace":
                st.session_state.agent_trace.append(result["content"])
                if show_trace:
                    trace_placeholder.markdown("\n\n---\n\n".join(st.session_state.agent_trace))
            elif result["type"] == "final_memo":
                full_response += result["content"]
                response_placeholder.markdown(full_response + "▌")
        
        response_placeholder.markdown(full_response)
        if show_trace:
            with trace_placeholder: st.success("Workflow complete.")
    
    st.session_state.messages.append({"role": "assistant", "content": full_response})