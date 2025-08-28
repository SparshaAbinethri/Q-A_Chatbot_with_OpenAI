import os
import streamlit as st
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

# --- LangSmith (optional tracing) ---
os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGCHAIN_API_KEY", "")
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"] = "Q&A Chatbot with OpenAI"

# --- Prompt template ---
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant that helps people find information."),
    ("user", "Question: {question}")
])

def generate_response(question: str, api_key: str, model_name: str, temperature: float, max_tokens: int) -> str:
    # Make sure ChatOpenAI sees the key (either via kwarg or env)
    llm = ChatOpenAI(
        api_key=api_key,          # <— pass key directly
        model=model_name,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    chain = prompt | llm | StrOutputParser()
    return chain.invoke({"question": question})

# --- UI ---
st.title("Q&A Chatbot with OpenAI")
st.sidebar.title("Settings")

api_key = st.sidebar.text_input("Enter your OpenAI API key", type="password")

model_name = st.sidebar.selectbox(
    "Select OpenAI model",
    ("gpt-4o", "gpt-4o-mini", "gpt-4-turbo")  # adjust to what your account has
)

temperature = st.sidebar.slider("Temperature", 0.0, 1.0, 0.7)
max_tokens = st.sidebar.slider("Max Tokens", 50, 2000, 150)

st.write("Any doubts?? Don't hesitate to ask!")
user_input = st.text_input("You : ")

if user_input:
    if not api_key:
        st.error("Please enter your OpenAI API key in the sidebar.")
    else:
        try:
            response = generate_response(user_input, api_key, model_name, temperature, max_tokens)
            st.write(response)
        except Exception as e:
            st.error(f"Error: {e}")
else:
    st.write("Please provide the query to generate answers.")
