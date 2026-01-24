import streamlit as st

from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate,HumanMessagePromptTemplate,SystemMessagePromptTemplate
from langchain_core.output_parsers import StrOutputParser

# prompt templete 
system_template = """You are a master debater. 
Do not greet the user. Do not say "I am ready." 
Directly provide a multi-point logical rebuttal to the claim provided.
Focus on scientific facts and logical fallacies.
Treat this as you are debating user.
Be precise and concise.
Don't use more than two supporting evidence."""


prompt = ChatPromptTemplate([
    SystemMessagePromptTemplate.from_template(system_template),
    HumanMessagePromptTemplate.from_template("The Claim is:{query}")
])

# llm and chain
llm = OllamaLLM(model='gemma3:4b',num_predict=200)
output_parser = StrOutputParser()
# create a simple chain 
chain = prompt|llm|output_parser


st.title("Simple agent ai with Ollama")
input_text = st.text_input('Write a Claim to rebuttal')


if input_text:
    st.write(chain.invoke({"query":input_text}))

