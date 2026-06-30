from langchain_groq import ChatGroq
from langchain_core.runnables import RunnableSequence
from langchain_core.prompts import PromptTemplate
import os 
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
load_dotenv()
import streamlit as st

api_key = os.getenv("API_KEY")

model = ChatGroq(api_key=api_key,model="llama-3.3-70b-versatile")

template = PromptTemplate(template="Generate a {tone} email for {topic}.Keep it under {length} words",
                          input_variables=['topic','tone','length'])

parser = StrOutputParser()

chain = template | model | parser

topic = st.text_input("Email Topic")
tone = st.selectbox("Tone", ["Formal", "Casual", "Friendly", "Persuasive"])
length = st.slider("Max word count", 50, 500, 150)

if st.button("Generate Email"):
    if topic:
        with st.spinner("Generating..."):
            result = chain.invoke({'topic':topic,'tone':tone,'length':length})
        st.markdown("Generated Email")
        st.write(result)
    else:
        st.warning("Please enter a topic")








