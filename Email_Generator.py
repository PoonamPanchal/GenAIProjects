from langchain_groq import ChatGroq
from langchain_core.runnables import RunnableSequence
from langchain_core.prompts import PromptTemplate
import os 
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
load_dotenv()

api_key = os.getenv("API_KEY")

model = ChatGroq(api_key=api_key,model="llama-3.3-70b-versatile")

email_topic = input("what is your email topic:")

template = PromptTemplate(template="Generate an email for {email_topic} in formal tone.",
                          input_variables=['email_topic'])

parser = StrOutputParser()

chain = RunnableSequence(template,model,parser)

result = chain.invoke({'email_topic':email_topic})

print(result)





