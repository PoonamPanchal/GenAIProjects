from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
import os
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_core.output_parsers import PydanticOutputParser
load_dotenv()

apikey = os.getenv("API_KEY")
model = ChatGroq(api_key=apikey,model="llama-3.3-70b-versatile")

class Skills(BaseModel):
    Languages: list[str]       = Field(description="Programming languages")
    Web_Development: list[str] = Field(description="Web development frameworks")
    Databases: list[str]       = Field(description="Databases")
    Tools: list[str]           = Field(description="Tools")
    ORM: list[str]             = Field(description="ORM/ODM libraries")

class Person(BaseModel):
    name:str = Field(description="name of person")
    skills:Skills=Field(description="skills of person")
    Experience:str=Field(description="Experience in years")
    Education:str=Field(description="Qualifications of person")
    Course_work: list[str]=Field(description="Courses")

parser = PydanticOutputParser(pydantic_object= Person)  

template = PromptTemplate(template='''
Poonam Panchal

Languages - C++, Javascript, Python
Web Development - NodeJS, Django,
ReactJS, ExpressJS, HTML, CSS
Databases - MongoDB, PostrgeSQL
Tools - Git, Postman
ORM/ODM - Marshmallow, Mongoose
Experience: 5 years
Education: B.Tech Computer Science
Maharaja Agrasen Institute of Technology
Aug 2017 - July 2021 GPA: 9.3/10
Coursework:
Object Oriented Programming, Operating
Systems, Computer Networks
Class 12th - St. Mary's Convent School
2016 Percentage: 91.2
Class 10th - Vishwa Bandhu Academy
2014 CGPA: 10/10 \n. {format_instruction}                                                                                                  
''',
input_variables= [],
partial_variables= {'format_instruction':parser.get_format_instructions()})

print(template)

chain = template | model | parser

result = chain.invoke({})

print(dict(result))