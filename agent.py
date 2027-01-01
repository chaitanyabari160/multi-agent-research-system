from langchain_groq import ChatGroq
from tool import web_search, scrape_url
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StructuredOutputParser
from langchain.agents import create_agent
from dotenv import load_dotenv
from rich import print

load_dotenv()

model = ChatGroq(model_selection = "openai/gpt-oss-120b" , temperature=0)

def build_search_agent():
    return create_agent(
        model=model,
        tool=[web_search]
    )

def build_scrap_agent():
    return create_agent(
        model=model,
        tool=[scrape_url]
    )

writer_prompt = PromptTemplate.from_message([[
    ("system", "You are an expert research writer. Write clear, structured and insightful reports."),
    ("human", """Write a detailed research report on the topic below.

Topic: {topic}

Research Gathered:
{research}

Structure the report as:
- Introduction
- Key Findings (minimum 3 well-explained points)
- Conclusion
- Sources (list all URLs found in the research)

Be detailed, factual and professional."""),
])

writer_chain = writer_prompt | model | StructuredOutputParser

critic_prompt = promptTemplate.from_message([
     ("system", "You are a sharp and constructive research critic. Be honest and specific."),
    ("human", """Review the research report below and evaluate it strictly.

Report:
{report}

Respond in this exact format:

Score: X/10

Strengths:
- ...
- ...

Areas to Improve:
- ...
- ...

One line verdict:
..."""),
])


critic_chain = critic_prompt | model | StructuredOutputParser

