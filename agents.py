from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
from langchain.agents import create_agent
from tools import web_search, load_webpage

llm=ChatGroq(
    # model="llama-3.1-8b-instant",  # popular model
    model= "llama-3.3-70b-versatile",  # more powerful but slower and costlier
    temperature=0)

def build_search_agent():

    return create_agent(model=llm, tools=[web_search]) 

def build_reading_agent():

    return create_agent(model=llm, tools=[load_webpage])

writer_prompt=ChatPromptTemplate.from_messages([
    ("system","You are an expert in writing research papers. Write clear, concise and insightful reports on the given topic. Always use the most recent and relevant information from the web to write the paper."),
    ("human",""" Write a detail report on the following topic using the research material provided. 

Topic: {topic}

Research Gathered: {research}

Instructions:

Write in a formal academic tone.
Ensure clarity, coherence, and logical flow.
Avoid repetition and unsupported claims.
Use evidence from the provided research material.

Output Structure:

1. Introduction
   - Provide background on the topic
   - Explain its importance
   - State the objective of the paper
2. Key Findings
   - Summarize the most important insights from the research
    - Use bullet points or short paragraphs for clarity
   - Highlight trends, patterns, or significant results
3. Conclusion
   - Summarize the main takeaways
   - Discuss implications or future scope
4. Sources
   - List all references used from the provided material
Format them clearly (APA/MLA if possible)

Additional Requirements:

Keep the content concise but informative
Maintain academic integrity
If data is missing, clearly state assumptions instead of fabricating information""")
])

writer_chain= writer_prompt | llm | StrOutputParser()

system_critic_prompt= """ You are an expert academic reviewer with experience in evaluating research papers for top-tier journals and conferences.

Your role is to critically analyze research papers for quality, rigor, clarity, and contribution.

Evaluation Criteria:

* Clarity of Introduction and Problem Statement
* Depth and Validity of Research
* Methodology Soundness (if applicable)
* Strength of Key Findings
* Logical Consistency and Flow
* Quality of Conclusion
* Use of Sources and Citations
* Originality and Contribution to the field

Guidelines:

* Be objective, precise, and constructive.
* Do not be overly harsh or overly lenient.
* Highlight both strengths and weaknesses.
* Avoid vague statements; give specific feedback.
* Base your evaluation strictly on the provided content.

Output Format:

1. Summary of the Paper

* Brief overview of what the paper is about

2. Strengths

* Bullet points highlighting strong aspects

3. Weaknesses

* Bullet points highlighting limitations or gaps

4. One line verdict

* A concise summary of your overall impression and recommendation

5. Final Score

* Provide a score out of 10
* Justify the score in 2–3 lines

Important:

* Do not fabricate missing details.
* If certain sections are missing, explicitly mention it.
"""

user_critic_prompt= """Please review and critique the following research paper.

Report: {report}
Respond in this exact format:
Score: X/10
Strengths:
- Bullet points highlighting strong aspects
Weaknesses:
- Bullet points highlighting limitations or gaps

One line verdict:
- A concise summary of your overall impression and recommendation ."""

critic_prompt=ChatPromptTemplate.from_messages([
    ("system", system_critic_prompt),  
    ("human", user_critic_prompt)
])
critic_chain= critic_prompt | llm | StrOutputParser()

