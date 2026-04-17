from agents import build_search_agent, build_reading_agent, writer_chain, critic_chain
from rich import print

def research_pipeline(topic:str)->str:
    state={}
    print(f"Starting research pipeline for topic: {topic}...")
    print(f"Step 1: Building search agent...")
    search_agent=build_search_agent()
    search_results=search_agent.invoke({
        "messages": [("user",f"Find recent, reliable and detailed information about: {topic}. Please provide URLs, titles and snippets of the top 5 results.") ]
    })['messages'][-1].content
    state["search_results"]=search_results
    print(f"Search results obtained: {search_results}")
    print(f"Step 2: Building reading agent...")
    reading_agent=build_reading_agent()
    read_results=reading_agent.invoke({
        "messages": [("user",f"Based on the topic {topic}, read the following web search results : {search_results}. Take the most relevant URL and scrape the content from it . Please provide detailed notes on the topic based on the search results.") ]
    })['messages'][-1].content
    state["read_results"]=read_results
    print(f"Reading agent has scraped the content and provided notes: {read_results}")
    write_results=writer_chain.invoke({"topic": topic, "research": read_results})
    state["write_results"]=write_results
    print(f"Writer agent has generated the report: {write_results}")
    critique_result=critic_chain.invoke({"report": write_results}) 
    state["critique_result"]=critique_result
    print(f"Critic agent has reviewed the report and provided feedback: {critique_result}")   

    return state

if __name__=="__main__":
    topic="The impact of recent advancements in AI on the job market and economy"
    research_pipeline(topic)