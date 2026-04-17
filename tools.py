
from langchain.tools import tool
from bs4 import BeautifulSoup
from tavily import TavilyClient
from rich import print
import requests
import os
from dotenv import load_dotenv
load_dotenv()
os.environ["GOOGLE_API_KEY"]=os.getenv("GOOGLE_API_KEY")
os.environ["LANGSMITH_API_KEY"] = os.getenv("LANGCHAIN_API_KEY")
os.environ["LANGSMITH_TRACING"] = "true"
os.environ["HF_TOKEN"]=os.getenv("HF_TOKEN") 

os.environ["TAVILY_API_KEY"]=os.getenv("TAVILY_API_KEY")

tavily=TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

@tool
def web_search(query: str) -> str:
    """Search the web for recent and reliable information on a given topic.
    Returns URLs, titles and snippets."""
    search_results = tavily.search(query=query, max_results=5)
    output=[]
    for result in search_results["results"]:  # Get top 5 results
        output.append(f"Title: {result['title']} \n URL: {result['url']} \n Snippet: {result['content'][:300]}\n")
    return output

# print(web_search.invoke("What is the current war news?"))

@tool
def load_webpage(url:str)->str:
    """Loads the content of a webpage for a given URL for deeper reading"""
    try: 
        response = requests.get(url,timeout=8, headers={'User-Agent': 'Mozilla/5.0'})
        soup = BeautifulSoup(response.text, 'html.parser')
        for tag in soup(['script', 'style', 'header', 'footer', 'nav', 'aside']):
            tag.decompose()
        return soup.get_text(separator=' ', strip=True)[:3000]
    except Exception as e:
        return f"Error occurred while fetching {url}: {e}"
    

# print(load_webpage.invoke("https://www.middleeasteye.net/opinion/iran-war-trumps-antics-offer-no-easy-victory-anyone"))    