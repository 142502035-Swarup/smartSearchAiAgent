import asyncio
import operator
import requests
from typing import List, Tuple, TypedDict, Annotated

import chromadb
from chromadb.utils import embedding_functions

from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

from crawl4ai import AsyncWebCrawler, CrawlerRunConfig, CacheMode
from crawl4ai.content_filter import BM25ContentFilter
from crawl4ai.markdown_generator import DefaultMarkdownGenerator


class Plan(TypedDict):
    steps: List[str]


class PlanExecute(TypedDict):
    input: str
    plan: List[str]
    past_steps: Annotated[List[Tuple[str, str]], operator.add]
    response: str


llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0
)

planner_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "Break the query into step by step actions"),
        ("user", "{query}")
    ]
)

planner = planner_prompt | llm.with_structured_output(Plan)


def get_web_urls(search_term: str, num_results: int = 10) -> list[str]:
    params = {"q": search_term, "format": "json"}
    response = requests.get("http://localhost:4000/search", params=params)
    if response.status_code == 200:
        data = response.json()
        return [r["url"] for r in data.get("results", [])[:num_results]]
    return []


async def crawl_webpages(urls: list[str], prompt: str) -> list[str]:
    bm25_filter = BM25ContentFilter(user_query=prompt, bm25_threshold=1.2)
    md_generator = DefaultMarkdownGenerator(content_filter=bm25_filter)
    config = CrawlerRunConfig(
        markdown_generator=md_generator,
        only_text=True,
        cache_mode=CacheMode.BYPASS
    )
    async with AsyncWebCrawler() as crawler:
        results = await crawler.arun_many(urls, config=config)
    return [r.markdown for r in results if r and r.markdown]


def get_vector_collection():
    ef = embedding_functions.OllamaEmbeddingFunction(
        url="http://localhost:11434/api/embeddings",
        model_name="nomic-embed-text"
    )
    client = chromadb.PersistentClient(path="./web-search-llm-db")
    collection = client.get_or_create_collection(
        name="web_llm",
        embedding_function=ef
    )
    return collection


def add_to_vector_database(docs: list[str]):
    collection = get_vector_collection()
    ids = [f"doc_{i}" for i in range(len(docs))]
    collection.add(documents=docs, ids=ids)


def call_llm(prompt: str, context: str):
    messages = [
        {"role": "system", "content": "Answer only using the given context"},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion:\n{prompt}"}
    ]
    return llm.invoke(messages).content


async def websearch(query: str) -> str:
    plan = planner.invoke({"query": query})
    urls = get_web_urls(query)
    results = await crawl_webpages(urls, query)
    add_to_vector_database(results)
    collection = get_vector_collection()
    qresults = collection.query(query_texts=[query], n_results=5)
    context = "\n\n".join(qresults["documents"][0])
    return call_llm(query, context)


if __name__ == "__main__":
    q = input("Query: ")
    print(asyncio.run(websearch(q)))