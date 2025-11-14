import pandas as pd
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
import os

df =  pd.read_csv("kz.csv")
print(df.columns)

embeddings = OllamaEmbeddings(model="nomic-embed-text:latest")
def row_to_text(row):
    return (
        f"Order {row['order_id']} was made by customer {row['user_id']},"
        f" who purchased a {row['product_id']}"
        f" from the brand {row['brand']} from category of {row["category_id"]} category code {row["category_code"]} for price of {row["price"]}" 
    )

text =df.iloc[:1000, :].apply(row_to_text, axis=1).tolist()

documents = [Document(page_content=t) for t in text ]

db_location = './chroma_langchain_db'

add_documents = not os.path.exists(db_location)

vector_db = Chroma(
    collection_name="fitnesstrackersales",
    embedding_function=embeddings,
    persist_directory=db_location
)


if add_documents:
    vector_db.add_documents(documents=documents)

retreiver = vector_db.as_retriever(search_kwargs={"k":3})