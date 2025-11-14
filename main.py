from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from preprocessing import retreiver
import json

model = ChatOllama(model="llama3.2:latest")

template = """
You are a concise product recommendation assistant. Input context will include: product_name, product_id, category, price, user_intent ("search" or "purchase"), user_history (recent items), and available_inventory. Using that context, suggest exactly three related products the buyer is likely to be interested in.

Rules:
- Output must be a single valid JSON object with these fields:
    - suggestion_type: "upsell" or "cross-sell" or "alternative"
    - product_name
    - product_id
    - category
    - price_estimate
    - match_score: integer 0-100
    - reason: short explanation (<=25 words)
    - top_features: list of up to 3 short phrases
    - compatibility: list of up to 2 compatibility notes (if applicable) or []
    - call_to_action: one line, max 10 words

- Prioritize in-stock items and relevance to the user's intent and history.
- If no suitable suggestion exists, return JSON with suggestion_type=null and a concise reason field.

Example output:
{{"suggestion_type":"cross-sell","product_name":"Wireless Phone Charger Stand","product_id":"CHG-1234","category":"Accessories","price_estimate":"$25-$35","match_score":92,"reason":"Charges phone fast and fits the case—perfect add-on.","top_features":["Fast charging","Case-friendly","Compact stand"],"compatibility":["Qi-enabled phones"],"call_to_action":"Add to cart — only a few left"}}

Here is the relevant context:
{context}

Use the context as a tool for answering:
{questions}

Now produce the JSON suggestion based on the provided context.
"""

prompt = ChatPromptTemplate.from_template(template)
chain = prompt | model

def get_recommendation(question):
    context = retreiver.invoke(question)
    return chain.invoke({"context": context, "questions":question})

# Usage
question = input()
result = get_recommendation(question)
print(result)

with open("recommendation_result.json", "w") as f:
    json.dump(result.content, f, indent=2)