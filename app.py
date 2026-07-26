from retriever import retrieve_docs
from llm import generate_answer

print("=" * 50)
print("🤖 RAG Chatbot Started")
print("Type 'exit' to quit")
print("=" * 50)

while True:

    query = input("\nYou: ")

    if query.lower() == "exit":
        print("Goodbye!")
        break

    docs = retrieve_docs(query)

    answer = generate_answer(query, docs)

    print("\nBot:", answer)