import sys

from dotenv import load_dotenv

from query import ask, load_rag
from utils.vector_store import cache_exists


def main() -> None:
    load_dotenv()

    if not cache_exists():
        print("No index found. Run: python ingest.py")
        sys.exit(1)

    print("Loading RAG index...")
    load_rag()
    print("Ready. Type your question (or 'quit' to exit).\n")

    while True:
        try:
            question = input("Ask: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye.")
            break

        if not question:
            continue

        if question.lower() in ("quit", "exit"):
            print("Goodbye.")
            break

        try:
            answer = ask(question)
            print(f"\n{answer}\n")
        except Exception as e:
            print(f"\nError: {e}\n")


if __name__ == "__main__":
    main()
