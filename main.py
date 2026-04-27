#!/usr/bin/env python3
"""StudyBot — AI study assistant with RAG and agentic tool use."""

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv()

import anthropic

from src.agent.study_agent import StudyAgent
from src.retriever.document_loader import load_documents
from src.retriever.vector_store import VectorStore
from src.utils.logger import get_session_id, log_event

DATA_DIR = ROOT / "data" / "raw"
MODEL = "claude-sonnet-4-6"


def _build_agent() -> StudyAgent:
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        sys.exit(
            "ERROR: ANTHROPIC_API_KEY not set.\n"
            "Copy .env.example to .env and add your key."
        )
    client = anthropic.Anthropic(api_key=api_key)
    chunks = load_documents(DATA_DIR)
    if not chunks:
        print(f"WARNING: No .txt files found in {DATA_DIR}. Add study notes to get started.")
    store = VectorStore(chunks)
    print(f"Loaded {len(chunks)} knowledge chunks from {DATA_DIR.name}/")
    return StudyAgent(client=client, vector_store=store, model=MODEL)


def _print_result(result: dict) -> None:
    confidence = result["confidence"]
    score = confidence.get("score", 0)
    reasoning = confidence.get("reasoning", "")
    print(f"\nStudyBot: {result['answer']}")
    bar = "#" * round(score * 10) + "-" * (10 - round(score * 10))
    print(f"\n[Confidence {score:.0%}] [{bar}] {reasoning}\n")


def run_interactive(agent: StudyAgent) -> None:
    session_id = get_session_id()
    print(f"\nStudyBot ready  (session {session_id})")
    print("Suggestions: 'What is RAG?'  |  'Quiz me on neural networks'  |  'Summarize AI ethics'")
    print("Type 'quit' to exit.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break
        if not user_input:
            continue
        if user_input.lower() in {"quit", "exit", "q"}:
            print("Goodbye!")
            break
        _print_result(agent.chat(user_input))


def run_quiz(agent: StudyAgent, topic: str) -> None:
    print(f"\nGenerating a quiz question on: {topic}")
    result = agent.chat(f"Quiz me with a medium difficulty question about {topic}")
    print(f"\n{result['answer']}")
    input("\nPress Enter to continue...")


def main() -> None:
    parser = argparse.ArgumentParser(description="StudyBot — AI study assistant")
    parser.add_argument("--quiz", metavar="TOPIC", help="Quiz mode on a specific topic")
    parser.add_argument("--ask", metavar="QUESTION", help="Single question, then exit")
    args = parser.parse_args()

    agent = _build_agent()
    log_event("session_start", {"mode": "quiz" if args.quiz else ("ask" if args.ask else "interactive")})

    if args.quiz:
        run_quiz(agent, args.quiz)
    elif args.ask:
        _print_result(agent.chat(args.ask))
    else:
        run_interactive(agent)


if __name__ == "__main__":
    main()
