"""Run the whole pipeline in the terminal, without Streamlit or a notebook.

    python demo.py                       # the real Nawy file
    python demo.py data/sample_properties.csv   # the Arabic demo file
"""
from __future__ import annotations

import os
import sys

from assistant import LLMAnswerWriter, RealEstateAssistant, GeminiClient
from data_loader import PropertyDataLoader
from database import DatabaseManager
from search import PropertySearchEngine

HERE = os.path.dirname(os.path.abspath(__file__))
REAL_FILE = os.path.join(HERE, "data", "egypt_real_estate_listings_1000.csv")
DEMO_FILE = os.path.join(HERE, "data", "sample_properties.csv")
DATA = sys.argv[1] if len(sys.argv) > 1 else REAL_FILE
if not os.path.exists(DATA):
    DATA = DEMO_FILE


def line(title: str) -> None:
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def main() -> None:
    line("1 + 2) import and clean the file")
    catalog, report = PropertyDataLoader().load(DATA)
    print(f"{report['rows_in']} rows in, {len(catalog)} properties out")
    print("removed:", {key: report[key] for key in
                       ("dropped_duplicates", "dropped_bad_price_or_area", "dropped_unknown_type")})
    print("types:", catalog.count_by_type())
    print("unmapped columns:", report["unmapped_columns"])

    line("3) OOP: polymorphism on the same call")
    for prop in catalog[:2]:
        print(f"  {type(prop).__name__:10} -> {prop.summary()}")

    line("4) SQLite round trip")
    with DatabaseManager(":memory:") as db:
        db.save_catalog(catalog)
        print("rows in database:", db.count())
        print("SQL stats:", db.statistics())
        reloaded = db.load_catalog()
        print("reloaded:", len(reloaded), "objects, first is", type(reloaded[0]).__name__)

    line("5) search")
    engine = PropertySearchEngine(catalog)
    print("embedding backend:", engine.embedding_backend)
    question = "عايز شقة في القاهرة الجديدة 3 غرف مساحتها كبيرة وميزانيتي 4 مليون"
    print("filters read from the sentence:", engine.parser.parse(question))
    for mode in ("filter", "semantic", "hybrid"):
        print(f"\n[{mode}]")
        for hit in engine.search(mode=mode, query=question, top_k=3):
            print(f"  {hit.property.summary()}  ({hit.score:.2f})")

    line("6) assistant (RAG)")
    assistant = RealEstateAssistant(engine, writer=LLMAnswerWriter(GeminiClient()))
    for text in ("عايز شقة في القاهرة الجديدة، تكون 3 غرف، وميزانيتي حوالي 4 مليون.",
                 "فيلا بمسبح وحديقة كبيرة في الشيخ زايد",
                 "عايز شقة في مرسى مطروح بميزانية 500 ألف"):
        answer = assistant.ask(text)
        print(f"\nQ: {text}")
        print(f"filters: {answer.filters} | sources: {answer.sources()}")
        print(answer.text)
    print("\n(writer used:", assistant.writer_name, "- the LLM is skipped when there is no API key)")


if __name__ == "__main__":
    main()
