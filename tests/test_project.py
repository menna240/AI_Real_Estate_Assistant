"""Checks for the AI Real Estate Assistant.

Run it from the project folder with one command:

    python tests/test_project.py

Every check prints one line, and the script exits with a non-zero code if any
check fails.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import pandas as pd  # noqa: E402

from assistant import RealEstateAssistant, TemplateAnswerWriter  # noqa: E402
from data_loader import PropertyDataLoader  # noqa: E402
from database import DatabaseManager  # noqa: E402
from models import Apartment, OtherProperty, Property, PropertyCatalog, Villa  # noqa: E402
from search import PropertySearchEngine  # noqa: E402

REAL_FILE = os.path.join(ROOT, "data", "egypt_real_estate_listings_1000.csv")
FAILURES = []


def check(name, condition, detail=""):
    print(("PASS  " if condition else "FAIL  ") + name + ((" :: " + str(detail)) if detail else ""))
    if not condition:
        FAILURES.append(name)


def main():
    raw = pd.read_csv(REAL_FILE, encoding="utf-8-sig")
    loader = PropertyDataLoader()
    clean, report = loader.clean(raw)

    # ---- 1. the cleaner on the real file -------------------------------
    print("\n1. Cleaning the real file")
    check("1000 rows in, 904 rows out", (report["rows_in"], report["rows_out"]) == (1000, 904),
          f'{report["rows_in"]} -> {report["rows_out"]}')
    check("1 row dropped for an unknown type", report["dropped_unknown_type"] == 1,
          report["dropped_unknown_type"])
    check("90 rows dropped for no price or area", report["dropped_bad_price_or_area"] == 90,
          report["dropped_bad_price_or_area"])
    check("5 duplicate rows removed", report["dropped_duplicates"] == 5,
          report["dropped_duplicates"])
    types = clean["property_type"].value_counts().to_dict()
    check("type split 568 / 302 / 34",
          (types.get("apartment"), types.get("villa"), types.get("other")) == (568, 302, 34), types)
    finishing = clean["finishing"].value_counts().to_dict()
    check("Semi-Finished is kept as semi_finished, not merged into finished",
          finishing.get("semi_finished") == 59, finishing)
    check("furnished values survive cleaning",
          int(clean["furnished"].eq(True).sum()) == 77 and int(clean["furnished"].eq(False).sum()) == 313,
          f'true={int(clean["furnished"].eq(True).sum())} false={int(clean["furnished"].eq(False).sum())}')
    check("property ids are unique", clean["property_id"].is_unique, len(clean))

    # ---- 2. cleaning again changes nothing -----------------------------
    print("\n2. Cleaning the cleaned table again")
    again, report2 = loader.clean(clean)
    check("same row count", len(again) == 904, len(again))
    check("same type split", again["property_type"].value_counts().to_dict() == types)
    check("same finishing split", again["finishing"].value_counts().to_dict() == finishing)

    # ---- 3. the OOP contract -------------------------------------------
    print("\n3. OOP contract")
    catalog, errors = PropertyCatalog([]), []
    from data_loader import build_catalog
    catalog, errors = build_catalog(clean)
    check("904 objects built with no errors", len(catalog) == 904 and not errors,
          f"{len(catalog)} objects, {len(errors)} errors")
    raised = False
    try:
        Property(property_id="x", title="t", city="c", district="d", price=1, area=1,
                 bedrooms=1, bathrooms=1)
    except TypeError:
        raised = True
    check("the abstract Property cannot be instantiated", raised)
    apartment = next(p for p in catalog if isinstance(p, Apartment))
    villa = next(p for p in catalog if isinstance(p, Villa))
    other = next(p for p in catalog if isinstance(p, OtherProperty))
    check("every object is also a Property",
          all(isinstance(p, Property) for p in (apartment, villa, other)))
    check("the three subclasses answer summary() differently",
          len({apartment.summary(), villa.summary(), other.summary()}) == 3)
    refused = False
    try:
        Apartment(property_id="y", title="t", city="c", district="d", price=-5, area=100,
                  bedrooms=2, bathrooms=1)
    except ValueError:
        refused = True
    check("the price setter refuses a negative price", refused)

    # ---- 4. filter search ----------------------------------------------
    print("\n4. Filter search")
    engine = PropertySearchEngine(catalog)
    filters = {"property_type": "apartment", "city": "New Cairo",
               "price_max": 4_500_000, "bedrooms_min": 3}
    hits = engine.search(mode="filter", query="", filters=filters, top_k=10)
    check("filter search finds matches", len(hits) > 0, len(hits))
    check("every filter hit satisfies the filters",
          all(hit.property.matches(filters) for hit in hits), len(hits))

    # ---- 5. hybrid search is strict ------------------------------------
    print("\n5. Hybrid search keeps the numbers")
    question = "شقة في القاهرة الجديدة، 3 غرف، حوالي 4 مليون"
    hits = engine.search(mode="hybrid", query=question, top_k=6)
    parsed = engine.parser.parse(question)
    check("the parser read the city", parsed.get("city") == "New Cairo", parsed)
    check("hybrid returns hits", len(hits) > 0, len(hits))
    check("no hit is outside the stated budget or city",
          all(hit.property.matches(parsed) for hit in hits),
          [round(hit.property.price) for hit in hits])
    check("nothing is marked closest when a real match exists",
          not any(hit.closest for hit in hits))

    tight = engine.search(mode="hybrid", query="فيلا في الشيخ زايد تحت 3 مليون", top_k=5)
    check("an impossible budget falls back to the nearest, and says so",
          engine.last_note == "closest_only" and all(hit.closest for hit in tight),
          engine.last_note)

    missing = engine.search(mode="hybrid", query="شقة في مرسى مطروح بميزانية 500 ألف", top_k=5)
    check("a city that is not in the file returns nothing and names the place",
          missing == [] and engine.last_note == "place_not_in_file"
          and engine.last_place == "Marsa Matrouh",
          f"{engine.last_note} {engine.last_place}")

    # ---- 6. the assistant does not invent ------------------------------
    print("\n6. The assistant refuses to invent")
    assistant = RealEstateAssistant(engine, writer=TemplateAnswerWriter())
    answer = assistant.ask("عايز شقة في مرسى مطروح بميزانية 500 ألف")
    check("no sources when the place is not in the file", answer.sources() == [], answer.sources())
    check("the answer says the place is not there", "مطروح" in answer.text, answer.text[:80])
    check("the answer does not claim it found properties", "لقيت" not in answer.text,
          answer.text[:80])

    # ---- 7. SQLite round trip ------------------------------------------
    print("\n7. SQLite round trip")
    db_path = os.path.join(HERE, "test_properties.db")
    if os.path.exists(db_path):
        os.remove(db_path)
    with DatabaseManager(db_path) as db:
        written = db.save_catalog(catalog)
        count = db.count()
        reloaded = db.load_catalog()
        stats = db.statistics()
    check("every property is written", written == 904 and count == 904, f"{written} / {count}")
    check("they come back as real objects, right subclass",
          len(reloaded) == 904 and type(reloaded[0]).__name__ in
          ("Apartment", "Villa", "OtherProperty"), type(reloaded[0]).__name__)
    check("SQL still groups by type", set(stats) == {"apartment", "villa", "other"}, list(stats))
    with DatabaseManager(db_path) as db:
        row = db.run_query("SELECT COUNT(*) AS n FROM properties WHERE city = ?", ("New Cairo",))[0]
    expected = int((clean["city"] == "New Cairo").sum())
    check("SQL filtering works", row["n"] == expected, f'{row["n"]} vs {expected}')
    os.remove(db_path)

    print("\n" + "=" * 60)
    if FAILURES:
        print(f"{len(FAILURES)} check(s) failed: {FAILURES}")
        return 1
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
