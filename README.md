# 🏡 AI Real Estate Assistant

Intelligent property search and recommendation system for the Egyptian market.
You upload a file of properties, the app cleans it, stores it, searches it with
numbers **and** with meaning, and answers questions about the results without
inventing prices.

The data is **real listing data**: 1000 rows collected from public Egyptian property
portals (PropertyFinder Egypt 642, Nawy 270, Dubizzle Egypt 66, Aqarmap Egypt 22),
37 columns, English values. It is public listing data gathered for a teaching
project, not a market index. A small Arabic demo file stays available as a second
dataset, because it is the only one with description text.

Built as an OOP course project: the classes, the relationships between them and the
four OOP ideas are the point, not only the chatbot.

---

## Run it

**Option 1 - Google Colab (nothing to install locally)**

1. Open `AI_Real_Estate_Assistant.ipynb`
2. Run the cells in order. The first cell installs `sentence-transformers` (~1 minute).
3. The notebook reads `egypt_real_estate_listings_1000.csv` automatically. If you run it
   somewhere else, upload that file when stage 1 asks, or it falls back to a small
   built-in table so every cell still runs.
4. Stage 7 writes the project files and the cleaned catalog, then prints the three
   commands that start Streamlit plus a public link.

Everything runs on the free tier. No paid service, and **no API key is required**.

**Option 2 - local**

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Terminal demo without the interface:

```bash
python demo.py
```

---

## Files

| File | What is inside |
|---|---|
| `AI_Real_Estate_Assistant.ipynb` | The whole project in 7 stages, one stage per cell group |
| `models.py` | `Property` (abstract), `Apartment`, `Villa`, `PropertyCatalog`, `PropertyFactory` |
| `data_loader.py` | Flexible CSV/Excel import + cleaning (`PropertyDataLoader`) |
| `database.py` | `DatabaseManager` (SQLite) |
| `search.py` | `QueryParser`, `EmbeddingEngine`, `FilterSearch`, `SemanticSearch`, `HybridSearch`, `PropertySearchEngine` |
| `assistant.py` | RAG: `RealEstateAssistant`, `AnswerWriter`, `GeminiClient` |
| `app.py` | Streamlit interface |
| `demo.py` | Runs the whole pipeline in the terminal |
| `data/egypt_real_estate_listings_1000.csv` | **The real dataset**: 1000 listings from public portals (PropertyFinder, Nawy, Dubizzle, Aqarmap), 37 columns |
| `data/properties_clean.csv` | The cleaned real catalog, written by stage 7 so the app starts on real data with no manual step |
| `tests/test_project.py` | The test file: `python tests/test_project.py` |
| `data/sample_properties.csv` / `.xlsx` | Optional Arabic demo file: 323 messy rows (305 usable), the only one with descriptions |
| `class_diagram.png` | The class diagram |
| `requirements.txt` | Dependencies |

---

## Tests

```bash
python tests/test_project.py
```

It prints one line per check and a summary, and exits with a non-zero code if
anything fails. It covers the cleaning numbers on the real file, the OOP contract
(abstract class, rejected negative price, the three subclasses answering
differently), filter search, the hybrid hard filter and its closest fallback, the
SQLite round trip, and one assistant question that must refuse to invent a property.

---

## Architecture

```
CSV / Excel  (real Nawy file, or the Arabic demo file, or your own)
    │  data_loader.read_file + PropertyDataLoader.clean
    ▼
clean table (one shape, numbers parsed, duplicates removed)
    │  build_catalog + PropertyFactory
    ▼
PropertyCatalog of Apartment / Villa / OtherProperty objects
    │  DatabaseManager.save_catalog
    ▼
SQLite (one table, subtype fields in extra_json)
    │
    ▼
PropertySearchEngine ── QueryParser (sentence -> filters)
    ├── FilterSearch    price / area / bedrooms / city / type
    ├── SemanticSearch  sentence-transformers + cosine similarity
    └── HybridSearch    meaning ranking, stated numbers are a hard filter
    │  SearchHit list (retrieved rows only)
    ▼
RealEstateAssistant ── AnswerWriter
    ├── LLMAnswerWriter (Gemini, if a free key exists)
    └── TemplateAnswerWriter (plain Python, always works)
    │
    ▼
Streamlit app (upload, filters, search, chat)
```

### The four OOP ideas

- **Abstraction.** `Property` is an abstract class. It declares `property_type`,
  `extra_features`, `search_keywords` and `extra_summary`, and it cannot be
  instantiated: `Property(...)` raises `TypeError`.
- **Inheritance.** `Apartment`, `Villa` and `OtherProperty` inherit the shared data
  and behaviour from `Property` and add their own fields (`floor`, `garden_area`, ...).
- **Encapsulation.** Attributes are stored with a single underscore (`_price`,
  `_area`), the Python convention for "internal, do not touch from outside", and read
  through a property. The two that are allowed to change, `price` and `area`, have a
  setter that validates the value: a negative price raises `ValueError`. Python has no
  real private attributes, so the underscore is a convention and the validation in the
  setter is what actually protects the data.
- **Polymorphism.** `summary()`, `search_text()`, `extra_features()` and the other
  abstract methods are called the same way on any property, and each subclass answers
  in its own way.

### Class diagram

`class_diagram.png` is the rendered version. Text version:

```
Property (ABC)  _property_id, _price, _area, _bedrooms, _bathrooms, _city
   + property_type*  + extra_features*  + search_keywords*  + extra_summary*
   + search_text()   + matches(filters) + price_per_meter()
   _details: compound, developer, payment plan, completion status, url
   ├── Apartment     floor, has_elevator
   ├── Villa         garden_area, has_pool, floors
   └── OtherProperty fallback: commercial, medical, whole compound project

PropertyCatalog  ◆── Property      (0..*)
PropertyFactory  ┈┈> Property      (creates the right subclass)
DatabaseManager  ┈┈> PropertyCatalog / PropertyFactory

PropertySearchEngine  ◆── PropertyCatalog
PropertySearchEngine  ──> SearchStrategy (ABC)
        ├── FilterSearch
        ├── SemanticSearch ──> EmbeddingEngine
        └── HybridSearch   ┈┈> SemanticSearch
PropertySearchEngine  ──> QueryParser

RealEstateAssistant ──> PropertySearchEngine
RealEstateAssistant ──> AnswerWriter (ABC)
        ├── TemplateAnswerWriter
        └── LLMAnswerWriter ──> LLMClient (ABC) ──> GeminiClient
```

---

## The seven stages

| Stage | Code | What it does |
|---|---|---|
| 1. Data importing | `read_file` | Reads CSV or Excel from a path, an upload or a DataFrame |
| 2. Data processing | `PropertyDataLoader` | Arabic header matching, number parsing, type/finishing unification, duplicates, missing values, `report` |
| 3. OOP design | `models.py` | Abstraction, inheritance, encapsulation, polymorphism + the factory and the catalog |
| 4. Database | `DatabaseManager` | SQLite table, SQL filtering, objects reloaded with the right subclass |
| 5. Search | `search.py` | Filter, semantic and hybrid search + sentence parsing |
| 6. AI + RAG | `assistant.py` | Retrieval first, then a Gemini answer, with a deterministic fallback |
| 7. Interface | `app.py` | Bilingual (Arabic / English) Streamlit app: upload, filters, results, chat, data tab; it stores the catalog in SQLite and reads it back |

---

## How the search works

- **Filter search** compares numbers. The database and the in-memory catalog can
  both do it.
- **Semantic search** embeds every property once
  (`paraphrase-multilingual-MiniLM-L12-v2`, 384 numbers per property, 471 MB, CPU),
  then compares the question with cosine similarity. One shared vector space covers
  the English listings and the Arabic questions, so there is no translation step.
  The lighter English `all-MiniLM-L6-v2` is still one constant away
  (`EmbeddingEngine.ENGLISH_MODEL_NAME`), and the Arabic glossary switches on
  automatically when that one is used.
- **Hybrid search** ranks by meaning, but the numbers read from the question are a
  hard rule: every property that satisfies them is ranked, and a listing outside the
  budget or the city is never returned as if it matched. Only when nothing satisfies
  them does it fall back to the nearest by meaning, and then every hit is marked
  `closest=True` so the answer says "nothing matched, these are the nearest".
- `QueryParser` reads Arabic or English sentences: property type, city/district,
  budget (`من 3 ل 4 مليون`, `حوالي 4 مليون`, `بميزانية 500 ألف`, `under 15 million`),
  minimum area, minimum bedrooms, finishing.

**Search text on the real data.** The Nawy file has no description column, so each
property's search text is *composed from columns that exist*: type, original
`propertyType`, compound, developer, district, city, finishing, bedrooms,
bathrooms, area, ready/off-plan, delivery date, payment plan and seller type.
Nothing is invented. When the file does have a description column (the Arabic demo
file), it is used as well, together with English tags built from it.

**What the real data cannot answer.** "مكان هادي مناسب للعائلات" has no honest
answer in a file with no description and no noise field. The semantic search returns
the nearest listings by meaning, and the assistant says the file has no information
about it instead of pretending. That is a limit of the data, not of the code, and it
is worth saying out loud in the presentation.

If the model cannot be downloaded, `EmbeddingEngine` falls back to a small hashing
embedder and says so, so the notebook still runs offline.

---

## RAG rules (stage 6)

- The prompt receives only the retrieved rows and is told never to add a property,
  a price or a feature.
- No retrieved rows -> the assistant answers "I could not find a property that
  matches this" instead of asking the model.
- If nothing satisfies the numbers, it says so and shows the closest rows.
- The answer can come from Gemini or from `TemplateAnswerWriter`; the app works
  either way. Prices always come from the file.

**Optional free Gemini key.** Get one at <https://aistudio.google.com/apikey>, then
in Colab open the 🔑 sidebar, add a secret named `GOOGLE_API_KEY`, and enable
notebook access. Locally: `export GOOGLE_API_KEY=...`. On Streamlit Community Cloud,
paste the key into the app's Secrets box (Manage app > Settings > Secrets) as
`GOOGLE_API_KEY = "..."`, using `.streamlit/secrets.toml.example` as the template.
Without a key nothing breaks.

---

## Data format

Any CSV or Excel file with property rows. Column names do not have to match: every
header is compared with Arabic and English aliases (`السعر` / `price` / `price (EGP)`,
`المساحة` / `area` / `Area (m2)`, `غرف النوم` / `bedrooms`, ...). Unknown columns are
reported and ignored.

Recognised fields: id, title, type, city, district, price, price per sqm, area,
bedrooms, bathrooms, finishing, description, compound, developer, completion status,
delivery date, payment method, down payment, installment years, monthly installment,
furnished, seller type, url, coordinates, floor, elevator, garden area, pool, floors.

Columns that are not property facts (`portal`, `listingType`, `priceUsd`, `dealScore`,
`address`, ...) are ignored on purpose and listed in the report.

**Property types.** The real file has 14 values, and every one is mapped on purpose:

| Real `propertyType` | Class | Why |
|---|---|---|
| Apartment, Studio, Penthouse, Duplex, Hotel Apartment | `Apartment` | all flats; Duplex is a flat over two floors |
| Villa, Townhouse, Twin House, Chalet, iVilla | `Villa` | a house with its own land |
| Compound Project, Commercial, Medical, Building | `OtherProperty` | kept and searchable, never mixed into flat/villa results |

The exact value from the file is kept in `original_type`, so nothing is lost.

**The demo file** (`data/sample_properties.csv`) is deliberately messy: mixed
Arabic/English headers with odd spaces, prices as `3,650,000` / `3.65 مليون` /
Arabic-Indic digits, areas as `120 م2`, several spellings of the type, blank cells, 14
duplicate rows, 3 unusable prices and one office row. Cleaning turns 323 rows into 305
usable properties.

---

## What was measured

On the real file (1000 rows, 37 columns):

- 1000 rows in -> **904 properties**: 568 apartments, 302 villas, 34 other.
- Dropped: 1 row with no `propertyType`, 90 rows with no area and no price per m²
  (4 of them had no price either), 5 duplicate rows.
- Filled, not dropped: 49 bedrooms and 43 bathrooms with the median of the same
  type, 369 finishing statuses with "not stated", 1 district with "not stated".
- A missing area or price is rebuilt from `pricePerSqmEgp` when that column can pay
  for it; the report shows how many rows needed it (0 in this file).
- Full notebook: **76 seconds** on CPU, model load and indexing included (904
  properties embedded once, 384 dimensions each). Every query after that is one dot
  product.

On the Arabic demo file: 323 rows in -> 305 properties out, 14 duplicates and 3 bad
prices removed.

## Limitations and next steps

- The sample data is synthetic, for the demo only.
- The default `paraphrase-multilingual-MiniLM-L12-v2` handles Arabic and English in
  one space; the lighter English-only `all-MiniLM-L6-v2` needs the Arabic glossary.
- No images, no map view, no user accounts.
