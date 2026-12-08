"""Stage 5: search.

Three strategies that share one interface (polymorphism again):
    FilterSearch    : exact numbers (price, area, bedrooms, city, type)
    SemanticSearch  : meaning, using sentence-transformers + cosine similarity
    HybridSearch    : meaning first, but the numbers you stated are a hard rule

QueryParser turns a free sentence (Arabic or English) into filter values, so
"عايز شقة في القاهرة الجديدة، 3 غرف، ميزانيتي حوالي 4 مليون" works end to end.
"""
from __future__ import annotations

import hashlib
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np

from models import Property, PropertyCatalog, normalize_arabic, normalize_key

# Arabic query words -> English, because all-MiniLM-L6-v2 is an English model.
QUERY_GLOSSARY = {
    "هادي": "quiet", "هادئ": "quiet", "هاديه": "quiet", "هادية": "quiet",
    "عائلات": "families", "عائله": "family", "عائلي": "family",
    "مدارس": "schools", "مدرسه": "school",
    "حديقه": "garden", "حدائق": "gardens",
    "حمام سباحه": "swimming pool", "مسبح": "swimming pool", "بيسين": "swimming pool",
    "كمبوند": "compound", "كومباوند": "compound",
    "خدمات": "services", "مول": "mall", "مولات": "malls", "مترو": "metro",
    "امن": "security", "حراسه": "security", "جراج": "parking", "باركنج": "parking",
    "مصعد": "elevator", "اسانسير": "elevator",
    "واسع": "spacious", "واسعه": "spacious", "كبير": "spacious", "كبيره": "spacious",
    "رخيص": "affordable", "اقتصادي": "affordable", "رخيصه": "affordable",
    "فاخر": "luxury", "فخمه": "luxury", "راقي": "upscale",
    "شقه": "apartment", "شقق": "apartment", "فيلا": "villa", "فيلات": "villa",
    "متشطبه": "finished", "سوبر لوكس": "super lux", "نص تشطيب": "semi finished",
    "جديد": "new", "جديده": "new",
    "قريب من": "close to", "قريبه من": "close to", "قريب": "close to",
    "اطلاله": "view", "فيو": "view",
}

# Place names in both languages -> the value stored in the data (English, from Nawy).
# The keys are normalised at import time, so "أكتوبر" and "اكتوبر" both work.
_RAW_CITY_ALIASES = {
    "new cairo": "New Cairo", "القاهرة الجديدة": "New Cairo", "القاهره الجديده": "New Cairo",
    "التجمع": "New Cairo", "tagamoa": "New Cairo",
    "maadi": "Maadi", "المعادي": "Maadi", "المعادى": "Maadi",
    "sheikh zayed": "Sheikh Zayed", "الشيخ زايد": "Sheikh Zayed", "zayed": "Sheikh Zayed",
    "6th of october": "6th of October", "6 october": "6th of October",
    "6 أكتوبر": "6th of October", "اكتوبر": "6th of October", "october": "6th of October",
    "nasr city": "Nasr City", "مدينة نصر": "Nasr City",
    "alexandria": "Alexandria", "الاسكندرية": "Alexandria", "اسكندرية": "Alexandria",
    "north coast": "North Coast", "الساحل الشمالي": "North Coast", "الساحل": "North Coast",
    "new capital": "New Capital", "العاصمة الادارية": "New Capital", "العاصمة": "New Capital",
    "cairo": "Cairo", "القاهرة": "Cairo", "القاهره": "Cairo",
    "ain sokhna": "Ain Sokhna", "العين السخنة": "Ain Sokhna", "السخنة": "Ain Sokhna",
    "red sea": "Red Sea", "البحر الاحمر": "Red Sea",
    "mostakbal city": "Mostakbal City", "مدينة المستقبل": "Mostakbal City",
    "madinaty": "Madinaty", "مدينتي": "Madinaty",
    "giza": "Giza", "الجيزة": "Giza",
    # Places people ask for that this file does not contain. Recognising them is
    # what lets the app say "not in the file" instead of showing another city.
    "marsa matrouh": "Marsa Matrouh", "مرسي مطروح": "Marsa Matrouh",
    "مرسى مطروح": "Marsa Matrouh", "مطروح": "Marsa Matrouh",
    "hurghada": "Hurghada", "الغردقة": "Hurghada",
    "el gouna": "El Gouna", "الجونة": "El Gouna",
    "sharm el sheikh": "Sharm El Sheikh", "شرم الشيخ": "Sharm El Sheikh",
    "luxor": "Luxor", "الاقصر": "Luxor",
    "aswan": "Aswan", "اسوان": "Aswan",
    "mansoura": "Mansoura", "المنصورة": "Mansoura",
    "tanta": "Tanta", "طنطا": "Tanta",
    "suez": "Suez", "السويس": "Suez",
    "port said": "Port Said", "بورسعيد": "Port Said",
    "ismailia": "Ismailia", "الاسماعيلية": "Ismailia",
    "dahab": "Dahab", "دهب": "Dahab",
    "fayoum": "Fayoum", "الفيوم": "Fayoum",
}
CITY_ALIASES = {normalize_key(key): value for key, value in _RAW_CITY_ALIASES.items()}
# English place -> the Arabic name to print back, so an Arabic answer says مرسى مطروح
ARABIC_PLACE_NAMES = {}
for _key, _value in _RAW_CITY_ALIASES.items():
    if any("\u0600" <= char <= "\u06ff" for char in _key):
        if len(_key) > len(ARABIC_PLACE_NAMES.get(_value, "")):
            ARABIC_PLACE_NAMES[_value] = _key

_RAW_DISTRICT_ALIASES = {
    # Keys are what people type; values are the exact strings stored in the file.
    "fifth settlement": "The 5th Settlement", "5th settlement": "The 5th Settlement",
    "the 5th settlement": "The 5th Settlement", "التجمع الخامس": "The 5th Settlement",
    "first settlement": "The 1st Settlement", "التجمع الاول": "The 1st Settlement",
    "sixth settlement": "The 6th Settlement", "التجمع السادس": "The 6th Settlement",
    "rehab": "Al Rehab", "الرحاب": "Al Rehab",
    "zahraa maadi": "Zahraa El Maadi", "زهراء المعادي": "Zahraa El Maadi",
    "maadi": "Maadi", "المعادي": "Maadi",
    "el gouna": "El Gouna", "الجونة": "El Gouna",
}
DISTRICT_ALIASES = {normalize_key(key): value for key, value in _RAW_DISTRICT_ALIASES.items()}

FINISHING_WORDS = {
    "super_lux": ["سوبر لوكس", "super lux", "فاخر", "luxury"],
    "finished": ["متشطبه", "مشطبه", "تشطيب كامل", "finished", "fully finished", "ready"],
    "semi_finished": ["نص تشطيب", "نصف تشطيب", "semi finished", "semi-finished"],
    "core_shell": ["طوب احمر", "core", "core and shell"],
}

COMPOUND_WORDS = r"(?:كمباوند|كومباوند|compound)"
COMPOUND_STOPWORDS = {"في", "من", "علي", "على", "و", "او", "أو", "تحت", "فوق", "عايز",
                      "عايزه", "اريد", "in", "at", "under", "with", "near", "around",
                      "for", "and", "the", "a"}

TYPE_WORDS = {
    "apartment": r"(شقه|شقق|apartment|flat|studio|استوديو|penthouse|duplex|دوبلكس)",
    "villa": r"(فيلا|فيلات|villa|townhouse|town house|تاون هاوس|twin house|chalet|شاليه)",
}


def clean_query(text: str) -> str:
    """Translate the Arabic words we know, keep the rest, for the embedder."""
    normalized = " " + normalize_key(text) + " "
    for arabic, english in sorted(QUERY_GLOSSARY.items(), key=lambda kv: -len(kv[0])):
        normalized = normalized.replace(f" {arabic} ", f" {english} ")
    return " ".join(normalized.split())


@dataclass
class SearchHit:
    property: Property
    score: float = 1.0
    closest: bool = False

    def label(self) -> str:
        return f"{self.property.summary()}  (match {self.score:.2f})"


class _HashingEmbedder:
    """Offline fallback: hash words into 384 dimensions. No download needed."""

    dimension = 384

    def encode(self, texts) -> np.ndarray:
        matrix = np.zeros((len(texts), self.dimension), dtype="float32")
        for row, text in enumerate(texts):
            for token in re.findall(r"[a-z0-9]+|[\u0600-\u06FF]+", str(text).lower()):
                digest = hashlib.md5(token.encode("utf-8")).digest()
                index = int.from_bytes(digest[:4], "little") % self.dimension
                sign = 1.0 if digest[4] % 2 else -1.0
                matrix[row, index] += sign
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return matrix / norms


class EmbeddingEngine:
    """Loads the sentence-transformers model once, and encodes text to vectors."""

    # Multilingual: the listings are in English, the questions are in Arabic, and one
    # shared vector space handles both without a translation step. 471 MB, CPU only.
    MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    # The lighter English-only model, kept here so it is a one-line change.
    ENGLISH_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

    def __init__(self, model_name: str = None, allow_fallback: bool = True):
        self._model_name = model_name or self.MODEL_NAME
        self._allow_fallback = allow_fallback
        self._model = None
        self._fallback = None
        self._backend = None

    def _load(self) -> None:
        if self._backend is not None:
            return
        try:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self._model_name)
            self._backend = self._model_name
        except Exception as exc:  # no internet, no torch, model not cached...
            if not self._allow_fallback:
                raise
            print(f"[embeddings] {type(exc).__name__}: {exc}")
            print("[embeddings] using the built-in hashing embedder instead.")
            self._fallback = _HashingEmbedder()
            self._backend = "hashing-fallback"

    @property
    def backend(self) -> str:
        self._load()
        return self._backend

    @property
    def translates_queries(self) -> bool:
        """True for the English-only model, which needs the Arabic glossary."""
        return "MiniLM-L6" in self.backend

    def encode(self, texts) -> np.ndarray:
        self._load()
        texts = [str(t) if str(t).strip() else "property" for t in texts]
        if self._model is not None:
            vectors = self._model.encode(texts, convert_to_numpy=True,
                                         normalize_embeddings=True,
                                         show_progress_bar=False)
            return np.asarray(vectors, dtype="float32")
        return self._fallback.encode(texts)


class QueryParser:
    """Turns a free sentence into filter values."""

    def __init__(self, catalog: PropertyCatalog = None):
        self._catalog = catalog

    def parse(self, text: str) -> dict:
        raw = normalize_key(text)
        filters = {}

        if re.search(TYPE_WORDS["villa"], raw):
            filters["property_type"] = "villa"
        elif re.search(TYPE_WORDS["apartment"], raw):
            filters["property_type"] = "apartment"

        if self._catalog is not None:
            for city in sorted(self._catalog.cities(), key=len, reverse=True):
                if normalize_key(city) and normalize_key(city) in raw:
                    filters["city"] = city
                    break
        for english, arabic in sorted(CITY_ALIASES.items(), key=lambda kv: -len(kv[0])):
            if "city" not in filters and english in raw:
                filters["city"] = arabic
                break
        for english, arabic in sorted(DISTRICT_ALIASES.items(), key=lambda kv: -len(kv[0])):
            city_key = normalize_key(filters.get("city", ""))
            key = normalize_key(arabic)
            if english in raw and key not in city_key and city_key not in key:
                filters.setdefault("district", arabic)
                break

        if self._catalog is not None and "district" not in filters:
            for district in sorted(self._catalog.districts(), key=len, reverse=True):
                key = normalize_key(district)
                city_key = normalize_key(filters.get("city", ""))
                if key and key in raw and key not in city_key and city_key not in key:
                    filters["district"] = district
                    break

        compound = self._parse_compound(raw)
        if compound:
            filters["compound"] = compound

        price_min, price_max = self._parse_price(raw)
        if price_min is not None:
            filters["price_min"] = price_min
        if price_max is not None:
            filters["price_max"] = price_max

        area_min, area_max = self._parse_area(raw)
        if area_min is not None:
            filters["area_min"] = area_min
        if area_max is not None:
            filters["area_max"] = area_max

        rooms = re.search(r"(\d+)\s*(?:غرف|غرفه|bedrooms?|rooms?|br)\b", raw)
        if rooms:
            filters["bedrooms_min"] = int(rooms.group(1))

        for name, words in FINISHING_WORDS.items():
            if any(word in raw for word in words):
                filters["finishing"] = name
                break
        return filters

    def _parse_compound(self, raw: str) -> str:
        """A compound the user named, as the value stored in the data (or as typed).

        "شقق من كمباوند بالما" gives "بالما", which is not in the file, and that has
        to come back as "no results" instead of a silent nearest-by-meaning list.
        """
        if self._catalog is not None:
            for name in sorted(self._catalog.compounds(), key=len, reverse=True):
                key = normalize_key(name)
                if key and key in raw:
                    return name
        # "كمباوند بالما" (the name follows the word)
        match = re.search(COMPOUND_WORDS + r"\s+([^,،.؟?]+)", raw)
        if match:
            words = []
            for word in match.group(1).split():
                if word in COMPOUND_STOPWORDS:
                    break
                words.append(word)
                if len(words) == 3:
                    break
            if words:
                return " ".join(words)
        # "Balma compound" (the name comes before the word)
        match = re.search(r"([^,،.؟?]+?)\s+" + COMPOUND_WORDS, raw)
        if match:
            words = match.group(1).split()
            cut = max((i for i, word in enumerate(words) if word in COMPOUND_STOPWORDS),
                      default=-1)
            words = words[cut + 1:][-3:]
            if words:
                return " ".join(words)
        return ""

    @staticmethod
    def _to_egp(number, unit: str) -> float:
        """'4 مليون' -> 4000000, '500 الف' -> 500000, '3500000' -> 3500000."""
        value = float(number)
        unit = (unit or "").strip()
        if unit in ("مليون", "million") or unit.startswith("m"):
            return value * 1_000_000
        if unit in ("الف", "ألف") or unit.startswith("k"):
            return value * 1_000
        return value * 1_000_000 if value < 1000 else value

    def _parse_price(self, raw: str):
        """Read a budget out of the sentence.

        Handles 'من 3 ل 4 مليون', 'حوالي 4 مليون', 'بميزانية 500 ألف',
        'تحت 3 مليون', 'فوق 10 مليون'.
        """
        num = r"(\d+(?:\.\d+)?)"
        unit = r"(مليون|million|الف|ألف|k|m)?"
        range_match = re.search(rf"{num}\s*{unit}\s*(?:ل|الي|الى|to|-)\s*{num}\s*{unit}", raw)
        if range_match and re.search(r"(مليون|million|الف|ألف)", raw):
            low = self._to_egp(range_match.group(1), range_match.group(2))
            high = self._to_egp(range_match.group(3), range_match.group(4))
            return round(low), round(high * 1.05)
        upper = re.search(
            rf"(?:حوالي|about|around|ميزانيتي|ميزانيه|بميزانيه|budget|تحت|اقل من|under|up to|max|في حدود)\s*{num}\s*{unit}",
            raw)
        if upper:
            return None, round(self._to_egp(upper.group(1), upper.group(2)) * 1.1)
        lower = re.search(
            rf"(?:فوق|اكثر من|above|over|starting from)\s*{num}\s*{unit}", raw)
        if lower:
            return round(self._to_egp(lower.group(1), lower.group(2))), None
        bare = re.search(rf"{num}\s*(?:مليون|million)", raw)
        if bare:
            return None, round(float(bare.group(1)) * 1_100_000)
        return None, None

    @staticmethod
    def _parse_area(raw: str):
        match = re.search(r"(\d+)\s*(?:متر|م2|م²|sqm|m2|square)", raw)
        if not match:
            return None, None
        value = float(match.group(1))
        if re.search(r"(اقل من|تحت|under|less than)", raw):
            return None, value
        return value, None


SOFT_KEYS = ("city", "cities", "district", "property_type")


def relaxation_ladders(filters: dict) -> list:
    """Try the filters as given, then the place and type only, then nothing.

    A search only ever leaves a stated number behind when no property satisfies it,
    and every hit from a looser level is marked closest=True so the answer can say
    that nothing matched exactly.
    """
    full = dict(filters or {})
    ladders = [full]
    soft = {key: value for key, value in full.items() if key in SOFT_KEYS}
    if soft != full:
        ladders.append(soft)
    if soft:
        ladders.append({})
    return ladders


class SearchStrategy(ABC):
    """Every search mode has the same method, so the app can swap them."""

    name = "base"

    def __init__(self, catalog: PropertyCatalog):
        self._catalog = catalog

    @abstractmethod
    def search(self, query: str = "", filters: dict = None, top_k: int = 5) -> list:
        """Return a ranked list of SearchHit."""


class FilterSearch(SearchStrategy):
    """Classic search: the numbers must match."""

    name = "filter"

    def search(self, query: str = "", filters: dict = None, top_k: int = 5) -> list:
        for level, active in enumerate(relaxation_ladders(filters)):
            matches = [p for p in self._catalog if p.matches(active)]
            if matches:
                matches.sort(key=lambda p: p.price)
                return [SearchHit(p, 1.0, closest=level > 0) for p in matches[:top_k]]
        return []


class SemanticSearch(SearchStrategy):
    """Meaning search: embed the catalog once, then cosine-compare the query."""

    name = "semantic"

    def __init__(self, catalog: PropertyCatalog, embedder: EmbeddingEngine = None):
        super().__init__(catalog)
        self._embedder = embedder or EmbeddingEngine()
        self._matrix = None
        self._properties = []

    def build_index(self) -> None:
        self._properties = list(self._catalog)
        texts = [p.search_text() for p in self._properties]
        self._matrix = self._embedder.encode(texts) if texts else np.zeros((0, 1), dtype="float32")

    @property
    def properties(self) -> list:
        if self._matrix is None:
            self.build_index()
        return self._properties

    def scores(self, query: str) -> np.ndarray:
        if self._matrix is None:
            self.build_index()
        if not self._properties:
            return np.zeros(0, dtype="float32")
        text = clean_query(query) if self._embedder.translates_queries else query
        query_vector = self._embedder.encode([text])[0]
        return self._matrix @ query_vector

    def search(self, query: str = "", filters: dict = None, top_k: int = 5) -> list:
        scores = self.scores(query)
        order = list(np.argsort(-scores))
        for level, active in enumerate(relaxation_ladders(filters)):
            allowed = [int(index) for index in order
                       if self._properties[int(index)].matches(active)]
            if allowed:
                return [SearchHit(self._properties[index], float(scores[index]),
                                  closest=level > 0) for index in allowed[:top_k]]
        return []


class HybridSearch(SearchStrategy):
    """Meaning first, but the numbers the user stated are a hard rule.

    Every property that satisfies the filters is ranked by meaning. Only when
    nothing satisfies them does it fall back to the closest by meaning, and then
    every hit is marked closest=True so the answer can say "nothing matched, these
    are the nearest".
    """

    name = "hybrid"

    def __init__(self, catalog: PropertyCatalog, embedder: EmbeddingEngine = None):
        super().__init__(catalog)
        self._semantic = SemanticSearch(catalog, embedder)

    def search(self, query: str = "", filters: dict = None, top_k: int = 5) -> list:
        scores = self._semantic.scores(query)
        properties = self._semantic.properties
        if len(scores) == 0:
            return []
        order = list(np.argsort(-scores))
        for level, active in enumerate(relaxation_ladders(filters)):
            allowed = [int(index) for index in order if properties[int(index)].matches(active)]
            if allowed:
                return [SearchHit(properties[index], float(scores[index]), closest=level > 0)
                        for index in allowed[:top_k]]
        return []


class PropertySearchEngine:
    """One door for the app: pick a mode by name, get ranked hits."""

    def __init__(self, catalog: PropertyCatalog, embedder: EmbeddingEngine = None):
        self._catalog = catalog
        self._embedder = embedder or EmbeddingEngine()
        self._parser = QueryParser(catalog)
        # What the last search had to compromise on (read by the app).
        self.last_note = ""
        self.last_place = ""
        self.last_place_ar = ""
        self.last_closest = False
        self._strategies = {
            "filter": FilterSearch(catalog),
            "semantic": SemanticSearch(catalog, self._embedder),
            "hybrid": HybridSearch(catalog, self._embedder),
        }

    @property
    def catalog(self) -> PropertyCatalog:
        return self._catalog

    @property
    def parser(self) -> QueryParser:
        return self._parser

    @property
    def embedding_backend(self) -> str:
        return self._embedder.backend

    def search(self, mode: str = "hybrid", query: str = "", filters: dict = None,
               top_k: int = 5) -> list:
        """Run one strategy. Filters read from the sentence and filters from the UI
        are merged: for ranges we keep the tighter bound, for the rest the UI wins."""
        strategy = self._strategies.get(mode, self._strategies["hybrid"])
        self.last_note, self.last_place, self.last_place_ar, self.last_closest = "", "", "", False
        merged = dict(filters or {})
        if query:
            for key, value in self._parser.parse(query).items():
                if key in ("price_min", "area_min"):
                    merged[key] = max(merged[key], value) if merged.get(key) is not None else value
                elif key in ("price_max", "area_max"):
                    merged[key] = min(merged[key], value) if merged.get(key) is not None else value
                else:
                    merged.setdefault(key, value)

        # A place the file does not have must come back empty, with the place named,
        # instead of quietly returning a different city.
        place = merged.get("city") or merged.get("district")
        if place and not self.place_exists(place):
            self.last_note = "place_not_in_file"
            self.last_place = place
            self.last_place_ar = ARABIC_PLACE_NAMES.get(place, place)
            return []
        compound = merged.get("compound")
        if compound and not self.compound_exists(compound):
            if merged.get("city") or merged.get("district"):
                # the compound was the city in another spelling ("كمباوند مدينتي")
                merged.pop("compound", None)
            else:
                self.last_note = "place_not_in_file"
                self.last_place = compound
                self.last_place_ar = compound
                return []

        hits = strategy.search(query=query or "", filters=merged, top_k=top_k)
        self.last_closest = any(hit.closest for hit in hits)
        if self.last_closest:
            self.last_note = "closest_only"
        return hits

    def compound_exists(self, name: str) -> bool:
        """True when a compound with this name is in the loaded catalog."""
        wanted = normalize_key(name)
        if not wanted:
            return True
        for value in self._catalog.compounds():
            key = normalize_key(value)
            if key and (wanted in key or key in wanted):
                return True
        return False

    def place_exists(self, place: str) -> bool:
        """True when this city or district really appears in the loaded catalog."""
        wanted = normalize_key(place)
        if not wanted:
            return True
        for value in list(self._catalog.cities()) + list(self._catalog.districts()):
            key = normalize_key(value)
            if key == wanted or (wanted in key and len(wanted) > 3):
                return True
        return False
