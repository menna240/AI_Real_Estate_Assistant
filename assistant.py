"""Stage 6: the AI assistant (RAG).

Retrieval first: the search engine picks the properties. Only then does a writer
turn those rows into an answer. Two writers exist:
  * LLMAnswerWriter   -> asks Gemini, using the retrieved rows as the only context
  * TemplateAnswerWriter -> builds the answer from the same rows with plain Python

So the notebook runs with no API key at all, and the answer can never contain a
price that is not in the retrieved rows.
"""
from __future__ import annotations

import os
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import requests

from models import (FINISHING_AR, FINISHING_LABELS, TYPE_AR, TYPE_LABELS,
                    Property, format_price, normalize_key)
from search import PropertySearchEngine

SYSTEM_PROMPT = """You are a real estate assistant for a dataset the user uploaded.

Rules you must follow:
1. Use ONLY the properties listed in CONTEXT. Never add a property that is not there.
2. Never invent or change a price, an area, a number of rooms or a feature.
3. If CONTEXT does not answer the question, say that you do not know and suggest
   changing the budget, the area or the location. Do not guess.
4. Quote prices in Egyptian pounds exactly as written in CONTEXT.
5. Answer in the same language as the question (Arabic or English).
6. Keep it short: 3 to 6 sentences, and mention the property ids you used.
7. Do not promise availability, do not give investment advice, do not talk about
   yourself as a language model."""

NO_MATCH_AR = ("مفيش عقار في الملف يطابق الشروط اللي فهمتها من كلامك "
               "(السعر أو المساحة أو عدد الغرف).")
NO_MATCH_EN = ("Nothing in the file matches the numbers I read from your question "
               "(price, area or bedrooms).")
NO_HITS_AR = ("مش لاقي في البيانات اللي رفعتها عقار يطابق الطلب ده. "
              "جرّب توسّع الميزانية أو تغيّر المنطقة أو تقلل عدد الغرف.")
NO_HITS_EN = ("I could not find a property in the uploaded data that matches this. "
              "Try a wider budget, another area, or fewer bedrooms.")


class LLMError(RuntimeError):
    """Raised when the language model cannot answer."""


def is_arabic(text: str) -> bool:
    return bool(re.search(r"[\u0600-\u06FF]", str(text)))


def count_word(count: int) -> str:
    """Arabic counts a noun differently for 1, 2, 3-10 and 11+."""
    if count == 1:
        return "عقار واحد"
    if count == 2:
        return "عقارين"
    if 3 <= count <= 10:
        return f"{count} عقارات"
    return f"{count} عقار"


class LLMClient(ABC):
    """Anything that can turn a prompt into text."""

    name = "base"

    @abstractmethod
    def is_available(self) -> bool:
        """True when this client can actually answer right now."""

    @abstractmethod
    def complete(self, system_prompt: str, user_prompt: str) -> str:
        """Return the model answer as plain text."""


class GeminiClient(LLMClient):
    """Free Gemini API key, read from the environment or from Colab secrets."""

    name = "gemini"
    ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    # If Google renames or retires a model, the next name in the list is tried.
    MODELS = ("gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-2.5-flash-lite")

    def __init__(self, api_key: str = None, model: str = None, timeout: int = 30):
        self._api_key = (api_key or self.find_api_key() or "").strip()
        self._models = [model] if model else list(self.MODELS)
        self._timeout = timeout
        self.last_model = None

    @staticmethod
    def find_api_key():
        """Environment variable first, then Colab's secret store."""
        for name in ("GOOGLE_API_KEY", "GEMINI_API_KEY"):
            value = os.environ.get(name)
            if value and value.strip():
                return value.strip()
        try:
            from google.colab import userdata
        except Exception:
            return None
        for name in ("GOOGLE_API_KEY", "GEMINI_API_KEY"):
            try:
                value = userdata.get(name)
            except Exception:
                continue
            if value and str(value).strip():
                return str(value).strip()
        return None

    def is_available(self) -> bool:
        return bool(self._api_key)

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        if not self._api_key:
            raise LLMError("no API key found")
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {"temperature": 0.2, "maxOutputTokens": 700},
        }
        problems = []
        for model in self._models:
            url = self.ENDPOINT.format(model=model)
            try:
                response = requests.post(url, params={"key": self._api_key},
                                         json=payload, timeout=self._timeout)
            except requests.RequestException as exc:
                raise LLMError(f"network problem: {exc}") from exc
            if response.status_code == 200:
                text = self._extract_text(response.json())
                if text:
                    self.last_model = model
                    return text
                problems.append(f"{model}: empty answer")
                continue
            problems.append(f"{model}: HTTP {response.status_code} {response.text[:120]}")
            if response.status_code in (401, 403):
                break
        raise LLMError("; ".join(problems) or "unknown error")

    @staticmethod
    def _extract_text(data: dict) -> str:
        candidates = data.get("candidates") or []
        if not candidates:
            return ""
        content = candidates[0].get("content") or {}
        parts = content.get("parts") or []
        return "".join(part.get("text", "") for part in parts).strip()


class AnswerWriter(ABC):
    """Turns retrieved properties into the final sentence(s)."""

    name = "base"

    @abstractmethod
    def write(self, question: str, hits: list, filters: dict, closest: bool = False) -> str:
        """Return the answer text for this question and these hits.

        closest=True means: nothing matched the numbers exactly, so these rows are
        the nearest thing we have. The answer must say that.
        """


class TemplateAnswerWriter(AnswerWriter):
    """Deterministic answer built from the retrieved rows. Always available."""

    name = "template"

    def write(self, question: str, hits: list, filters: dict, closest: bool = False) -> str:
        if not hits:
            return NO_HITS_AR if is_arabic(question) else NO_HITS_EN
        lines = []
        if is_arabic(question):
            lines.append(f"دي أقرب {count_word(len(hits))} من الملف:" if closest
                         else f"لقيت {count_word(len(hits))} قريب من طلبك:")
            for index, hit in enumerate(hits, start=1):
                lines.append(f"{index}) {hit.property.summary()} (كود {hit.property.property_id})")
            lines.append("كل الأرقام دي من الملف اللي رفعته، مش من السوق. "
                         "لو عايز أضيّق النتيجة قولّي الميزانية بالظبط أو عدد الغرف.")
        else:
            lines.append(f"These are the closest {len(hits)} properties in the file:" if closest
                         else f"I found {len(hits)} properties that fit:")
            for index, hit in enumerate(hits, start=1):
                prop = hit.property
                extra = ", ".join(prop.extra_labels())
                place = f"{prop.district}, {prop.city}"
                if prop.compound:
                    place += f" ({prop.compound} compound)"
                lines.append(f"{index}) {TYPE_LABELS.get(prop.property_type, 'property')} in "
                             f"{place}: {format_price(prop.price)}, "
                             f"{prop.area:.0f} m2, {prop.bedrooms} bedrooms, "
                             f"{FINISHING_LABELS.get(prop.finishing, 'not stated')}"
                             + (f", {extra}" if extra else "")
                             + f" (id {prop.property_id})")
            lines.append("Every number here comes from the file you uploaded, not from the market. "
                         "Tell me an exact budget or bedroom count to narrow it down.")
        return "\n".join(lines)


class LLMAnswerWriter(AnswerWriter):
    """Asks the LLM, and falls back to the template when anything goes wrong."""

    name = "llm"

    def __init__(self, client: LLMClient, fallback: AnswerWriter = None):
        self._client = client
        self._fallback = fallback or TemplateAnswerWriter()
        self.last_error = ""
        self.last_used = "template"

    def write(self, question: str, hits: list, filters: dict, closest: bool = False) -> str:
        if not self._client.is_available():
            self.last_used = "template"
            return self._fallback.write(question, hits, filters, closest)
        prompt = build_prompt(question, hits, filters, closest)
        try:
            answer = self._client.complete(SYSTEM_PROMPT, prompt)
        except LLMError as exc:
            self.last_error = str(exc)
            self.last_used = "template"
            return self._fallback.write(question, hits, filters, closest)
        if not answer:
            self.last_used = "template"
            return self._fallback.write(question, hits, filters, closest)
        self.last_used = f"gemini ({self._client.last_model})"
        return answer


def context_row(prop: Property) -> str:
    """One property as a compact line for the prompt (and for humans debugging)."""
    extra = ", ".join(f"{key}={value}" for key, value in prop.extra_features().items()
                      if value not in (None, "", 0, False))
    description = prop.description if len(prop.description) <= 220 else prop.description[:217] + "..."
    compound = f" | compound={prop.compound}" if prop.compound else ""
    return (f"id={prop.property_id} | {prop.property_type} | {prop.district}, {prop.city}" + compound + " | "
            f"price={prop.price:.0f} EGP | area={prop.area:.0f} m2 | "
            f"bedrooms={prop.bedrooms} | bathrooms={prop.bathrooms} | "
            f"finishing={prop.finishing}" + (f" | {extra}" if extra else "") +
            (f" | description: {description}" if description else ""))


def build_prompt(question: str, hits: list, filters: dict, closest: bool = False,
                 max_rows: int = 6) -> str:
    rows = "\n".join(f"{i}) {context_row(hit.property)}"
                     for i, hit in enumerate(hits[:max_rows], start=1))
    filter_text = ", ".join(f"{k}={v}" for k, v in (filters or {}).items()) or "none"
    warning = ("\nIMPORTANT: none of the rows below match the numbers in the question exactly. "
               "Start by saying that plainly, then show the closest ones.\n" if closest else "")
    return (f"USER QUESTION: {question}\n"
            f"FILTERS READ FROM THE QUESTION: {filter_text}\n"
            f"CONTEXT (retrieved from the uploaded file, nothing else is available):\n{rows}\n"
            f"{warning}\n"
            f"Answer the question using only CONTEXT. If CONTEXT is not enough, say you do not know.")


@dataclass
class Answer:
    question: str
    text: str
    hits: list = field(default_factory=list)
    filters: dict = field(default_factory=dict)
    mode: str = "hybrid"
    writer: str = "template"
    note: str = ""

    def sources(self) -> list:
        return [hit.property.property_id for hit in self.hits]


class RealEstateAssistant:
    """Retrieval + answer. This is the RAG pipeline in one class."""

    def __init__(self, engine: PropertySearchEngine, writer: AnswerWriter = None, top_k: int = 5):
        self._engine = engine
        self._writer = writer or LLMAnswerWriter(GeminiClient())
        self._top_k = top_k

    @property
    def writer_name(self) -> str:
        return self._writer.name

    def ask(self, question: str, mode: str = "hybrid", top_k: int = None,
            history: list = None) -> Answer:
        """Answer one question.

        history = the earlier user questions, oldest first. A short follow-up like
        "وايه ارخص واحدة فيهم؟" has no place or type in it, so the previous question
        is used to keep the same area and budget.
        """
        retrieval_query = question
        filters = self._engine.parser.parse(question)
        if history and not ({"city", "district", "property_type"} & set(filters)):
            previous = self._engine.parser.parse(history[-1])
            if previous:
                merged = dict(previous)
                merged.update(filters)
                filters = merged
                retrieval_query = f"{history[-1]} {question}"
        hits = self._engine.search(mode=mode, query=retrieval_query, filters=filters,
                                   top_k=top_k or self._top_k)
        if not hits:
            # No retrieved rows -> no answer. We never ask the model to improvise.
            place = ""
            if getattr(self._engine, "last_note", "") == "place_not_in_file":
                place = getattr(self._engine, "last_place", "")
            if place:
                place_ar = getattr(self._engine, "last_place_ar", place) or place
                text = (f"مفيش نتائج لـ {place_ar} في الملف اللي رفعته."
                        if is_arabic(question) else
                        f"There is nothing for {place} in this file.")
            else:
                text = NO_HITS_AR if is_arabic(question) else NO_HITS_EN
            return Answer(question, text, [], filters, mode, self._writer.name)
        if re.search(r"(cheapest|ارخص|أرخص|اقل سعر|least expensive)", question):
            hits = sorted(hits, key=lambda hit: hit.property.price)
        warning, closest = "", False
        if filters:
            strict = [hit for hit in hits if hit.property.matches(filters)]
            if strict:
                hits = strict
            else:
                # Nothing satisfies the numbers: keep the closest matches, but say so.
                closest = True
                hits = hits[:3]
                warning = NO_MATCH_AR if is_arabic(question) else NO_MATCH_EN
        if not warning:
            warning = self._missing_location_note(question, hits, filters)
        text = self._writer.write(question, hits, filters, closest)
        if warning:
            text = warning + "\n" + text
        note = getattr(self._writer, "last_error", "")
        used = getattr(self._writer, "last_used", self._writer.name)
        return Answer(question, text, hits, filters, mode, used, note)

    @staticmethod
    def _missing_location_note(question: str, hits: list, filters: dict) -> str:
        """Say it out loud when the place the user asked for is not in the data."""
        place = filters.get("city") or filters.get("district")
        if not place:
            return ""
        wanted = normalize_key(place)
        found = any(wanted in normalize_key(hit.property.city) or
                    wanted in normalize_key(hit.property.district) for hit in hits)
        if found:
            return ""
        if is_arabic(question):
            return (f"مفيش عقارات في {place} في الملف اللي رفعته. "
                    f"دي أقرب نتائج من مناطق تانية:")
        return (f"There are no properties in {place} in the uploaded file. "
                f"Here are the closest results from other areas:")
