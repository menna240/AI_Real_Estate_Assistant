"""Stage 7: the bilingual (Arabic / English) Streamlit interface.

Run it with:  streamlit run app.py
It uses data/egypt_real_estate_listings_1000.csv, or the small demo file, until
you upload your own. The language toggle in the sidebar switches every label,
button, placeholder and result card between Arabic and English.
"""
from __future__ import annotations

import io
import os
import re

import pandas as pd
import streamlit as st

from assistant import GeminiClient, LLMAnswerWriter, RealEstateAssistant
from data_loader import PropertyDataLoader, build_catalog
from database import DatabaseManager
from models import (COMPLETION_AR, COMPLETION_LABELS, FINISHING_AR, FINISHING_LABELS,
                    TYPE_AR, TYPE_LABELS, format_price)
from search import EmbeddingEngine, PropertySearchEngine

# --------------------------------------------------------------------------- #
# On Streamlit Community Cloud the Gemini key is typed into the app's Secrets
# box, not exported in a shell. Copy it into the environment before any client
# reads it. With no secrets file, or outside Streamlit, this block does nothing.
# --------------------------------------------------------------------------- #
for _secret_name in ("GOOGLE_API_KEY", "GEMINI_API_KEY"):
    if os.environ.get(_secret_name):
        continue
    try:
        _secret_value = st.secrets.get(_secret_name)
    except Exception:
        _secret_value = None
    if _secret_value:
        os.environ[_secret_name] = str(_secret_value).strip()

HERE = os.path.dirname(os.path.abspath(__file__))
# The app starts on the real listings with no manual step. In Colab the raw file is
# not there, so stage 7 also writes the cleaned catalog; the app takes whichever
# exists, then the Arabic demo file, and the uploader always wins.
REAL_CANDIDATES = [os.path.join(HERE, "data", "egypt_real_estate_listings_1000.csv"),
                   os.path.join(HERE, "data", "properties_clean.csv")]
DEMO_FILE = os.path.join(HERE, "data", "sample_properties.csv")
DB_FILE = os.path.join(HERE, "properties.db")

# --------------------------------------------------------------------------- #
# Every string the interface shows, in the two languages.
# --------------------------------------------------------------------------- #
TEXT = {
    "ar": {
        "language": "اللغة / Language",
        "title": "🏡 مساعد العقارات الذكي",
        "caption": "ارفعي ملف العقارات، فلترية، ابحثي بالمعنى، واسألي عن النتائج.",
        "data_section": "1) ملف البيانات",
        "upload": "CSV أو Excel",
        "or_choose": "أو اختاري ملف جاهز",
        "option_real": "البيانات الحقيقية (Nawy، 1000 إعلان)",
        "option_demo": "ملف الديمو بالعربي (بيانات تجريبية)",
        "ready": "{n} عقار جاهز",
        "cleaned": "من {rows} صف · اتشال {dups} مكرر · {bad} صف من غير سعر/مساحة",
        "filters_section": "2) الفلاتر",
        "type": "نوع العقار",
        "type_all": "كل الأنواع",
        "type_apartment": "شقق",
        "type_villa": "فيلات",
        "city": "المدينة",
        "price": "السعر (جنيه)",
        "area_min": "أقل مساحة (م²)",
        "bedrooms_min": "أقل عدد غرف",
        "finishing": "التشطيب",
        "mode_section": "3) طريقة البحث",
        "mode": "الطريقة",
        "mode_hybrid": "Hybrid (فلتر + معنى)",
        "mode_semantic": "Semantic (يفهم المعنى)",
        "mode_filter": "Filter (أرقام بس)",
        "tab_search": "🔎 بحث",
        "tab_chat": "💬 المساعد",
        "tab_data": "📊 البيانات",
        "query": "اكتبي طلبك بالعربي أو الإنجليزي",
        "query_placeholder": "عايز شقة في القاهرة الجديدة، 3 غرف، مساحتها كبيرة، وميزانيتي حوالي 4 مليون",
        "top_k": "عدد النتائج",
        "search_button": "ابحث",
        "no_results": "مفيش نتائج بالشروط دي. وسّعي الميزانية أو شيللي بعض الفلاتر.",
        "results": "**{n} نتيجة** · طريقة البحث: {mode}",
        "chat_caption": "المساعد بيرد من العقارات اللي في الملف بس، ومش بيخترع أسعار.",
        "chat_input": "اسألي عن عقار أو اطلبي حاجة معينة",
        "data_count": "**{n} عقار** بعد التنظيف",
        "by_type": "عدد العقارات لكل نوع",
        "prices": "أسعار",
        "cleaning_report": "تقرير التنظيف",
        "column_map": "ربط الأعمدة:",
        "closest_note": "مفيش نتائج مطابقة لطلبك، دي أقرب عقارات.",
        "place_missing": "مفيش نتائج لـ {place} في الملف اللي رفعته.",
        "source_note": "بيانات إعلانات من بوابات عقارية عامة (PropertyFinder 642، Nawy 270، Dubizzle 66، Aqarmap 22) — مشروع تعليمي.",
        "db_note": "اتحفظوا في SQLite واترجعوا منه: {db} عقار.",
        "error_no_file": "مفيش ملف. ارفعي ملف CSV أو Excel فيه بيانات العقارات.",
        "error_no_rows": "الملف مفيهوش صفوف صالحة بعد التنظيف. جرّبي ملف تاني.",
        "code": "كود العقار",
        "match": "درجة التطابق",
        "area_unit": "م²",
        "rooms": "غرف",
        "baths": "حمام",
        "finishing_word": "تشطيب",
        "not_stated": "غير محدد",
        "col_compound": "الكمبوند",
        "col_id": "الكود", "col_type": "النوع", "col_city": "المدينة",
        "col_district": "المنطقة", "col_price": "السعر", "col_area": "المساحة",
        "col_bedrooms": "غرف", "col_bathrooms": "حمام", "col_finishing": "التشطيب",
        "col_description": "الوصف",
        "stats_count": "العدد", "stats_min": "أقل سعر", "stats_max": "أعلى سعر",
        "stats_average": "متوسط السعر",
    },
    "en": {
        "language": "Language / اللغة",
        "title": "🏡 Smart Real Estate Assistant",
        "caption": "Upload your listings file, filter it, search by meaning, and ask about the results.",
        "data_section": "1) Data file",
        "upload": "CSV or Excel",
        "or_choose": "Or pick a ready file",
        "option_real": "Real data (Nawy, 1000 listings)",
        "option_demo": "Arabic demo file (synthetic data)",
        "ready": "{n} properties ready",
        "cleaned": "from {rows} rows · removed {dups} duplicates · {bad} rows with no price/area",
        "filters_section": "2) Filters",
        "type": "Property type",
        "type_all": "All types",
        "type_apartment": "Apartments",
        "type_villa": "Villas",
        "city": "City",
        "price": "Price (EGP)",
        "area_min": "Minimum area (m²)",
        "bedrooms_min": "Minimum bedrooms",
        "finishing": "Finishing",
        "mode_section": "3) Search mode",
        "mode": "Mode",
        "mode_hybrid": "Hybrid (filters + meaning)",
        "mode_semantic": "Semantic (understands meaning)",
        "mode_filter": "Filter (numbers only)",
        "tab_search": "🔎 Search",
        "tab_chat": "💬 Assistant",
        "tab_data": "📊 Data",
        "query": "Type your request in Arabic or English",
        "query_placeholder": "I want a 3-bedroom apartment in New Cairo, around 4 million",
        "top_k": "Number of results",
        "search_button": "Search",
        "no_results": "No matches with these filters. Widen the budget or remove a filter.",
        "results": "**{n} results** · search mode: {mode}",
        "chat_caption": "The assistant answers only from the properties in your file, and never invents prices.",
        "chat_input": "Ask about a property or describe what you want",
        "data_count": "**{n} properties** after cleaning",
        "by_type": "Properties per type",
        "prices": "Prices",
        "cleaning_report": "Cleaning report",
        "column_map": "Column map:",
        "closest_note": "Nothing matched exactly, these are the nearest.",
        "place_missing": 'Nothing in this file matches "{place}".',
        "source_note": "Listing data collected from public portals (PropertyFinder 642, Nawy 270, Dubizzle 66, Aqarmap 22) - a teaching project.",
        "db_note": "Stored in SQLite and read back: {db} properties.",
        "error_no_file": "No file yet. Upload a CSV or Excel file with property data.",
        "error_no_rows": "That file has no usable rows after cleaning. Try another file.",
        "code": "Property id",
        "match": "match score",
        "area_unit": "m²",
        "rooms": "bedrooms",
        "baths": "bathrooms",
        "finishing_word": "finishing",
        "not_stated": "not stated",
        "col_compound": "compound",
        "col_id": "id", "col_type": "type", "col_city": "city",
        "col_district": "district", "col_price": "price", "col_area": "area",
        "col_bedrooms": "bedrooms", "col_bathrooms": "bathrooms",
        "col_finishing": "finishing", "col_description": "description",
        "stats_count": "count", "stats_min": "minimum", "stats_max": "maximum",
        "stats_average": "average",
    },
}

TYPE_KEYS = {"ar": TYPE_AR, "en": TYPE_LABELS}
FINISHING_KEYS = {"ar": FINISHING_AR, "en": FINISHING_LABELS}
COMPLETION_KEYS = {"ar": COMPLETION_AR, "en": COMPLETION_LABELS}


def price_text(price: float, lang: str) -> str:
    """A readable price in both languages."""
    if price is None:
        return TEXT[lang]["not_stated"]
    if lang == "ar":
        return format_price(price)
    if price >= 1_000_000:
        return f"EGP {price / 1_000_000:,.2f}M"
    return f"EGP {price:,.0f}"


def count_text(count: int, unit: str, lang: str) -> str:
    """Bedrooms and bathrooms read correctly in both languages."""
    if lang == "en":
        return f"{count} {unit}" if count != 1 else f"{count} {unit[:-1]}"
    if unit == "bedrooms":
        return {1: "غرفة واحدة", 2: "غرفتين"}.get(count, f"{count} غرف")
    return {1: "حمام", 2: "حمامين"}.get(count, f"{count} حمام")


def type_text(property_type: str, lang: str) -> str:
    return TYPE_KEYS[lang].get(property_type, property_type)


def finishing_text(finishing: str, lang: str) -> str:
    return FINISHING_KEYS[lang].get(finishing, TEXT[lang]["not_stated"])


@st.cache_resource(show_spinner=False)
def get_embedder() -> EmbeddingEngine:
    """Load the sentence-transformers model once for the whole session."""
    return EmbeddingEngine()


@st.cache_data(show_spinner=False)
def read_properties(file_name: str, payload: bytes):
    """Bytes -> cleaned catalog. Cached, so re-runs are instant."""
    if file_name.lower().endswith((".xlsx", ".xls")):
        frame = pd.read_excel(io.BytesIO(payload))
    else:
        frame = pd.read_csv(io.BytesIO(payload), encoding="utf-8-sig")
    cleaner = PropertyDataLoader()
    cleaned, report = cleaner.clean(frame)
    catalog, errors = build_catalog(cleaned)
    report["build_errors"] = len(errors)
    # Stage 4 is part of the workflow, not just a notebook demo: store the catalog
    # in SQLite, then read it back and use what the database returns.
    with DatabaseManager(DB_FILE) as db:
        db.clear()
        written = db.save_catalog(catalog)
        reloaded = db.load_catalog()
    report["db_rows"] = written
    report["db_loaded"] = len(reloaded)
    return reloaded, report


def load_source(uploaded, chosen):
    """Uploaded file first, then the real dataset, then the small demo file."""
    if uploaded is not None:
        return read_properties(uploaded.name, uploaded.getvalue())
    path = chosen
    if path and os.path.exists(path):
        with open(path, "rb") as handle:
            return read_properties(os.path.basename(path), handle.read())
    return None, None


def catalog_frame(catalog, lang: str) -> pd.DataFrame:
    """The clean table as a DataFrame with column names in the current language."""
    t = TEXT[lang]
    rows = []
    for prop in catalog:
        rows.append({
            t["col_id"]: prop.property_id,
            t["col_type"]: type_text(prop.property_type, lang),
            t["col_compound"]: prop.compound,
            t["col_city"]: prop.city,
            t["col_district"]: prop.district,
            t["col_price"]: price_text(prop.price, lang),
            t["col_area"]: f"{prop.area:.0f} {t['area_unit']}",
            t["col_bedrooms"]: prop.bedrooms,
            t["col_bathrooms"]: prop.bathrooms,
            t["col_finishing"]: finishing_text(prop.finishing, lang),
            t["col_description"]: prop.description,
        })
    return pd.DataFrame(rows)


def render_property(prop, lang: str, score: float = None) -> None:
    """One result card, in the current language."""
    t = TEXT[lang]
    extra = ", ".join(prop.extra_labels()) if lang == "en" else prop.extra_summary()
    with st.container(border=True):
        left, right = st.columns([3, 1])
        with left:
            st.markdown(f"**{prop.title}**")
            place = f"{prop.district}، {prop.city}" if lang == "ar" else f"{prop.district}, {prop.city}"
            head = type_text(prop.property_type, lang)
            if prop.compound:
                head += f" · {prop.compound}"
            st.caption(f"{head} · {place}")
        with right:
            st.markdown(f"#### {price_text(prop.price, lang)}")
        facts = [f"{prop.area:.0f} {t['area_unit']}",
                 count_text(prop.bedrooms, "bedrooms", lang),
                 count_text(prop.bathrooms, "bathrooms", lang)]
        if lang == "ar":
            facts.append(f"{t['finishing_word']} {finishing_text(prop.finishing, lang)}")
        else:
            facts.append(f"{t['finishing_word']}: {finishing_text(prop.finishing, lang)}")
        if extra:
            facts.append(extra)
        st.write(" · ".join(facts))
        if prop.description:
            st.write(prop.description)
        tail = f"{t['code']}: {prop.property_id}"
        if score is not None:
            tail += f" · {t['match']} {score:.2f}"
        st.caption(tail)


def build_filters(property_type, cities, price_range, min_area, min_bedrooms, finishing_keys):
    filters = {}
    if property_type:
        filters["property_type"] = property_type
    if cities:
        filters["cities"] = list(cities)
    if price_range:
        filters["price_min"] = float(price_range[0])
        filters["price_max"] = float(price_range[1])
    if min_area:
        filters["area_min"] = float(min_area)
    if min_bedrooms:
        filters["bedrooms_min"] = int(min_bedrooms)
    if finishing_keys:
        filters["finishing"] = list(finishing_keys)
    return {key: value for key, value in filters.items() if value not in (None, "", [])}


AR_MILLIONS = re.compile(r"([\d,]+\.?\d*)\s*مليون جنيه")
AR_POUNDS = re.compile(r"([\d,]+)\s*جنيه")


def localize_answer(text: str, lang: str) -> str:
    """The answer writer formats prices in Arabic; show them the same way in English."""
    if lang != "en" or not text:
        return text
    text = AR_MILLIONS.sub(lambda m: "EGP {:,.2f}M".format(float(m.group(1).replace(",", ""))), text)
    return AR_POUNDS.sub(lambda m: "EGP {:,.0f}".format(float(m.group(1).replace(",", ""))), text)


def apply_style(lang: str) -> None:
    """Light theme, and right-to-left layout when the interface is Arabic.

    The whole block is one line that starts with <style> at column 0. A leading
    newline or indentation would make Markdown read it as a code block and print
    the CSS as text on the page.
    """
    rules = [
        ".stApp { background-color: #ffffff; }",
        '[data-testid="stSidebar"] { background-color: #f6f7f9; }',
        '[data-testid="stMetricValue"] { direction: ltr; }',
    ]
    if lang == "ar":
        rules += [
            '.stApp, [data-testid="stSidebar"] { direction: rtl; }',
            '[data-testid="stMarkdownContainer"], [data-testid="stWidgetLabel"] { text-align: right; }',
            '[data-testid="stCaptionContainer"] { direction: rtl; text-align: right; }',
            ".stTextInput input, .stChatInput textarea { direction: rtl; text-align: right; }",
        ]
    st.markdown("<style>" + " ".join(rules) + "</style>", unsafe_allow_html=True)


def main() -> None:
    st.set_page_config(page_title="مساعد العقارات الذكي | Smart Real Estate Assistant",
                       page_icon="🏡", layout="wide")

    # The language switch comes first, so everything under it can use it.
    with st.sidebar:
        choice = st.selectbox(TEXT["ar"]["language"], ["العربية", "English"], index=0, key="lang")
    lang = "ar" if choice == "العربية" else "en"
    t = TEXT[lang]

    apply_style(lang)
    st.title(t["title"])
    st.caption(t["caption"])
    st.caption(t["source_note"])

    with st.sidebar:
        st.subheader(t["data_section"])
        uploaded = st.file_uploader(t["upload"], type=["csv", "xlsx"])
        real_file = next((path for path in REAL_CANDIDATES if os.path.exists(path)), "")
        options = {t["option_real"]: real_file}
        if os.path.exists(DEMO_FILE):
            options[t["option_demo"]] = DEMO_FILE
        chosen_label = st.radio(t["or_choose"], list(options), key="source")
        catalog, report = load_source(uploaded, options[chosen_label])
        if catalog is None:
            st.error(t["error_no_file"])
            st.stop()
        if len(catalog) == 0:
            st.error(t["error_no_rows"])
            st.stop()
        st.success(t["ready"].format(n=len(catalog)))
        if report:
            st.caption(t["cleaned"].format(rows=report["rows_in"],
                                           dups=report.get("dropped_duplicates", 0),
                                           bad=report.get("dropped_bad_price_or_area", 0)))
            if report.get("db_loaded"):
                st.caption(t["db_note"].format(db=report["db_loaded"]))

        st.subheader(t["filters_section"])
        type_labels = [t["type_all"], t["type_apartment"], t["type_villa"]]
        type_keys = [None, "apartment", "villa"]
        type_choice = st.radio(t["type"], type_labels, horizontal=True, key="type")
        cities = st.multiselect(t["city"], catalog.cities(), key="cities")
        prices = [prop.price for prop in catalog]
        low, high = int(min(prices)), int(max(prices))
        price_range = st.slider(t["price"], low, high, (low, high), step=100_000, key="price")
        min_area = st.number_input(t["area_min"], min_value=0, max_value=2000, value=0,
                                   step=10, key="area_min")
        min_bedrooms = st.slider(t["bedrooms_min"], 0, 7, 0, key="bedrooms")
        finishing_labels = [finishing_text(key, lang) for key in FINISHING_AR]
        finishing_pick = st.multiselect(t["finishing"], finishing_labels, key="finishing")

        st.subheader(t["mode_section"])
        mode_labels = {t["mode_hybrid"]: "hybrid", t["mode_semantic"]: "semantic",
                       t["mode_filter"]: "filter"}
        mode_label = st.selectbox(t["mode"], list(mode_labels), key="mode")
        mode = mode_labels[mode_label]

    finishing_keys = [key for key in FINISHING_AR
                      if finishing_text(key, lang) in finishing_pick]
    filters = build_filters(type_keys[type_labels.index(type_choice)], cities, price_range,
                            min_area, min_bedrooms, finishing_keys)

    # One engine + assistant per loaded file. st.cache_data hands back a fresh copy
    # on every run, so the key has to be built from the data, not from id().
    signature = f"{uploaded.name if uploaded else chosen_label}|{len(catalog)}|{report.get('rows_in')}"
    if st.session_state.get("signature") != signature:
        st.session_state.engine = PropertySearchEngine(catalog, get_embedder())
        st.session_state.assistant = RealEstateAssistant(
            st.session_state.engine, writer=LLMAnswerWriter(GeminiClient()))
        st.session_state.signature = signature
        st.session_state.chat = []
        st.session_state.last_search = ""
    engine = st.session_state.engine

    search_tab, chat_tab, data_tab = st.tabs([t["tab_search"], t["tab_chat"], t["tab_data"]])

    with search_tab:
        query = st.text_input(t["query"], placeholder=t["query_placeholder"], key="query")
        top_k = st.slider(t["top_k"], 3, 20, 6, key="top_k")
        if st.button(t["search_button"], type="primary", key="search_button") or query:
            st.session_state.last_search = query
            active_mode = mode if query.strip() else "filter"
            hits = engine.search(mode=active_mode, query=query, filters=filters, top_k=top_k)
            if engine.last_note == "place_not_in_file":
                place = engine.last_place_ar if lang == "ar" else engine.last_place
                st.info(t["place_missing"].format(place=place))
            elif not hits:
                st.info(t["no_results"])
            else:
                if engine.last_note == "closest_only":
                    st.warning(t["closest_note"])
                mode_text = {value: label for label, value in mode_labels.items()}[active_mode]
                st.write(t["results"].format(n=len(hits), mode=mode_text))
                for hit in hits:
                    render_property(hit.property, lang, hit.score)

    with chat_tab:
        st.caption(t["chat_caption"])
        for message in st.session_state.get("chat", []):
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
        question = st.chat_input(t["chat_input"], key="chat_box")
        if question:
            previous = [m["content"] for m in st.session_state.get("chat", [])
                        if m["role"] == "user"]
            if not previous and st.session_state.get("last_search"):
                previous = [st.session_state["last_search"]]
            answer = st.session_state.assistant.ask(question, mode=mode, history=previous)
            st.session_state.chat = list(st.session_state.get("chat", [])) + [
                {"role": "user", "content": question},
                {"role": "assistant", "content": localize_answer(answer.text, lang)},
            ]
            st.rerun()

    with data_tab:
        st.write(t["data_count"].format(n=len(catalog)))
        left, right = st.columns(2)
        with left:
            counts = {type_text(key, lang): value for key, value in catalog.count_by_type().items()}
            st.write(t["by_type"], counts)
        with right:
            stats = {t["stats_" + key]: round(value)
                     for key, value in catalog.price_stats().items()}
            st.write(t["prices"], stats)
        st.dataframe(catalog_frame(catalog, lang), height=420)
        if report:
            with st.expander(t["cleaning_report"]):
                st.json({key: value for key, value in report.items() if key != "column_map"})
                st.write(t["column_map"], report.get("column_map", {}))


if __name__ == "__main__":
    main()
