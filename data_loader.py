"""Stage 1 + 2: read any CSV/Excel property file and clean it.

The file does not have to use our column names. Every header is compared with a
list of Arabic and English aliases, so "السعر", "Price" and "price (EGP)" all
end up in the same place.
"""
from __future__ import annotations

import math
import re

import pandas as pd

from models import (FINISHING_AR, PropertyCatalog, PropertyFactory,
                    normalize_arabic, normalize_key, rooms_word)

# One canonical field -> every spelling we accept for it.
_RAW_ALIASES = {
    "property_id": ["id", "property id", "propertyid", "code", "portallistingid", "portal listing id",
                    "كود", "الكود", "رقم", "رقم العقار"],
    "title": ["title", "name", "العنوان", "عنوان الاعلان", "اسم الاعلان", "الاعلان"],
    "property_type": ["type", "property type", "propertytype",
                      "نوع العقار", "نوع", "الفئه", "category"],
    "city": ["city", "المدينه", "المحافظه", "محافظه"],
    "district": ["district", "location", "المنطقه", "منطقه", "الموقع", "الحي"],
    "compound": ["compound", "compoundname", "compound name", "الكمبوند", "كمبوند", "كومباوند"],
    "developer": ["developer", "developername", "developer name", "المطور", "المطور العقاري"],
    "price": ["price", "priceegp", "price egp", "price (egp)", "السعر", "سعر", "سعر البيع"],
    "price_per_sqm": ["pricepersqm", "pricepersqmEgp", "price per sqm egp", "price per sqm",
                      "سعر المتر"],
    "area": ["area", "areasqm", "area sqm", "area m2", "area (m2)", "المساحه", "مساحه", "size"],
    "bedrooms": ["bedrooms", "rooms", "غرف النوم", "عدد غرف النوم", "غرف"],
    "bathrooms": ["bathrooms", "bath", "الحمامات", "عدد الحمامات", "حمامات"],
    "finishing": ["finishing", "finish", "finishingstatus", "finishing status",
                  "التشطيب", "تشطيب", "حاله التشطيب"],
    "description": ["description", "details", "الوصف", "وصف", "تفاصيل", "ملاحظات"],
    "completion_status": ["completionstatus", "completion status", "حاله التسليم"],
    "delivery_date": ["deliverydate", "delivery date", "تاريخ التسليم"],
    "payment_method": ["paymentmethod", "payment method", "طريقه الدفع"],
    "down_payment": ["downpaymentegp", "down payment egp", "downpayment", "مقدم"],
    "installment_years": ["installmentyears", "installment years", "سنوات التقسيط"],
    "monthly_installment": ["monthlyinstallmentegp", "monthly installment egp", "القسط الشهري"],
    "furnished": ["furnished", "مفروش"],
    "seller_type": ["sellertype", "seller type", "نوع البائع"],
    "url": ["url", "link", "الرابط"],
    "latitude": ["latitude"],
    "longitude": ["longitude", "long"],
    "floor": ["floor", "الدور", "دور", "الطابق"],
    "has_elevator": ["elevator", "has elevator", "مصعد", "اسانسير"],
    "garden_area": ["garden area", "مساحه الحديقه", "مساحه الجنينة"],
    "has_pool": ["pool", "has pool", "حمام سباحه", "مسبح"],
    "floors": ["floors", "عدد الادوار", "ادوار"],
}
# Columns we look at and deliberately do not use (they are not property facts).
IGNORED_COLUMNS = {normalize_key(name) for name in (
    "listingType", "portal", "priceUsd", "currency", "downPaymentPercent",
    "agencyName", "hasPhoneContact", "listedAt", "isVerified", "dealScore",
    "dealTier", "scrapedAt", "address",
)}

COLUMN_ALIASES = {field: [normalize_key(a) for a in names]
                  for field, names in _RAW_ALIASES.items()}

# The real file has 14 property types. The project models Apartment and Villa, so
# every type is mapped on purpose instead of being thrown away:
#   apartment <- Apartment, Studio, Penthouse, Duplex (a flat over two floors),
#                Hotel Apartment
#   villa     <- Villa, Townhouse, Twin House, Chalet, iVilla
#   other     <- Compound Project (a whole project, not a unit), Commercial,
#                Medical, Building   -> kept as OtherProperty, never mixed in
TYPE_MAP = {
    "apartment": ["شقه", "شقق", "apartment", "apartments", "flat", "apt",
                  "استوديو", "studio", "penthouse", "duplex", "hotel apartment",
                  "hotel apartments"],
    "villa": ["فيلا", "فيلات", "villa", "villas", "townhouse", "town house",
              "تاون هاوس", "twin house", "twinhouse", "chalet", "chalets", "شاليه",
              "ivilla", "i villa"],
    "other": ["other", "other property", "otherproperty",
              "compound project", "commercial", "medical", "building", "office",
              "shop", "retail", "land", "مكتب", "تجاري"],
}
FINISHING_MAP = {
    "super_lux": ["سوبر لوكس", "super lux", "superlux", "super-lux", "الترا لوكس"],
    "finished": ["متشطبه", "مشطبه", "تشطيب كامل", "finished", "ready", "fully finished"],
    "semi_finished": ["نص تشطيب", "نصف تشطيب", "semi finished", "semi-finished", "half finished"],
    "core_shell": ["طوب احمر", "علي الطوب", "core", "core and shell", "shell"],
}
FINISHING_CANONICAL = {"super_lux", "finished", "semi_finished", "core_shell", "unknown"}
FINISHING_ALIASES = {name: [normalize_key(word) for word in words]
                     for name, words in FINISHING_MAP.items()}
COMPLETION_MAP = {
    "ready": "ready", "ready to move": "ready", "delivered": "ready",
    "off plan": "off_plan", "off-plan": "off_plan", "under construction": "off_plan",
}
YES_WORDS = ["نعم", "يوجد", "yes", "y", "true", "1", "متوفر"]
NO_WORDS = ["لا", "no", "n", "false", "0", "غير متوفر"]

UNKNOWN_TEXT = "غير محدد"


def to_number(value, allow_million_shortcut: bool = False):
    """Read a number out of messy text: '3,650,000', '3.65 مليون', '١٢٠ م2'."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        if isinstance(value, float) and math.isnan(value):
            return None
        return float(value)
    text = normalize_arabic(str(value)).strip()
    if not text:
        return None
    text = text.replace(",", "").replace("،", "").replace("\u066c", "").replace("\u00a0", " ")
    multiplier = 1.0
    if re.search(r"(مليون|million)", text):
        multiplier = 1_000_000
    elif re.search(r"(الف|k\b)", text):
        multiplier = 1_000
    elif allow_million_shortcut and re.search(r"\d\s*m\b", text):
        multiplier = 1_000_000
    match = re.search(r"-?\d+(?:\.\d+)?", text)
    if not match:
        return None
    return float(match.group()) * multiplier


def to_yes_no(value):
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    text = normalize_key(value)
    if not text:
        return None
    if text in YES_WORDS:
        return True
    if text in NO_WORDS:
        return False
    return None


def read_file(source) -> pd.DataFrame:
    """Read a path, an uploaded file object or an existing DataFrame."""
    if isinstance(source, pd.DataFrame):
        return source.copy()
    if hasattr(source, "read"):
        name = str(getattr(source, "name", "")).lower()
        if name.endswith((".xlsx", ".xls")):
            return pd.read_excel(source)
        return pd.read_csv(source, encoding="utf-8-sig")
    path = str(source)
    if path.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(path)
    return pd.read_csv(path, encoding="utf-8-sig")


def build_catalog(frame: pd.DataFrame):
    """Turn cleaned rows into Property objects. Returns (catalog, errors)."""
    properties, errors = [], []
    for row in frame.to_dict("records"):
        fields = {k: v for k, v in row.items() if k is not None}
        try:
            properties.append(PropertyFactory.create(**fields))
        except (ValueError, TypeError) as exc:
            errors.append(str(exc))
    return PropertyCatalog(properties), errors


class PropertyDataLoader:
    """Turns a messy file into a clean PropertyCatalog."""

    def __init__(self, aliases: dict = None):
        self._aliases = aliases or COLUMN_ALIASES
        self.last_report = {}

    # ---------- headers ----------
    def match_column(self, header: str):
        """Best canonical field for one header, or (None, 0)."""
        key = normalize_key(header)
        if not key:
            return None, 0
        for field, options in self._aliases.items():
            if key in options:
                return field, 2
        best_field, best_score = None, 0
        for field, options in self._aliases.items():
            for option in options:
                # The header has to contain the alias. The other direction would let a
                # short header such as "portal" grab a long field name.
                if option and option in key:
                    if len(option) > best_score:
                        best_field, best_score = field, len(option)
        return best_field, best_score

    def normalize_columns(self, df: pd.DataFrame):
        mapping, unmapped, used = {}, [], set()
        for column in df.columns:
            if normalize_key(column) in IGNORED_COLUMNS:
                unmapped.append(str(column))
                continue
            field, _score = self.match_column(column)
            if field and field not in used:
                mapping[column] = field
                used.add(field)
            else:
                unmapped.append(str(column))
        renamed = df.rename(columns=mapping)
        renamed = renamed[[c for c in renamed.columns if c in used]]
        return renamed, mapping, unmapped

    # ---------- cleaning ----------
    def clean(self, df: pd.DataFrame):
        report = {"rows_in": int(len(df))}
        df = df.dropna(how="all")
        df, mapping, unmapped = self.normalize_columns(df)
        report["column_map"] = {str(k): v for k, v in mapping.items()}
        report["unmapped_columns"] = unmapped

        for column in ("title", "city", "district", "description", "compound"):
            if column in df.columns:
                df[column] = df[column].apply(
                    lambda v: " ".join(str(v).split()) if v is not None and not pd.isna(v) else "")

        if "price" in df.columns:
            df["price"] = df["price"].apply(lambda v: to_number(v, allow_million_shortcut=True))
        if "area" in df.columns:
            df["area"] = df["area"].apply(to_number)
        for column in ("bedrooms", "bathrooms", "floor", "floors", "garden_area",
                       "price_per_sqm", "down_payment", "installment_years",
                       "monthly_installment", "latitude", "longitude"):
            if column in df.columns:
                df[column] = df[column].apply(to_number)
        for column in ("has_elevator", "has_pool", "furnished"):
            if column in df.columns:
                df[column] = df[column].apply(to_yes_no)

        # property type -> apartment / villa
        if "property_type" in df.columns:
            def map_type(value):
                if value is None or pd.isna(value):
                    return None
                key = normalize_key(value)
                for name, words in TYPE_MAP.items():
                    if key in words:
                        return name
                for name, words in TYPE_MAP.items():
                    for word in words:
                        if word and word in key:
                            return name
                return None
            df["property_type"] = df["property_type"].apply(map_type)
        else:
            df["property_type"] = None

        # finishing -> canonical key
        if "finishing" in df.columns:
            def map_finishing(value):
                if value is None or pd.isna(value):
                    return None
                key = normalize_key(value)
                if not key:
                    return None
                canonical = key.replace(" ", "_")
                if canonical in FINISHING_CANONICAL:
                    return canonical
                for name, words in FINISHING_ALIASES.items():
                    if key in words:
                        return name
                best, best_length = None, 0
                for name, words in FINISHING_ALIASES.items():
                    for word in words:
                        if word and word in key and len(word) > best_length:
                            best, best_length = name, len(word)
                return best or "unknown"
            df["finishing"] = df["finishing"].apply(map_finishing)
        else:
            df["finishing"] = None

        report["missing_price"] = int(df["price"].isna().sum()) if "price" in df.columns else 0
        report["missing_area"] = int(df["area"].isna().sum()) if "area" in df.columns else 0

        # Repair what can be repaired before dropping anything: a missing area or a
        # missing price can often be rebuilt from the price per square metre.
        report["repaired_area"] = 0
        report["repaired_price"] = 0
        if "price_per_sqm" in df.columns and "area" in df.columns and "price" in df.columns:
            per_sqm = df["price_per_sqm"]
            usable = per_sqm.notna() & (per_sqm > 0)
            fill_area = df["area"].isna() & df["price"].notna() & usable
            df.loc[fill_area, "area"] = df.loc[fill_area, "price"] / per_sqm[fill_area]
            report["repaired_area"] = int(fill_area.sum())
            fill_price = df["price"].isna() & df["area"].notna() & usable
            df.loc[fill_price, "price"] = df.loc[fill_price, "area"] * per_sqm[fill_price]
            report["repaired_price"] = int(fill_price.sum())

        # completion status -> ready / off_plan / unknown
        if "completion_status" in df.columns:
            df["completion_status"] = df["completion_status"].apply(
                lambda value: COMPLETION_MAP.get(normalize_key(value), "unknown")
                if value is not None and not pd.isna(value) else "unknown")
        else:
            df["completion_status"] = "unknown"

        # rows we cannot use at all
        before = len(df)
        df = df[df["property_type"].notna()]
        report["dropped_unknown_type"] = before - len(df)
        before = len(df)
        df = df[df["price"].notna() & (df["price"] > 0) & df["area"].notna() & (df["area"] > 0)]
        report["dropped_bad_price_or_area"] = before - len(df)

        # duplicates: same listing url first, then same title/place/price/area
        report["dropped_duplicate_urls"] = 0
        if "url" in df.columns:
            before_urls = len(df)
            df = df.drop_duplicates(subset=["url"], keep="first")
            report["dropped_duplicate_urls"] = before_urls - len(df)
        before = len(df)
        keys = [c for c in ("title", "city", "district", "price", "area", "bedrooms")
                if c in df.columns]
        if keys:
            df = df.drop_duplicates(subset=keys, keep="first")
        report["dropped_duplicates"] = before - len(df)

        # missing values
        for column, default in (("bedrooms", 0), ("bathrooms", 0)):
            if column not in df.columns:
                df[column] = default
            missing = int(df[column].isna().sum())
            if missing:
                median = df.groupby("property_type")[column].transform("median")
                df[column] = df[column].fillna(median).fillna(default)
            report[f"filled_{column}"] = missing
        df["bedrooms"] = df["bedrooms"].astype(int)
        df["bathrooms"] = df["bathrooms"].astype(int)

        for column in ("city", "district"):
            if column not in df.columns:
                df[column] = ""
            missing = int((df[column].astype(str).str.strip() == "").sum())
            df[column] = df[column].replace("", UNKNOWN_TEXT).fillna(UNKNOWN_TEXT)
            report[f"filled_{column}"] = missing

        if "title" not in df.columns:
            df["title"] = ""
        missing_titles = int((df["title"].astype(str).str.strip() == "").sum())
        df["title"] = df.apply(
            lambda r: (r["title"] if str(r["title"]).strip() else
                       f"{'شقة' if r['property_type'] == 'apartment' else 'فيلا'} "
                       f"{int(r['bedrooms'])} {rooms_word(r['bedrooms'])} في {r['district']}"), axis=1)
        report["generated_titles"] = missing_titles

        if "description" not in df.columns:
            df["description"] = ""
        if "compound" not in df.columns:
            df["compound"] = ""
        df["compound"] = df["compound"].fillna("")

        for column in ("original_type", "developer", "delivery_date", "payment_method",
                       "seller_type", "url", "down_payment", "installment_years",
                       "monthly_installment", "furnished", "latitude", "longitude",
                       "price_per_sqm"):
            if column not in df.columns:
                df[column] = None
        df["url"] = df["url"].fillna("")
        missing_finishing = int(df["finishing"].isna().sum())
        df["finishing"] = df["finishing"].fillna("unknown")
        report["filled_finishing"] = missing_finishing

        missing_desc = int((df["description"].astype(str).str.strip() == "").sum())
        # Only write a description when the file had a description column. The real
        # listings have none, and inventing one would look like real data.
        if "description" in report.get("column_map", {}).values():
            df["description"] = df.apply(
            lambda r: (r["description"] if str(r["description"]).strip() else
                       f"{'شقة' if r['property_type'] == 'apartment' else 'فيلا'} "
                       f"{int(r['bedrooms'])} {rooms_word(r['bedrooms'])} في {r['district']}، {r['city']}، "
                           f"مساحة {int(r['area'])} متر، تشطيب "
                           f"{FINISHING_AR.get(r['finishing'], 'غير محدد')}."), axis=1)
            report["generated_descriptions"] = missing_desc
        else:
            df["description"] = ""
            report["generated_descriptions"] = 0

        # unique ids
        if "property_id" not in df.columns:
            df["property_id"] = ""
        df["property_id"] = df["property_id"].astype(str).str.strip()
        df = df.reset_index(drop=True)
        seen, ids = set(), []
        for index, value in enumerate(df["property_id"]):
            candidate = value if value and value.lower() != "nan" and value not in seen else ""
            if not candidate:
                suffix = index + 1
                candidate = f"P{suffix:04d}"
                while candidate in seen:
                    suffix += 1
                    candidate = f"P{suffix:04d}"
            seen.add(candidate)
            ids.append(candidate)
        df["property_id"] = ids

        report["rows_out"] = int(len(df))
        return df.reset_index(drop=True), report

    # ---------- public API ----------
    def load(self, source):
        """Read + clean + build the catalog. Returns (catalog, report)."""
        raw = read_file(source)
        cleaned, report = self.clean(raw)
        catalog, errors = build_catalog(cleaned)
        report["build_errors"] = len(errors)
        report["types"] = catalog.count_by_type()
        self.last_report = report
        return catalog, report


def build_demo_dataframe() -> pd.DataFrame:
    """A tiny messy table so the notebook always runs, even with no file uploaded."""
    rows = [
        ["شقة 3 غرف في التجمع الخامس", "شقة", "القاهرة الجديدة", "التجمع الخامس", "4,200,000", "140 م2", 3, 2, "سوبر لوكس", 2, "نعم"],
        ["Apartment in Rehab", "Apartment", "القاهرة الجديدة", "الرحاب", 3100000, 120, "3", "2", "متشطبة", 1, "نعم"],
        ["فيلا بحديقة في مدينتي", "فيلا", "القاهرة الجديدة", "مدينتي", "9,500,000", 320, 5, 4, "نصف تشطيب", None, None],
        ["شقة في المعادي", "شقة", "المعادي", "زهراء المعادي", "2,800,000", "110", 2, 1, "متشطبة", 4, "لا"],
        ["Villa in Sheikh Zayed", "Villa", "الشيخ زايد", "الحي الأول", 12500000, 400, 5, 5, "سوبر لوكس", None, "نعم"],
        ["شقة 3 غرف في التجمع الخامس", "شقة", "القاهرة الجديدة", "التجمع الخامس", "4,200,000", "140 م2", 3, 2, "سوبر لوكس", 2, "نعم"],
        ["شقة استوديو في مدينة نصر", "شقة", "مدينة نصر", "الحي العاشر", "1,400,000", 60, 1, 1, "", 3, "نعم"],
        ["شقة في 6 أكتوبر", "شقق", "6 أكتوبر", "الحي المتميز", 0, 130, 3, 2, "طوب أحمر", 0, None],
        ["Townhouse in Maadi", "townhouse", "المعادي", "دجلة", "7,100,000", "260", 4, 3, "Finished", None, None],
        ["شقة في الشيخ زايد", "شقة", "الشيخ زايد", "الحي الثاني", "٣٬٦٠٠٬٠٠٠", "125", 3, 2, "سوبر لوكس", 2, "نعم"],
    ]
    columns = ["العنوان", "نوع العقار", "المدينة", "المنطقة", "السعر", "Area (m2)",
               "غرف النوم", "Bathrooms", "التشطيب", "الدور", "مصعد"]
    return pd.DataFrame(rows, columns=columns)
