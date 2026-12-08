"""Domain model: the OOP core of the AI Real Estate Assistant.

Class map
---------
Property (abstract base class)
|-- Apartment
`-- Villa
PropertyCatalog   : a collection of Property objects (composition)
PropertyFactory   : builds the right subclass from a plain dict

OOP ideas used here
-------------------
Encapsulation : attributes live behind read-only properties, setters validate.
Abstraction   : Property declares what every property must be able to do.
Inheritance   : Apartment and Villa inherit shared data + behaviour.
Polymorphism  : summary(), extra_features(), search_keywords() and search_text()
                behave differently per subclass, but callers use them the same way.
"""
from __future__ import annotations

import inspect
import json
import math
import re
from abc import ABC, abstractmethod

TYPE_LABELS = {"apartment": "Apartment", "villa": "Villa", "other": "Other property"}
TYPE_AR = {"apartment": "شقة", "villa": "فيلا", "other": "عقار آخر"}

COMPLETION_LABELS = {"ready": "Ready to move", "off_plan": "Off-Plan", "unknown": "Not stated"}
COMPLETION_AR = {"ready": "جاهز للاستلام", "off_plan": "تحت الإنشاء", "unknown": "غير محدد"}

FINISHING_LABELS = {
    "super_lux": "Super Lux",
    "finished": "Finished",
    "semi_finished": "Semi Finished",
    "core_shell": "Core & Shell",
    "unknown": "Not stated",
}
FINISHING_AR = {
    "super_lux": "سوبر لوكس",
    "finished": "متشطبة",
    "semi_finished": "نصف تشطيب",
    "core_shell": "طوب أحمر",
    "unknown": "غير محدد",
}

# Arabic description cues -> English tags.
# Why: the embedding model (all-MiniLM-L6-v2) is English-first, so we give it an
# English tag line per property. That keeps Arabic queries working without a
# bigger model.
DESCRIPTION_TAGS = {
    "هادي": "quiet",
    "هادئ": "quiet",
    "هاديه": "quiet",
    "عائلات": "family friendly",
    "عائلي": "family friendly",
    "مدارس": "near schools",
    "مدرسه": "near schools",
    "حديقه": "garden",
    "حدائق": "garden",
    "مسبح": "swimming pool",
    "حمام سباحه": "swimming pool",
    "كمبوند": "compound",
    "خدمات": "close to services",
    "مول": "near mall",
    "مترو": "near metro",
    "امن": "gated with security",
    "حراسه": "gated with security",
    "جراج": "parking",
    "باركنج": "parking",
    "مصعد": "elevator",
    "اطلاله": "view",
    "فيو": "view",
    "واسع": "spacious",
    "فسيح": "spacious",
    "فاخر": "luxury",
    "راقي": "upscale",
    "جديد": "new build",
}

_AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")


def normalize_arabic(text: str) -> str:
    """Unify Arabic spelling so the same word always looks the same.

    Removes tashkeel and tatweel, and unifies alef / ya / ta-marbuta variants.
    """
    text = str(text).translate(_AR_DIGITS)
    text = re.sub(r"[\u064B-\u065F\u0670\u0640]", "", text)
    for src, dst in (("أ", "ا"), ("إ", "ا"), ("آ", "ا"), ("ٱ", "ا"),
                     ("ى", "ي"), ("ئ", "ي"), ("ؤ", "و"), ("ة", "ه")):
        text = text.replace(src, dst)
    return text


def normalize_key(text: str) -> str:
    """Lowercase, drop punctuation and collapse spaces (used for matching)."""
    text = normalize_arabic(text).lower()
    # Arabic comma / semicolon / question mark and friends are inside the
    # Arabic unicode block, so they have to be removed before the generic pass.
    text = re.sub(r"[\u060c\u061b\u061f\u066a-\u066d\u06d4]", " ", text)
    text = re.sub(r"[^\w\u0600-\u06FF]+", " ", text)
    return " ".join(text.split())


def _same_place(wanted: str, actual: str) -> bool:
    """Exact place match, so "Cairo" does not quietly mean "New Cairo"."""
    left, right = normalize_key(wanted), normalize_key(actual)
    return bool(left) and left == right


def description_tags(text: str) -> list:
    """Turn Arabic description cues into English tags for semantic search."""
    norm = normalize_key(text)
    tags = []
    for cue, tag in DESCRIPTION_TAGS.items():
        if cue in norm and tag not in tags:
            tags.append(tag)
    return tags


def _text(value) -> str:
    """Clean text field. Empty for None / NaN / the literal 'nan' pandas writes."""
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    text = str(value)
    if text.strip().lower() in ("nan", "none", "nat", "<na>"):
        return ""
    return " ".join(text.split())


def rooms_word(count) -> str:
    """Arabic needs a singular after 1."""
    return "غرفة" if int(count or 0) == 1 else "غرف"


def _optional_float(value):
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(number) else number


def _optional_int(value):
    number = _optional_float(value)
    return None if number is None else int(number)


def _optional_bool(value):
    if value is None or value == "":
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    return bool(value)


def format_price(price: float) -> str:
    if price is None:
        return "غير محدد"
    if price >= 1_000_000:
        return f"{price / 1_000_000:.2f} مليون جنيه"
    return f"{price:,.0f} جنيه"


class Property(ABC):
    """Abstract base class for every property in the catalog."""

    def __init__(self, property_id, title, city, district, price, area,
                 bedrooms, bathrooms, finishing="unknown", description="",
                 compound="", original_type="", developer="", completion_status="unknown",
                 delivery_date="", payment_method="", down_payment=None,
                 installment_years=None, monthly_installment=None, furnished=None,
                 seller_type="", url="", latitude=None, longitude=None,
                 price_per_sqm=None):
        self._property_id = _text(property_id) or "unknown"
        self._title = _text(title)
        self._city = _text(city)
        self._district = _text(district)
        self._price = self._positive(price, "price")
        self._area = self._positive(area, "area")
        self._bedrooms = int(bedrooms) if bedrooms not in (None, "") else 0
        self._bathrooms = int(bathrooms) if bathrooms not in (None, "") else 0
        self._finishing = finishing if finishing in FINISHING_LABELS else "unknown"
        self._description = _text(description)
        self._compound = _text(compound)
        # Everything the real listings carry that is not shared by every property type.
        self._details = {
            "original_type": _text(original_type),
            "developer": _text(developer),
            "completion_status": completion_status if completion_status in COMPLETION_LABELS else "unknown",
            "delivery_date": _text(delivery_date),
            "payment_method": _text(payment_method),
            "down_payment": _optional_float(down_payment),
            "installment_years": _optional_int(installment_years),
            "monthly_installment": _optional_float(monthly_installment),
            "furnished": _optional_bool(furnished),
            "seller_type": _text(seller_type),
            "url": _text(url),
            "latitude": _optional_float(latitude),
            "longitude": _optional_float(longitude),
            "price_per_sqm": _optional_float(price_per_sqm),
        }

    # ---------- internal helpers ----------
    @staticmethod
    def _positive(value, field_name: str) -> float:
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"{field_name} must be a number, got {value!r}")
        if number <= 0:
            raise ValueError(f"{field_name} must be greater than zero, got {number}")
        return number

    # ---------- read-only data (encapsulation) ----------
    @property
    def property_id(self) -> str:
        return self._property_id

    @property
    def title(self) -> str:
        return self._title

    @property
    def city(self) -> str:
        return self._city

    @property
    def district(self) -> str:
        return self._district

    @property
    def price(self) -> float:
        return self._price

    @price.setter
    def price(self, value) -> None:
        self._price = self._positive(value, "price")

    @property
    def area(self) -> float:
        return self._area

    @area.setter
    def area(self, value) -> None:
        self._area = self._positive(value, "area")

    @property
    def bedrooms(self) -> int:
        return self._bedrooms

    @property
    def bathrooms(self) -> int:
        return self._bathrooms

    @property
    def finishing(self) -> str:
        return self._finishing

    @property
    def description(self) -> str:
        return self._description

    @property
    def compound(self) -> str:
        return self._compound

    @property
    def details(self) -> dict:
        """Read-only copy of the extra listing fields (developer, payment plan, ...)."""
        return dict(self._details)

    # ---------- the abstract part (abstraction) ----------
    @property
    @abstractmethod
    def property_type(self) -> str:
        """Machine name of the type: 'apartment' or 'villa'."""

    @abstractmethod
    def extra_features(self) -> dict:
        """Fields that only this subtype has."""

    @abstractmethod
    def search_keywords(self) -> list:
        """Extra words that describe this subtype (used by semantic search)."""

    @abstractmethod
    def extra_summary(self) -> str:
        """Short Arabic text for the subtype specific part."""

    @abstractmethod
    def extra_labels(self) -> list:
        """The same extra features as short English labels (used in English answers)."""

    # ---------- shared behaviour (polymorphism) ----------
    def price_per_meter(self) -> float:
        return self._price / self._area

    def price_text(self) -> str:
        return format_price(self._price)

    def matches(self, filters: dict) -> bool:
        """True when this property satisfies every filter in the dict."""
        if not filters:
            return True
        wanted_type = filters.get("property_type")
        if wanted_type and wanted_type != self.property_type:
            return False
        city = filters.get("city")
        if city and not _same_place(city, self._city):
            return False
        cities = filters.get("cities")
        if cities and not any(_same_place(c, self._city) for c in cities):
            return False
        district = filters.get("district")
        if district and not _same_place(district, self._district):
            return False
        compound = filters.get("compound")
        if compound and normalize_key(compound) not in normalize_key(self._compound):
            return False
        if filters.get("price_min") is not None and self._price < filters["price_min"]:
            return False
        if filters.get("price_max") is not None and self._price > filters["price_max"]:
            return False
        if filters.get("area_min") is not None and self._area < filters["area_min"]:
            return False
        if filters.get("area_max") is not None and self._area > filters["area_max"]:
            return False
        if filters.get("bedrooms_min") is not None and self._bedrooms < filters["bedrooms_min"]:
            return False
        if filters.get("bathrooms_min") is not None and self._bathrooms < filters["bathrooms_min"]:
            return False
        finishing = filters.get("finishing")
        if finishing:
            allowed = [finishing] if isinstance(finishing, str) else list(finishing)
            if self._finishing not in allowed:
                return False
        return True

    def place(self) -> str:
        """'district, city', or just the city when the two are the same."""
        if self._district and normalize_key(self._district) != normalize_key(self._city):
            return f"{self._district}، {self._city}"
        return self._city or self._district

    def summary(self) -> str:
        head = (f"{TYPE_AR.get(self.property_type, 'عقار')} {self._bedrooms} {rooms_word(self._bedrooms)} "
                f"في {self.place()} — {self._area:.0f} م² — {self.price_text()}")
        parts = [part for part in (self.extra_summary(), self.detail_summary()) if part]
        return f"{head} — {' — '.join(parts)}" if parts else head

    def detail_summary(self) -> str:
        """Arabic one-liner for the listing details that are not subtype specific."""
        bits = []
        if self._compound:
            bits.append(self._compound)
        if self._details["developer"]:
            bits.append(self._details["developer"])
        bits.append(COMPLETION_AR.get(self._details["completion_status"], ""))
        if self._details["payment_method"]:
            bits.append(self._details["payment_method"])
        return "، ".join(bit for bit in bits if bit)

    def search_text(self) -> str:
        """Text that gets embedded for semantic search (Arabic + English)."""
        parts = [
            self._title,
            self._description,
            (f"{TYPE_LABELS.get(self.property_type, 'property')} for sale in "
             f"{self._district}, {self._city}.".replace(", " + self._city + ".", ".")
             if normalize_key(self._district) == normalize_key(self._city)
             else f"{TYPE_LABELS.get(self.property_type, 'property')} for sale in "
                  f"{self._district}, {self._city}."),
            (f"{self._bedrooms} bedrooms, {self._bathrooms} bathrooms, "
             f"{self._area:.0f} square meters."),
            f"finishing: {FINISHING_LABELS.get(self._finishing, 'not stated')}.",
        ]
        if self._compound:
            parts.append(f"inside {self._compound} compound.")
        parts.extend(self.search_keywords())
        parts.extend(description_tags(self._description))
        # The real listings have no description column, so the text below is built
        # from the columns that do exist. Nothing is invented.
        details = self._details
        if details["original_type"] and details["original_type"].lower() != self.property_type:
            parts.append(f"listing type: {details['original_type']}.")
        if details["developer"]:
            parts.append(f"built by {details['developer']}.")
        parts.append(f"{COMPLETION_LABELS.get(details['completion_status'], 'status not stated')}.")
        if details["delivery_date"]:
            parts.append(f"delivery {details['delivery_date']}.")
        if details["payment_method"]:
            parts.append(f"payment: {details['payment_method']}.")
        if details["installment_years"]:
            parts.append(f"installments over {details['installment_years']} years.")
        if details["furnished"]:
            parts.append("furnished.")
        if details["seller_type"]:
            parts.append(f"sold by {details['seller_type']}.")
        return " ".join(p for p in parts if p)

    def to_record(self) -> dict:
        """Flat dict for SQLite (subtype fields go into extra_json)."""
        return {
            "property_id": self._property_id,
            "property_type": self.property_type,
            "title": self._title,
            "city": self._city,
            "district": self._district,
            "price": self._price,
            "area": self._area,
            "bedrooms": self._bedrooms,
            "bathrooms": self._bathrooms,
            "finishing": self._finishing,
            "description": self._description,
            "compound": self._compound,
            "extra_json": json.dumps({**self.extra_features(), **self._details}, ensure_ascii=False),
        }

    def __repr__(self) -> str:
        return (f"{self.__class__.__name__}(id={self._property_id!r}, "
                f"{self._district}, {self._price:.0f} EGP, {self._area:.0f} m2)")


class Apartment(Property):
    """An apartment: has a floor and may have an elevator."""

    def __init__(self, floor=None, has_elevator=None, **kwargs):
        super().__init__(**kwargs)
        self._floor = _optional_int(floor)
        self._has_elevator = _optional_bool(has_elevator)

    @property
    def property_type(self) -> str:
        return "apartment"

    @property
    def floor(self):
        return self._floor

    @property
    def has_elevator(self):
        return self._has_elevator

    def extra_features(self) -> dict:
        return {"floor": self._floor, "has_elevator": self._has_elevator}

    def search_keywords(self) -> list:
        words = ["apartment", "flat", "شقة"]
        if self._has_elevator:
            words.append("elevator")
        if self._floor == 0:
            words.append("ground floor")
        return words

    def extra_summary(self) -> str:
        bits = []
        if self._floor is not None:
            bits.append("دور أرضي" if self._floor == 0 else f"الدور {self._floor}")
        if self._has_elevator:
            bits.append("بمصعد")
        return "، ".join(bits)

    def extra_labels(self) -> list:
        bits = []
        if self._floor is not None:
            bits.append("ground floor" if self._floor == 0 else f"floor {self._floor}")
        if self._has_elevator:
            bits.append("elevator")
        return bits


class Villa(Property):
    """A villa: has a garden (and maybe a pool)."""

    def __init__(self, garden_area=None, has_pool=None, floors=None, **kwargs):
        super().__init__(**kwargs)
        self._garden_area = _optional_float(garden_area) or 0.0
        self._has_pool = bool(_optional_bool(has_pool))
        self._floors = _optional_int(floors)

    @property
    def property_type(self) -> str:
        return "villa"

    @property
    def garden_area(self) -> float:
        return self._garden_area

    @property
    def has_pool(self) -> bool:
        return self._has_pool

    @property
    def floors(self):
        return self._floors

    def extra_features(self) -> dict:
        return {"garden_area": self._garden_area, "has_pool": self._has_pool,
                "floors": self._floors}

    def search_keywords(self) -> list:
        words = ["villa", "standalone house", "فيلا"]
        if self._garden_area > 0:
            words.extend(["private garden", "garden"])
        if self._has_pool:
            words.append("swimming pool")
        return words

    def extra_summary(self) -> str:
        bits = []
        if self._garden_area:
            bits.append(f"حديقة {self._garden_area:.0f} م²")
        if self._has_pool:
            bits.append("بمسبح")
        if self._floors:
            bits.append(f"{self._floors} أدوار")
        return "، ".join(bits)

    def extra_labels(self) -> list:
        bits = []
        if self._garden_area:
            bits.append(f"garden {self._garden_area:.0f} m2")
        if self._has_pool:
            bits.append("pool")
        if self._floors:
            bits.append(f"{self._floors} floors")
        return bits


class OtherProperty(Property):
    """Fallback for listings that are neither a flat nor a villa.

    Commercial units, medical units and whole compound projects are kept instead of
    being thrown away, but they are never mixed into the flat/villa results.
    """

    @property
    def property_type(self) -> str:
        return "other"

    def extra_features(self) -> dict:
        return {}

    def search_keywords(self) -> list:
        kind = self._details["original_type"].lower()
        return [kind or "property", "investment", "عقار"]

    def extra_summary(self) -> str:
        return self._details["original_type"]

    def extra_labels(self) -> list:
        return [self._details["original_type"]] if self._details["original_type"] else []


class PropertyFactory:
    """Creates the right subclass from a plain dict (one place to add new types)."""

    _types = {"apartment": Apartment, "villa": Villa, "other": OtherProperty}
    _accepted = {}

    @classmethod
    def register(cls, name: str, klass) -> None:
        cls._types[name] = klass
        cls._accepted.pop(klass, None)

    @classmethod
    def _accepted_arguments(cls, klass) -> set:
        """Argument names the class constructor accepts, so a shared row can carry
        columns that belong to the other subtype."""
        if klass not in cls._accepted:
            names = set()
            for parent in klass.__mro__:
                init = parent.__dict__.get("__init__")
                if init is None:
                    continue
                for param in inspect.signature(init).parameters.values():
                    if (param.kind in (param.POSITIONAL_OR_KEYWORD, param.KEYWORD_ONLY)
                            and param.name != "self"):
                        names.add(param.name)
            cls._accepted[klass] = names
        return cls._accepted[klass]

    @classmethod
    def available_types(cls) -> list:
        return sorted(cls._types)

    @classmethod
    def create(cls, property_type: str, **fields):
        key = str(property_type or "").strip().lower()
        if key not in cls._types:
            raise ValueError(f"unknown property type: {property_type!r}")
        klass = cls._types[key]
        accepted = cls._accepted_arguments(klass)
        payload = {k: v for k, v in fields.items() if k in accepted}
        return klass(**payload)

    @classmethod
    def from_record(cls, record: dict):
        extra = record.get("extra_json") or "{}"
        if isinstance(extra, str):
            extra = json.loads(extra or "{}")
        payload = dict(record)
        payload.pop("extra_json", None)
        payload.update(extra)
        return cls.create(payload.pop("property_type"), **payload)


class PropertyCatalog:
    """A collection of Property objects. Owns its list, so nobody edits it by accident."""

    def __init__(self, properties=None):
        self._items = []
        for prop in properties or []:
            self.add(prop)

    def add(self, prop) -> None:
        if not isinstance(prop, Property):
            raise TypeError("PropertyCatalog only accepts Property objects")
        self._items.append(prop)

    def extend(self, properties) -> None:
        for prop in properties:
            self.add(prop)

    @property
    def properties(self) -> tuple:
        return tuple(self._items)

    def __len__(self) -> int:
        return len(self._items)

    def __iter__(self):
        return iter(self._items)

    def __getitem__(self, index):
        return self._items[index]

    def filter(self, **filters) -> "PropertyCatalog":
        clean = {k: v for k, v in filters.items() if v not in (None, "", [])}
        return PropertyCatalog([p for p in self._items if p.matches(clean)])

    def cities(self) -> list:
        return sorted({p.city for p in self._items if p.city})

    def districts(self, city: str = None) -> list:
        wanted = normalize_key(city) if city else None
        return sorted({p.district for p in self._items
                       if p.district and (not wanted or normalize_key(p.city) == wanted)})

    def compounds(self) -> list:
        """Compound names that really appear in the loaded catalog."""
        return sorted({p.compound for p in self._items if p.compound})

    def count_by_type(self) -> dict:
        counts = {}
        for prop in self._items:
            counts[prop.property_type] = counts.get(prop.property_type, 0) + 1
        return counts

    def price_stats(self) -> dict:
        if not self._items:
            return {"count": 0}
        prices = [p.price for p in self._items]
        return {
            "count": len(prices),
            "min": min(prices),
            "max": max(prices),
            "average": sum(prices) / len(prices),
        }
