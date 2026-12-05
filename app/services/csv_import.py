"""Module 2 - bulk CSV upload: parsing and row validation (no database access, so it is fully unit-testable).

`parse_csv` turns the uploaded bytes into a table of text cells (file-level problems raise `CsvError`);
`validate_rows` checks every row with the entity's Pydantic Create model and reports problems per row and column.
The database checks (foreign keys, duplicates against stored data) are done afterwards by `app.services.data_service`.

Accepted files: UTF-8 (with or without BOM) or Windows-1252 text, comma or semicolon separated, first row = header,
dates as YYYY-MM-DD. Header names are case-insensitive. An optional id column (e.g. `po_id`) keeps that id; without it the
database assigns one. Columns that are derived or internal (`delay_days`, `transit_days`, `is_outlier`, `created_at`) are
ignored with a warning, as are unknown columns.
"""
import csv
import io
import logging
import re
from dataclasses import dataclass, field
from typing import Optional, get_args, get_origin

import pandas as pd
from pydantic import BaseModel, ValidationError

from app.api import schemas as sc

log = logging.getLogger(__name__)

MAX_BYTES = 10 * 1024 * 1024
MAX_ROWS = 50_000
MAX_REPORTED_ERRORS = 200

CREATE_MODELS = {"suppliers": sc.SupplierCreate, "products": sc.ProductCreate, "orders": sc.OrderCreate,
                 "shipments": sc.ShipmentCreate, "inventory": sc.InventoryCreate}
ID_COLUMNS = {"suppliers": "supplier_id", "products": "product_id", "orders": "po_id", "shipments": "shipment_id",
              "inventory": "inventory_id"}
IGNORED_COLUMNS = {"delay_days", "transit_days", "is_outlier", "created_at"}   # derived / internal, never imported
ENTITIES = tuple(CREATE_MODELS)


class CsvError(ValueError):
    """The file as a whole cannot be imported (empty, too large, wrong header, ...)."""


@dataclass
class ParsedRow:
    row: int                      # spreadsheet row number (header = 1)
    data: dict                    # validated values, ready for the model
    id: Optional[int] = None      # explicit id from the file, if any


@dataclass
class ParsedCsv:
    entity: str
    total_rows: int
    rows: list = field(default_factory=list)          # ParsedRow, valid only
    errors: list = field(default_factory=list)        # sc.ImportIssue
    warnings: list = field(default_factory=list)


# ------------------------------------------------------------------ natural keys (duplicate detection)
def _s(v) -> str:
    return str(v).strip().lower()


NATURAL_KEYS = {
    "suppliers": lambda d: (_s(d["supplier_name"]),),
    "products": lambda d: (_s(d["product_name"]), _s(d["category"])),
    "orders": lambda d: (int(d["supplier_id"]), int(d["product_id"]), d["order_date"], d["expected_delivery"], int(d["quantity"])),
    "shipments": lambda d: (int(d["po_id"]),),
    "inventory": lambda d: (int(d["product_id"]), int(d["warehouse_id"]), d["date"]),
}
NATURAL_LABELS = {"suppliers": "a supplier with this name", "products": "a product with this name and category",
                  "orders": "an identical order (same supplier, product, dates and quantity)",
                  "shipments": "a shipment for this purchase order",
                  "inventory": "an inventory record for this product, warehouse and date"}


def natural_key(entity: str, data: dict) -> tuple:
    return NATURAL_KEYS[entity](data)


# ------------------------------------------------------------------ file parsing
def _decode(content: bytes) -> str:
    for enc in ("utf-8-sig", "cp1252"):
        try:
            return content.decode(enc)
        except UnicodeDecodeError:
            continue
    raise CsvError("The file is not readable text (expected UTF-8 or Windows-1252 CSV).")


def _norm(col: str) -> str:
    return re.sub(r"\s+", "_", str(col).strip().lower())


def parse_csv(content: bytes) -> pd.DataFrame:
    """Bytes -> DataFrame of stripped text cells with normalised column names and a `_line` column (spreadsheet row number).

    Parsed with the csv module so a row with MORE values than the header is reported instead of silently shifting columns."""
    if not content or not content.strip():
        raise CsvError("The file is empty.")
    if len(content) > MAX_BYTES:
        raise CsvError(f"The file is larger than {MAX_BYTES // (1024 * 1024)} MB.")
    text = _decode(content).lstrip("\r\n")
    first = text.split("\n", 1)[0]
    sep = ";" if first.count(";") > first.count(",") else ","
    reader = csv.reader(io.StringIO(text), delimiter=sep)
    try:
        header_raw = next(reader)
    except (StopIteration, csv.Error) as e:
        raise CsvError("The file has no header row.") from e
    header = [_norm(c) for c in header_raw]
    if any(c == "" for c in header):
        raise CsvError("The header row has an empty column name; check for stray separators.")
    if any(c.startswith("_") for c in header):
        raise CsvError("Column names must not start with an underscore.")
    dup = sorted({c for c in header if header.count(c) > 1})
    if dup:
        raise CsvError(f"Duplicate column names: {', '.join(dup)}.")
    width, records, prev = len(header), [], reader.line_num
    try:
        for raw in reader:
            line = prev + 1                                    # first physical line of this record
            prev = reader.line_num
            cells = [c.strip() for c in raw]
            if not any(cells):
                continue                                       # blank row
            if len(cells) > width:
                if any(cells[width:]):
                    raise CsvError(f"Row {line} has {len(cells)} values but the header has {width} columns.")
                cells = cells[:width]
            cells += [""] * (width - len(cells))
            records.append([line, *cells])
            if len(records) > MAX_ROWS:
                raise CsvError(f"The file has more than {MAX_ROWS:,} rows; the limit is {MAX_ROWS:,} per upload.")
    except csv.Error as e:
        raise CsvError(f"The file is not a valid CSV: {e}") from e
    if not records:
        raise CsvError("The file has a header but no data rows.")
    return pd.DataFrame(records, columns=["_line", *header])


# ------------------------------------------------------------------ row validation
def _field_kinds(model: type[BaseModel]) -> tuple[set, set]:
    ints, dates = set(), set()
    for name, f in model.model_fields.items():
        ann = f.annotation
        if get_origin(ann) is not None:
            args = [a for a in get_args(ann) if a is not type(None)]
            ann = args[0] if args else ann
        if ann is int:
            ints.add(name)
        elif getattr(ann, "__name__", "") == "date":
            dates.add(name)
    return ints, dates


_INT_FLOAT = re.compile(r"^[+-]?\d+\.0+$")
_MIDNIGHT = re.compile(r"^(\d{4}-\d{2}-\d{2})[ T]00:00:00(?:\.0+)?$")


def _clean(value: str, name: str, ints: set, dates: set) -> str:
    if name in ints and _INT_FLOAT.match(value):          # Excel writes 12 as 12.0 in some exports
        return value.split(".")[0]
    if name in dates:
        m = _MIDNIGHT.match(value)
        if m:
            return m.group(1)
    return value


def _message(err: dict) -> str:
    msg = err["msg"]
    if msg.startswith("Value error, "):
        msg = msg[len("Value error, "):]
    inp = err.get("input")
    if err["type"] not in ("missing", "value_error") and inp not in (None, "") and not isinstance(inp, dict):
        msg += f" (got '{str(inp)[:40]}')"
    if "date" in err["type"] or "datetime" in err["type"]:
        msg += " - use YYYY-MM-DD"
    return msg


def issue(row, field, message) -> sc.ImportIssue:
    return sc.ImportIssue(row=row, field=field, message=message)


def validate_rows(entity: str, df: pd.DataFrame) -> ParsedCsv:
    """Validate every row of a parsed file for `entity`. Raises CsvError when required columns are missing."""
    if entity not in CREATE_MODELS:
        raise CsvError(f"Unknown entity '{entity}'. Choose one of: {', '.join(ENTITIES)}.")
    model, id_col = CREATE_MODELS[entity], ID_COLUMNS[entity]
    fields = set(model.model_fields)
    required = {n for n, f in model.model_fields.items() if f.is_required()}
    cols = [c for c in df.columns if c != "_line"]
    missing = sorted(required - set(cols))
    if missing:
        raise CsvError(f"Missing required column(s): {', '.join(missing)}. Expected columns: "
                       f"{', '.join(template_columns(entity))}.")
    out = ParsedCsv(entity=entity, total_rows=len(df))
    ignored = sorted(c for c in cols if c in IGNORED_COLUMNS and c not in fields)
    unknown = sorted(c for c in cols if c not in fields and c != id_col and c not in IGNORED_COLUMNS)
    if ignored:
        out.warnings.append(f"Ignored derived/internal column(s): {', '.join(ignored)}.")
    if unknown:
        out.warnings.append(f"Ignored unknown column(s): {', '.join(unknown)}.")
    ints, dates = _field_kinds(model)
    seen_keys: dict = {}
    seen_ids: dict = {}
    for rec in df.to_dict("records"):
        line = int(rec["_line"])                         # spreadsheet row number (header = row 1)
        raw = {c: _clean(rec[c], c, ints, dates) for c in cols if c in fields and rec[c] != ""}
        try:
            data = model.model_validate(raw).model_dump()
        except ValidationError as e:
            for err in e.errors():
                out.errors.append(issue(line, ".".join(str(x) for x in err["loc"]) or None, _message(err)))
            continue
        row_id = None
        if id_col in cols and rec[id_col] != "":
            txt = _clean(rec[id_col], id_col, {id_col}, set())
            if not re.fullmatch(r"[1-9]\d{0,17}", txt):
                out.errors.append(issue(line, id_col, f"{id_col} must be a positive whole number (got '{rec[id_col][:40]}')"))
                continue
            row_id = int(txt)
            if row_id in seen_ids:
                out.errors.append(issue(line, id_col, f"{id_col} {row_id} is repeated (first seen in row {seen_ids[row_id]})"))
                continue
        key = natural_key(entity, data)
        if key in seen_keys:
            out.errors.append(issue(line, None, f"Duplicate of row {seen_keys[key]} in this file: {NATURAL_LABELS[entity]}"))
            continue
        seen_keys[key] = line
        if row_id is not None:
            seen_ids[row_id] = line
        out.rows.append(ParsedRow(row=line, data=data, id=row_id))
    return out


def template_columns(entity: str) -> list[str]:
    """Header for an upload template: optional id column first, then the model's fields."""
    if entity not in CREATE_MODELS:
        raise CsvError(f"Unknown entity '{entity}'.")
    return [ID_COLUMNS[entity], *CREATE_MODELS[entity].model_fields]


def template_csv(entity: str) -> str:
    """Header-only template (no sample rows: nothing is invented)."""
    return ",".join(template_columns(entity)) + "\n"


def cap_errors(issues: list) -> list:
    return issues[:MAX_REPORTED_ERRORS]
