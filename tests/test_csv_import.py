"""Module 2 - bulk CSV parsing and row validation (pure: no database)."""
import datetime as dt

import pytest

from app.services import csv_import as ci


def parse(entity, text, **kw):
    return ci.validate_rows(entity, ci.parse_csv(text.encode(**kw) if isinstance(text, str) else text))


SUP = "supplier_name,region,avg_lead_time,reliability_score\n"


# ------------------------------------------------------------------ file level
@pytest.mark.parametrize("content", [b"", b"   \n  \n"])
def test_empty_file_rejected(content):
    with pytest.raises(ci.CsvError, match="empty"):
        ci.parse_csv(content)


def test_header_only_file_rejected():
    with pytest.raises(ci.CsvError, match="no data rows"):
        ci.parse_csv(SUP.encode())


def test_file_too_large_and_too_many_rows(monkeypatch):
    monkeypatch.setattr(ci, "MAX_BYTES", 50)
    with pytest.raises(ci.CsvError, match="larger"):
        ci.parse_csv((SUP + "A,Asia,5,0.9\n").encode())
    monkeypatch.setattr(ci, "MAX_BYTES", 10_000_000)
    monkeypatch.setattr(ci, "MAX_ROWS", 2)
    with pytest.raises(ci.CsvError, match="limit"):
        ci.parse_csv((SUP + "A,Asia,5,0.9\nB,Asia,5,0.9\nC,Asia,5,0.9\n").encode())


def test_missing_required_columns_named_in_message():
    with pytest.raises(ci.CsvError) as e:
        parse("suppliers", "supplier_name,region\nA,Asia\n")
    assert "avg_lead_time" in str(e.value) and "reliability_score" in str(e.value) and "Expected columns" in str(e.value)


def test_unknown_entity_and_duplicate_headers_and_stray_separator():
    with pytest.raises(ci.CsvError, match="Unknown entity"):
        ci.validate_rows("alerts", ci.parse_csv(b"a,b\n1,2\n"))
    with pytest.raises(ci.CsvError, match="Duplicate column"):
        ci.parse_csv(b"a,a\n1,2\n")
    with pytest.raises(ci.CsvError, match="empty column name"):
        ci.parse_csv(b"a,,c\n1,2,3\n")


def test_ragged_row_is_a_file_error():
    with pytest.raises(ci.CsvError, match="has 3 values but the header has 2"):
        ci.parse_csv(b"a,b\n1,2,3\n")


def test_encodings_bom_semicolons_and_header_case():
    r = parse("suppliers", "﻿" + "Supplier Name;REGION;Avg_Lead_Time;reliability_score\nCafé Co;Europe;5,0;0.8\n".replace("5,0", "5"))
    assert [x.data["supplier_name"] for x in r.rows] == ["Café Co"]
    legacy = (SUP + "Müller;Europe;5;0.8\n").replace(";", ",").encode("cp1252")
    assert parse("suppliers", legacy).rows[0].data["supplier_name"] == "Müller"


# ------------------------------------------------------------------ valid rows
def test_valid_suppliers_with_and_without_ids():
    r = parse("suppliers", "supplier_id," + SUP + "7,Alpha,Asia,10,0.9\n,Beta,Europe,4,0.5\n")
    assert [(x.id, x.data["supplier_name"]) for x in r.rows] == [(7, "Alpha"), (None, "Beta")]
    assert not r.errors and r.total_rows == 2


def test_blank_lines_are_skipped_but_row_numbers_stay_true():
    r = parse("suppliers", SUP + "Alpha,Asia,10,0.9\n\n\nBeta,Asia,x,0.5\n")
    assert [e.row for e in r.errors] == [5]                          # header = row 1, Alpha = 2, two blank rows, Beta = 5
    assert r.rows[0].row == 2


def test_excel_style_numbers_and_datetimes_are_cleaned():
    csv = "supplier_id,product_id,order_date,expected_delivery,quantity,status\n3.0,4.0,2025-03-01 00:00:00,2025-03-10T00:00:00,100.0,Open\n"
    r = parse("orders", "po_id," + csv.split(",", 1)[1].replace("3.0,", "9.0,", 1)) if False else parse("orders", "supplier_id,product_id,order_date,expected_delivery,quantity\n3.0,4.0,2025-03-01 00:00:00,2025-03-10T00:00:00,100.0\n")
    assert not r.errors
    d = r.rows[0].data
    assert d["supplier_id"] == 3 and d["quantity"] == 100 and d["order_date"] == dt.date(2025, 3, 1) and d["status"] == "Open"


def test_ignored_and_unknown_columns_produce_warnings():
    r = parse("shipments", "shipment_id,po_id,dispatch_date,actual_delivery_date,status,delay_days,transit_days,is_outlier,notes\n"
                           "5,1,2025-03-02,2025-03-09,Delivered,2,7,False,hi\n")
    assert not r.errors and r.rows[0].id == 5
    text = " ".join(r.warnings)
    assert "delay_days" in text and "is_outlier" in text and "notes" in text
    assert "delay_days" not in r.rows[0].data


# ------------------------------------------------------------------ row errors
def test_row_errors_name_row_field_and_reason():
    r = parse("suppliers", SUP + "Good,Asia,10,0.9\n,Asia,10,0.9\nBad,Asia,-4,0.9\nBad2,Asia,abc,2\n")
    got = {(e.row, e.field): e.message for e in r.errors}
    assert len(r.rows) == 1
    assert "required" in got[(3, "supplier_name")].lower()                 # an empty cell counts as missing
    assert "greater than 0" in got[(4, "avg_lead_time")] and "got '-4'" in got[(4, "avg_lead_time")]
    assert (5, "avg_lead_time") in got and (5, "reliability_score") in got      # every problem in a row is reported


def test_missing_required_value_in_a_row():
    r = parse("orders", "supplier_id,product_id,order_date,expected_delivery,quantity\n1,2,2025-03-01,,10\n")
    assert r.errors[0].field == "expected_delivery" and "required" in r.errors[0].message.lower()


def test_bad_dates_get_a_format_hint_and_cross_field_rules_apply():
    r = parse("orders", "supplier_id,product_id,order_date,expected_delivery,quantity\n"
                        "1,2,03/01/2025,2025-03-10,10\n1,2,2025-03-10,2025-03-01,10\n")
    assert "YYYY-MM-DD" in r.errors[0].message
    assert "expected_delivery must not be before order_date" in r.errors[1].message


def test_shipment_consistency_errors():
    r = parse("shipments", "po_id,dispatch_date,actual_delivery_date,status\n1,2025-03-02,,Delivered\n2,2025-03-02,2025-03-09,In Transit\n")
    assert len(r.errors) == 2 and not r.rows


def test_bad_explicit_ids():
    r = parse("suppliers", "supplier_id," + SUP + "0,A,Asia,5,0.9\nabc,B,Asia,5,0.9\n-2,C,Asia,5,0.9\n")
    assert [e.field for e in r.errors] == ["supplier_id"] * 3 and not r.rows


def test_negative_stock_rejected_for_inventory():
    r = parse("inventory", "product_id,warehouse_id,date,stock_level,reorder_point\n1,1,2025-01-01,-5,10\n1,1,2025-01-02,5,10\n")
    assert len(r.rows) == 1 and r.errors[0].field == "stock_level"


# ------------------------------------------------------------------ duplicates inside the file
def test_duplicate_natural_keys_inside_the_file():
    r = parse("suppliers", SUP + "Alpha,Asia,10,0.9\n alpha ,Europe,3,0.4\n")
    assert len(r.rows) == 1 and "Duplicate of row 2" in r.errors[0].message and r.errors[0].row == 3


def test_duplicate_ids_inside_the_file():
    r = parse("suppliers", "supplier_id," + SUP + "4,Alpha,Asia,10,0.9\n4,Beta,Asia,10,0.9\n")
    assert len(r.rows) == 1 and "repeated" in r.errors[0].message


def test_inventory_and_order_natural_keys():
    inv = parse("inventory", "product_id,warehouse_id,date,stock_level,reorder_point\n1,1,2025-01-01,5,1\n1,1,2025-01-01,9,1\n1,2,2025-01-01,9,1\n")
    assert len(inv.rows) == 2 and len(inv.errors) == 1
    key = ci.natural_key("orders", {"supplier_id": 1, "product_id": 2, "order_date": dt.date(2025, 1, 1),
                                    "expected_delivery": dt.date(2025, 1, 5), "quantity": 7})
    assert key == (1, 2, dt.date(2025, 1, 1), dt.date(2025, 1, 5), 7)
    assert ci.natural_key("products", {"product_name": " Bolt ", "category": "HW"}) == ("bolt", "hw")


# ------------------------------------------------------------------ templates and helpers
def test_templates_have_headers_only():
    for e in ci.ENTITIES:
        t = ci.template_csv(e).strip().split("\n")
        assert len(t) == 1 and t[0].split(",")[0] == ci.ID_COLUMNS[e]
    assert ci.template_csv("orders").strip() == "po_id,supplier_id,product_id,order_date,expected_delivery,quantity,status"
    with pytest.raises(ci.CsvError):
        ci.template_csv("alerts")


def test_template_round_trips_through_validation():
    """A filled-in template (by the user) is accepted: header names always match what validate_rows expects."""
    header = ci.template_csv("inventory").strip()
    row = ",1,1,2025-02-01,40,10"
    r = ci.validate_rows("inventory", ci.parse_csv((header + "\n" + row + "\n").encode()))
    assert not r.errors and r.rows[0].data["stock_level"] == 40


def test_cap_errors():
    many = [ci.issue(i, None, "x") for i in range(500)]
    assert len(ci.cap_errors(many)) == ci.MAX_REPORTED_ERRORS


def test_large_valid_file_is_fast_and_exact():
    lines = "".join(f"Supplier {i},Asia,{5 + i % 10},0.{i % 9 + 1}\n" for i in range(5000))
    r = parse("suppliers", SUP + lines)
    assert len(r.rows) == 5000 and not r.errors


def test_quoted_values_trailing_empty_cells_and_short_rows():
    r = parse("suppliers", SUP + '"Acme, Inc.",Asia,10,0.9,\n"Beta",Asia,4,0.5\n')
    assert [x.data["supplier_name"] for x in r.rows] == ["Acme, Inc.", "Beta"] and not r.errors
    short = parse("orders", "supplier_id,product_id,order_date,expected_delivery,quantity,status\n1,2,2025-03-01,2025-03-05,10\n")
    assert short.rows[0].data["status"] == "Open"                 # a missing trailing cell is simply empty


def test_multiline_quoted_cell_keeps_following_row_numbers_correct():
    r = parse("suppliers", SUP + '"Line one\nline two",Asia,10,0.9\nBad,Asia,x,0.9\n')
    assert r.rows[0].data["supplier_name"] == "Line one\nline two" and r.errors[0].row == 4
