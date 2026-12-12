"""Calls the two API endpoints (and /health) and prints the responses.

Usage:  python app/test_api.py [base_url]      (default http://localhost:5000)
"""
import json
import sys

import requests

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:5000"

camry = {"Make": "Toyota", "Type": "Camry", "Year": 2018, "Origin": "Saudi", "Color": "White",
         "Options": "Semi Full", "Engine_Size": 2.5, "Fuel_Type": "Gas", "Gear_Type": "Automatic",
         "Mileage": 90000, "Region": "Riyadh"}
land_cruiser = {"Make": "Toyota", "Type": "Land Cruiser", "Year": 2020, "Origin": "Gulf Arabic", "Color": "Black",
                "Options": "Full", "Engine_Size": 5.7, "Fuel_Type": "Gas", "Gear_Type": "Automatic",
                "Mileage": 40000, "Region": "Jeddah"}
accent = {"Make": "Hyundai", "Type": "Accent", "Year": 2014, "Origin": "Saudi", "Color": "Silver",
          "Options": "Standard", "Engine_Size": 1.6, "Fuel_Type": "Gas", "Gear_Type": "Manual",
          "Mileage": 210000, "Region": "Dammam"}


def call(method, path, body=None):
    r = requests.request(method, BASE + path, json=body, timeout=30)
    print(f"\n{method} {path} -> HTTP {r.status_code}")
    if body is not None:
        print("request :", json.dumps(body, ensure_ascii=False)[:300])
    print("response:", json.dumps(r.json(), indent=2, ensure_ascii=False))
    return r


call("GET", "/health")
# Regression endpoint: single object, then a batch
call("POST", "/predict/price", camry)
call("POST", "/predict/price", [land_cruiser, accent])
# Classification endpoint (Gear_Type): price, negotiable flag and Options are inputs here, Gear_Type is not
def no_gear(d):
    return {k: v for k, v in d.items() if k != "Gear_Type"}
call("POST", "/predict/class", {**no_gear(land_cruiser), "Price": 285000, "Negotiable": False})
call("POST", "/predict/class", [{**no_gear(accent), "Price": 18000, "Negotiable": False},
                                {"Make": "Toyota", "Type": "Hilux", "Year": 2012, "Origin": "Saudi", "Options": "Standard",
                                 "Engine_Size": 2.7, "Mileage": 300000, "Region": "Qassim", "Negotiable": True}])
# Error handling: a required field is missing -> 400
call("POST", "/predict/price", {"Make": "Toyota"})
