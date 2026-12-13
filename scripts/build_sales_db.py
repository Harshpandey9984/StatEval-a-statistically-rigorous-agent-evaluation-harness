"""Deterministically generate the StatEval sample sales SQLite database.

Usage:
    python scripts/build_sales_db.py [--out suites/data_analysis/dbs/sales_v1.sqlite]
"""

from __future__ import annotations

import argparse
import hashlib
import sqlite3
from datetime import date, timedelta
from pathlib import Path

import numpy as np

DEFAULT_OUT = Path("suites/data_analysis/dbs/sales_v1.sqlite")
SEED = 20260101

REGIONS = [
    (1, "West", "USA", "Elena Vance", 2_500_000.0),
    (2, "East", "USA", "Marcus Sterling", 2_800_000.0),
    (3, "North", "Canada", "Priya Nair", 1_600_000.0),
    (4, "South", "USA", "Carlos Mendez", 1_900_000.0),
    (5, "Central", "USA", "Hannah Brooks", 1_400_000.0),
]

SEGMENTS = ["Enterprise", "Mid-Market", "SMB"]
SEGMENT_WEIGHTS = [0.22, 0.38, 0.40]

PRODUCT_DEFS = [
    # (product_id, sku, name, category, unit_cost, list_price, launch_date)
    (1, "ANL-101", "PulseMetrics Core", "Analytics", 120.0, 450.0, "2023-01-15"),
    (2, "ANL-102", "PulseMetrics Enterprise", "Analytics", 380.0, 1400.0, "2023-03-01"),
    (3, "ANL-103", "StreamSight BI", "Analytics", 210.0, 780.0, "2023-06-10"),
    (4, "ANL-104", "CohortLab Pro", "Analytics", 160.0, 590.0, "2024-01-10"),
    (5, "ANL-105", "ForecastIQ Addon", "Analytics", 95.0, 350.0, "2024-04-01"),
    (6, "ANL-106", "QueryVault Lake", "Analytics", 440.0, 1650.0, "2024-07-15"),
    (7, "SEC-201", "ShieldGate IAM", "Security", 190.0, 720.0, "2023-02-01"),
    (8, "SEC-202", "ZeroTrust Proxy", "Security", 310.0, 1150.0, "2023-05-20"),
    (9, "SEC-203", "AuditTrail SIEM", "Security", 520.0, 1900.0, "2023-09-01"),
    (10, "SEC-204", "KeyVault KMS", "Security", 140.0, 520.0, "2024-02-15"),
    (11, "SEC-205", "RedTeam Scanner", "Security", 260.0, 960.0, "2024-06-01"),
    (12, "SEC-206", "ComplianceGuard", "Security", 350.0, 1280.0, "2024-09-10"),
    (13, "INF-301", "EdgeNode Mesh", "Infrastructure", 280.0, 980.0, "2023-01-20"),
    (14, "INF-302", "VectorStore Cluster", "Infrastructure", 490.0, 1800.0, "2023-07-01"),
    (15, "INF-303", "GPU Queue Scheduler", "Infrastructure", 610.0, 2250.0, "2023-11-15"),
    (16, "INF-304", "CacheGrid Redis", "Infrastructure", 110.0, 420.0, "2024-03-01"),
    (17, "INF-305", "ObservaTrace APM", "Infrastructure", 230.0, 860.0, "2024-05-15"),
    (18, "INF-306", "FailoverRouter HA", "Infrastructure", 175.0, 640.0, "2024-08-20"),
    (19, "SUP-401", "Silver Care Pack", "Support", 60.0, 250.0, "2023-01-01"),
    (20, "SUP-402", "Gold SLA 24x7", "Support", 180.0, 750.0, "2023-01-01"),
    (21, "SUP-403", "Platinum TAM", "Support", 420.0, 1600.0, "2023-04-01"),
    (22, "SUP-404", "Onboarding Sprint", "Support", 150.0, 600.0, "2024-01-05"),
    (23, "SUP-405", "Migration Concierge", "Support", 300.0, 1200.0, "2024-05-01"),
    (24, "SUP-406", "Compliance Review", "Support", 220.0, 880.0, "2024-10-01"),
]

FIRST_NAMES = [
    "Apex",
    "Beacon",
    "Cascade",
    "Delta",
    "Evergreen",
    "Frontier",
    "Granite",
    "Harbor",
    "Ironclad",
    "Juniper",
    "Keystone",
    "Lumen",
    "Meridian",
    "Northstar",
    "Oakridge",
    "Pinnacle",
    "Quantum",
    "Redwood",
    "Summit",
    "Vertex",
]

LAST_WORDS = [
    "Systems",
    "Labs",
    "Analytics",
    "Health",
    "Logistics",
    "Retail",
    "Finance",
    "Bio",
    "Cloud",
    "Dynamics",
]


def build_database(out_path: Path, seed: int = SEED) -> str:
    """Create the deterministic SQLite database and return its SHA-256 hex digest."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()

    rng = np.random.default_rng(seed)
    conn = sqlite3.connect(out_path)
    cur = conn.cursor()

    cur.executescript(
        """
        PRAGMA foreign_keys = ON;

        CREATE TABLE regions (
            region_id INTEGER PRIMARY KEY,
            region_name TEXT NOT NULL UNIQUE,
            country TEXT NOT NULL,
            manager_name TEXT NOT NULL,
            target_annual_usd REAL NOT NULL
        );

        CREATE TABLE customers (
            customer_id INTEGER PRIMARY KEY,
            customer_name TEXT NOT NULL,
            segment TEXT NOT NULL CHECK (segment IN ('Enterprise', 'Mid-Market', 'SMB')),
            region_id INTEGER NOT NULL REFERENCES regions(region_id),
            signup_date TEXT NOT NULL,
            is_active INTEGER NOT NULL CHECK (is_active IN (0, 1))
        );

        CREATE TABLE products (
            product_id INTEGER PRIMARY KEY,
            sku TEXT NOT NULL UNIQUE,
            product_name TEXT NOT NULL,
            category TEXT NOT NULL CHECK (category IN ('Analytics', 'Security', 'Infrastructure', 'Support')),
            unit_cost REAL NOT NULL,
            list_price REAL NOT NULL,
            launch_date TEXT NOT NULL
        );

        CREATE TABLE orders (
            order_id INTEGER PRIMARY KEY,
            customer_id INTEGER NOT NULL REFERENCES customers(customer_id),
            product_id INTEGER NOT NULL REFERENCES products(product_id),
            order_date TEXT NOT NULL,
            quantity INTEGER NOT NULL CHECK (quantity > 0),
            unit_price REAL NOT NULL,
            discount_pct REAL NOT NULL CHECK (discount_pct >= 0.0 AND discount_pct <= 0.5),
            gross_amount REAL NOT NULL,
            net_amount REAL NOT NULL,
            status TEXT NOT NULL CHECK (status IN ('completed', 'pending', 'cancelled', 'returned')),
            sales_channel TEXT NOT NULL CHECK (sales_channel IN ('direct', 'partner', 'self_serve'))
        );

        CREATE INDEX idx_orders_date ON orders(order_date);
        CREATE INDEX idx_orders_status ON orders(status);
        CREATE INDEX idx_orders_customer ON orders(customer_id);
        CREATE INDEX idx_orders_product ON orders(product_id);
        """
    )

    cur.executemany(
        "INSERT INTO regions (region_id, region_name, country, manager_name, target_annual_usd) VALUES (?, ?, ?, ?, ?)",
        REGIONS,
    )

    # 200 deterministic customers
    customers = []
    start_signup = date(2022, 1, 1)
    for cid in range(1, 201):
        fname = FIRST_NAMES[(cid - 1) % len(FIRST_NAMES)]
        lname = LAST_WORDS[((cid - 1) // len(FIRST_NAMES)) % len(LAST_WORDS)]
        cname = f"{fname} {lname} #{cid:03d}"
        segment = str(rng.choice(SEGMENTS, p=SEGMENT_WEIGHTS))
        region_id = int(rng.choice([1, 2, 3, 4, 5], p=[0.24, 0.26, 0.16, 0.20, 0.14]))
        sdate = (start_signup + timedelta(days=int(rng.integers(0, 1000)))).isoformat()
        is_active = int(rng.random() > 0.08)
        customers.append((cid, cname, segment, region_id, sdate, is_active))

    cur.executemany(
        "INSERT INTO customers (customer_id, customer_name, segment, region_id, signup_date, is_active) VALUES (?, ?, ?, ?, ?, ?)",
        customers,
    )

    cur.executemany(
        "INSERT INTO products (product_id, sku, product_name, category, unit_cost, list_price, launch_date) VALUES (?, ?, ?, ?, ?, ?, ?)",
        PRODUCT_DEFS,
    )

    # 3,200 deterministic orders across 2024-01-01 to 2025-12-31 with mild positive quarterly trend
    orders = []
    start_order = date(2024, 1, 1)
    total_days = (date(2025, 12, 31) - start_order).days + 1
    statuses = ["completed", "pending", "cancelled", "returned"]
    status_probs = [0.80, 0.07, 0.08, 0.05]
    channels = ["direct", "partner", "self_serve"]

    # Pre-index product prices & segment channel tendencies
    prod_prices = {p[0]: p[5] for p in PRODUCT_DEFS}
    cust_segments = {c[0]: c[2] for c in customers}

    for oid in range(1, 3201):
        cid = int(rng.integers(1, 201))
        pid = int(rng.integers(1, 25))
        # Slight upward temporal weighting toward 2025
        u = float(rng.random())
        day_offset = int((u**0.88) * (total_days - 1))
        odate = (start_order + timedelta(days=day_offset)).isoformat()

        seg = cust_segments[cid]
        if seg == "Enterprise":
            qty = int(rng.integers(2, 16))
            disc = float(rng.choice([0.0, 0.05, 0.10, 0.15, 0.20], p=[0.2, 0.25, 0.25, 0.2, 0.1]))
            ch_probs = [0.65, 0.25, 0.10]
        elif seg == "Mid-Market":
            qty = int(rng.integers(1, 9))
            disc = float(rng.choice([0.0, 0.05, 0.10, 0.15], p=[0.35, 0.30, 0.25, 0.10]))
            ch_probs = [0.35, 0.35, 0.30]
        else:
            qty = int(rng.integers(1, 5))
            disc = float(rng.choice([0.0, 0.05, 0.10], p=[0.60, 0.25, 0.15]))
            ch_probs = [0.10, 0.20, 0.70]

        list_p = prod_prices[pid]
        # Occasional slight contract price adjustment (+/- 4%)
        unit_p = round(list_p * float(rng.choice([0.96, 1.0, 1.0, 1.0, 1.04])), 2)
        gross = round(qty * unit_p, 2)
        net = round(gross * (1.0 - disc), 2)
        status = str(rng.choice(statuses, p=status_probs))
        channel = str(rng.choice(channels, p=ch_probs))

        orders.append((oid, cid, pid, odate, qty, unit_p, disc, gross, net, status, channel))

    cur.executemany(
        """
        INSERT INTO orders (
            order_id, customer_id, product_id, order_date, quantity,
            unit_price, discount_pct, gross_amount, net_amount, status, sales_channel
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        orders,
    )

    conn.commit()
    conn.close()

    return hashlib.sha256(out_path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Build sales_v1.sqlite deterministically.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    digest = build_database(args.out, seed=args.seed)
    print(f"Built {args.out} (sha256={digest})")


if __name__ == "__main__":
    main()
