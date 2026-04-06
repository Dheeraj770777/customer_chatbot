from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass, field
from threading import Lock
from typing import Any

import duckdb
import pandas as pd
import requests
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer

from app.core.config import Settings
from app.services.document_store import DocumentStore


EMPTY_DATA_MESSAGE = (
    "I could not find any knowledge in data.txt yet. "
    "Please add your customer support content to data.txt and restart the app."
)


@dataclass
class RAGEngine:
    settings: Settings
    store: DocumentStore
    _chunks: list[str] = field(default_factory=list, init=False)
    _records: list[dict[str, str]] = field(default_factory=list, init=False)
    _df: pd.DataFrame | None = field(default=None, init=False)
    _vectorizer: TfidfVectorizer | None = field(default=None, init=False)
    _chunk_matrix: Any = field(default=None, init=False)
    _lock: Lock = field(default_factory=Lock, init=False)

    def initialize(self) -> None:
        with self._lock:
            raw_text = self.store.load_text()
            self._chunks = self.store.load_chunks()
            self._records = self._parse_records(raw_text)
            self._df = self._build_dataframe(self._records)
            if not self._chunks:
                self._chunk_matrix = None
                self._vectorizer = None
                return

            self._vectorizer = TfidfVectorizer(ngram_range=(1, 2))
            self._chunk_matrix = self._vectorizer.fit_transform(self._chunks)

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    @property
    def data_loaded(self) -> bool:
        return self.chunk_count > 0 and self._chunk_matrix is not None

    def refresh_knowledge(self) -> None:
        self.initialize()

    def _ensure_models(self) -> None:
        if self._vectorizer is None or self._chunk_matrix is None:
            self.initialize()

    def _parse_records(self, raw_text: str) -> list[dict[str, str]]:
        if not raw_text.strip():
            return []

        reader = csv.DictReader(io.StringIO(raw_text))
        records: list[dict[str, str]] = []
        for row in reader:
            normalized = {str(k).strip().lower(): str(v).strip() for k, v in row.items() if k is not None}
            if normalized:
                records.append(normalized)
        return records

    def _build_dataframe(self, records: list[dict[str, str]]) -> pd.DataFrame:
        if not records:
            return pd.DataFrame()

        df = pd.DataFrame(records).copy()
        if "amount" in df.columns:
            df["amount"] = pd.to_numeric(df["amount"], errors="coerce").fillna(0.0)
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"], errors="coerce")

        if "date" in df.columns:
            df["year_month"] = df["date"].dt.strftime("%Y-%m")
        else:
            df["year_month"] = ""
        return df

    def _looks_analytical_query(self, question: str) -> bool:
        text = question.lower()
        keywords = [
            "total",
            "sum",
            "count",
            "average",
            "avg",
            "highest",
            "lowest",
            "maximum",
            "minimum",
            "top",
            "least",
            "most",
            "net",
            "segment",
            "distribution",
            "each",
            "per",
            "both",
            "between",
            "group",
            "spend",
            "refund",
            "purchase",
        ]
        return any(word in text for word in keywords)

    def _sanitize_sql_candidate(self, text: str) -> str:
        sql = text.strip()
        if "```" in sql:
            blocks = re.findall(r"```(?:sql)?\s*(.*?)```", sql, flags=re.IGNORECASE | re.DOTALL)
            if blocks:
                sql = blocks[0].strip()

        sql = sql.strip().rstrip(";")
        return sql

    def _is_safe_sql(self, sql: str) -> bool:
        lowered = sql.lower().strip()
        if not lowered:
            return False
        if not (lowered.startswith("select") or lowered.startswith("with")):
            return False

        blocked = [
            "insert ",
            "update ",
            "delete ",
            "drop ",
            "alter ",
            "truncate ",
            "create ",
            "attach ",
            "detach ",
            "copy ",
            "call ",
            "pragma ",
        ]
        return not any(token in lowered for token in blocked)

    def _generate_sql_with_google(self, question: str, previous_error: str | None = None) -> str:
        api_key = self.settings.google_api_key.strip()
        if not api_key:
            return ""

        correction = ""
        if previous_error:
            correction = f"\nPrevious SQL error: {previous_error}\nReturn a corrected SQL query.\n"

        prompt = (
            "You are a senior data analyst. Generate one DuckDB SQL query only, no explanation.\n"
            "Table name: transactions\n"
            "Available columns:\n"
            "- customer_id (TEXT)\n"
            "- transaction_id (TEXT)\n"
            "- date (TIMESTAMP)\n"
            "- amount (DOUBLE)\n"
            "- transaction_type (TEXT)\n"
            "- location (TEXT)\n"
            "- year_month (TEXT, YYYY-MM)\n"
            "Rules:\n"
            "- Use only SELECT/CTE query.\n"
            "- For net spend use Purchase minus Refund.\n"
            "- Respect question filters like first N customers, specific months, cities, transaction types.\n"
            "- If asked for segments, use NTILE(3) over total spend per customer and map 1=Low,2=Medium,3=High.\n"
            "- Return all requested outputs in query result columns.\n"
            f"Question: {question}\n"
            f"{correction}"
            "Output only SQL."
        )

        url = (
            f"{self.settings.google_api_base}/models/"
            f"{self.settings.google_model}:generateContent?key={api_key}"
        )
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.0,
                "maxOutputTokens": 512,
            },
        }

        response = requests.post(
            url,
            json=payload,
            timeout=self.settings.request_timeout_seconds,
        )
        response.raise_for_status()
        data = response.json()
        candidates = data.get("candidates", [])
        if not candidates:
            return ""

        parts = candidates[0].get("content", {}).get("parts", [])
        text_parts = [part.get("text", "") for part in parts if isinstance(part, dict)]
        return self._sanitize_sql_candidate("\n".join(text_parts))

    def _execute_sql(self, sql: str) -> pd.DataFrame:
        if self._df is None or self._df.empty:
            return pd.DataFrame()

        con = duckdb.connect(database=":memory:")
        try:
            con.register("transactions", self._df)
            result = con.execute(sql).fetchdf()
            return result
        finally:
            con.close()

    def _format_sql_result(self, result: pd.DataFrame) -> str:
        if result.empty:
            return "No matching data found for this question."

        if result.shape == (1, 1):
            value = result.iloc[0, 0]
            if isinstance(value, float) and value.is_integer():
                return str(int(value))
            return str(value)

        clipped = result.head(30).copy()
        for col in clipped.columns:
            if pd.api.types.is_float_dtype(clipped[col]):
                clipped[col] = clipped[col].round(2)

        table = clipped.to_string(index=False)
        suffix = ""
        if len(result) > len(clipped):
            suffix = f"\nShowing first {len(clipped)} rows out of {len(result)}."
        return table + suffix

    def _format_dataframe(self, result: pd.DataFrame, max_rows: int = 30) -> str:
        if result.empty:
            return "No matching data found for this question."

        if result.shape == (1, 1):
            value = result.iloc[0, 0]
            if isinstance(value, float) and value.is_integer():
                return str(int(value))
            return str(value)

        clipped = result.head(max_rows).copy()
        for col in clipped.columns:
            if pd.api.types.is_float_dtype(clipped[col]):
                clipped[col] = clipped[col].round(2)

        table = clipped.to_string(index=False)
        if len(result) > len(clipped):
            table += f"\nShowing first {len(clipped)} rows out of {len(result)}."
        return table

    def _answer_with_sql_analytics(self, question: str) -> str | None:
        if self._df is None or self._df.empty:
            return None

        if not self._looks_analytical_query(question):
            return None

        try:
            sql = self._generate_sql_with_google(question)
            if not sql or not self._is_safe_sql(sql):
                return None

            try:
                result = self._execute_sql(sql)
                return self._format_sql_result(result)
            except Exception as exc:
                corrected = self._generate_sql_with_google(question, previous_error=str(exc))
                if not corrected or not self._is_safe_sql(corrected):
                    return None
                result = self._execute_sql(corrected)
                return self._format_sql_result(result)
        except requests.RequestException:
            return None

    def _answer_with_local_analytics(self, question: str) -> str | None:
        if self._df is None or self._df.empty:
            return None
        if not self._looks_analytical_query(question):
            return None

        lower_q = question.lower()
        df = self._df.copy()

        # Cohort-style question: customers active in at least N different months.
        months_match = re.search(r"at least\s+(\d+)\s+different\s+months", lower_q)
        if months_match and "customer" in lower_q:
            min_months = int(months_match.group(1))
            by_customer = df.groupby("customer_id", dropna=False).agg(
                months_count=("year_month", "nunique"),
                total_amount=("amount", "sum"),
            )
            selected = by_customer[by_customer["months_count"] >= min_months].sort_values("customer_id")

            if selected.empty:
                return f"No customers have transactions in at least {min_months} different months."

            selected = selected.reset_index()
            if "how many" in lower_q or "count" in lower_q:
                count_val = len(selected)
                total_val = selected["total_amount"].sum()
                total_text = int(total_val) if float(total_val).is_integer() else round(float(total_val), 2)
                table = self._format_dataframe(selected[["customer_id", "months_count", "total_amount"]], max_rows=20)
                return (
                    f"{count_val} customers have transactions in at least {min_months} different months. "
                    f"Combined total amount is {total_text}.\n{table}"
                )

            return self._format_dataframe(selected[["customer_id", "months_count", "total_amount"]], max_rows=30)

        if "segment" in lower_q and "spender" in lower_q and "customer" in lower_q:
            customer_totals = df.groupby("customer_id", dropna=False)["amount"].sum().sort_values()
            if customer_totals.empty:
                return "No customer records found for segmentation."

            q1 = float(customer_totals.quantile(1 / 3))
            q2 = float(customer_totals.quantile(2 / 3))

            low_count = int((customer_totals <= q1).sum())
            high_count = int((customer_totals >= q2).sum())
            medium_count = int(len(customer_totals) - low_count - high_count)

            q1_text = int(q1) if q1.is_integer() else round(q1, 2)
            q2_text = int(q2) if q2.is_integer() else round(q2, 2)
            return (
                "Customer segmentation by total spending: "
                f"High={high_count}, Medium={medium_count}, Low={low_count}. "
                f"Cutoffs used: Low <= {q1_text}, High >= {q2_text}. "
                f"Total customers analyzed: {len(customer_totals)}."
            )

        first_customers_match = re.search(r"\bfirst\s+(\d+)\s+customers?\b", lower_q)
        if first_customers_match:
            limit = int(first_customers_match.group(1))
            if limit > 0:
                df = df.head(limit)

        if df.empty:
            return None

        group_col: str | None = None
        if "city" in lower_q or "cities" in lower_q or "location" in lower_q:
            group_col = "location"
        elif "customer" in lower_q:
            group_col = "customer_id"
        elif "month" in lower_q:
            group_col = "year_month"
        elif "transaction type" in lower_q or "type" in lower_q:
            group_col = "transaction_type"

        if group_col is None:
            return None

        grouped = df.groupby(group_col, dropna=False)
        out = pd.DataFrame(index=grouped.size().index)

        if "count" in lower_q or "how many" in lower_q or "number of" in lower_q:
            out["transaction_count"] = grouped.size()
        if "average" in lower_q or "avg" in lower_q:
            out["avg_amount"] = grouped["amount"].mean()
        if "total" in lower_q or "sum" in lower_q or "spend" in lower_q or "amount" in lower_q:
            out["total_amount"] = grouped["amount"].sum()

        if "purchase" in lower_q:
            purchase = df[df["transaction_type"].str.lower() == "purchase"].groupby(group_col)["amount"].sum()
            out["purchase_amount"] = purchase
        if "refund" in lower_q:
            refund = df[df["transaction_type"].str.lower() == "refund"].groupby(group_col)["amount"].sum()
            out["refund_amount"] = refund

        if "net" in lower_q and "spend" in lower_q:
            if "purchase_amount" not in out.columns:
                purchase = df[df["transaction_type"].str.lower() == "purchase"].groupby(group_col)["amount"].sum()
                out["purchase_amount"] = purchase
            if "refund_amount" not in out.columns:
                refund = df[df["transaction_type"].str.lower() == "refund"].groupby(group_col)["amount"].sum()
                out["refund_amount"] = refund
            out["net_spend"] = out["purchase_amount"].fillna(0) - out["refund_amount"].fillna(0)

        out = out.fillna(0)
        if out.empty:
            return None

        rank_col = None
        if "net_spend" in out.columns:
            rank_col = "net_spend"
        elif "avg_amount" in out.columns:
            rank_col = "avg_amount"
        elif "total_amount" in out.columns:
            rank_col = "total_amount"
        elif "transaction_count" in out.columns:
            rank_col = "transaction_count"

        top_match = re.search(r"\btop\s+(\d+)\b", lower_q)
        bottom_match = re.search(r"\bbottom\s+(\d+)\b", lower_q)
        choose_low = any(token in lower_q for token in ["lowest", "minimum", "least"])

        if rank_col is not None:
            if top_match:
                out = out.sort_values(rank_col, ascending=False).head(int(top_match.group(1)))
            elif bottom_match:
                out = out.sort_values(rank_col, ascending=True).head(int(bottom_match.group(1)))
            elif choose_low:
                out = out.sort_values(rank_col, ascending=True).head(1)
            elif any(token in lower_q for token in ["highest", "maximum", "most"]):
                out = out.sort_values(rank_col, ascending=False).head(1)

        out = out.reset_index().rename(columns={group_col: "group"})
        return self._format_dataframe(out)

    def _filter_records(self, question: str) -> list[dict[str, str]]:
        if not self._records:
            return []

        q_upper = question.upper()
        customer_match = re.search(r"\bC\d{3}\b", q_upper)
        txn_match = re.search(r"\bT\d{4}\b", q_upper)

        filtered = self._records
        if customer_match:
            cid = customer_match.group(0)
            filtered = [r for r in filtered if r.get("customer_id", "").upper() == cid]
        if txn_match:
            tid = txn_match.group(0)
            filtered = [r for r in filtered if r.get("transaction_id", "").upper() == tid]

        lower_q = question.lower()
        has_purchase = "purchase" in lower_q
        has_refund = "refund" in lower_q
        if has_purchase and not has_refund:
            filtered = [r for r in filtered if r.get("transaction_type", "").lower() == "purchase"]
        if has_refund and not has_purchase:
            filtered = [r for r in filtered if r.get("transaction_type", "").lower() == "refund"]

        first_customers_match = re.search(r"\bfirst\s+(\d+)\s+customers?\b", lower_q)
        if first_customers_match:
            limit = int(first_customers_match.group(1))
            if limit > 0:
                filtered = filtered[:limit]

        return filtered

    def _answer_from_records(self, question: str) -> str | None:
        if not self._records:
            return None

        lower_q = question.lower()
        records = self._filter_records(question)
        if not records:
            return None

        def to_amount(row: dict[str, str]) -> float:
            try:
                return float(row.get("amount", "0") or 0)
            except ValueError:
                return 0.0

        row = records[0]

        if (
            "segment" in lower_q
            and "customer" in lower_q
            and "high" in lower_q
            and "medium" in lower_q
            and "low" in lower_q
            and "spender" in lower_q
        ):
            customer_totals: dict[str, float] = {}
            for item in records:
                cid = item.get("customer_id", "").strip()
                if not cid:
                    continue
                customer_totals[cid] = customer_totals.get(cid, 0.0) + to_amount(item)

            if not customer_totals:
                return "No customer records found for segmentation."

            totals_sorted = sorted(customer_totals.values())
            n = len(totals_sorted)

            def percentile(sorted_vals: list[float], p: float) -> float:
                if not sorted_vals:
                    return 0.0
                if len(sorted_vals) == 1:
                    return sorted_vals[0]
                pos = (len(sorted_vals) - 1) * p
                lower_idx = int(pos)
                upper_idx = min(lower_idx + 1, len(sorted_vals) - 1)
                frac = pos - lower_idx
                return sorted_vals[lower_idx] + (sorted_vals[upper_idx] - sorted_vals[lower_idx]) * frac

            low_cutoff = percentile(totals_sorted, 1.0 / 3.0)
            high_cutoff = percentile(totals_sorted, 2.0 / 3.0)

            low_count = 0
            medium_count = 0
            high_count = 0
            for total in customer_totals.values():
                if total <= low_cutoff:
                    low_count += 1
                elif total >= high_cutoff:
                    high_count += 1
                else:
                    medium_count += 1

            low_text = int(low_cutoff) if low_cutoff.is_integer() else round(low_cutoff, 2)
            high_text = int(high_cutoff) if high_cutoff.is_integer() else round(high_cutoff, 2)
            return (
                "Customer segmentation by total spending: "
                f"High={high_count}, Medium={medium_count}, Low={low_count}. "
                f"Cutoffs used: Low <= {low_text}, High >= {high_text}. "
                f"Total customers analyzed: {n}."
            )

        if (
            "customer" in lower_q
            and "january" in lower_q
            and "february" in lower_q
            and "both" in lower_q
            and ("total spending" in lower_q or "total" in lower_q)
        ):
            month_names = {
                "01": "january",
                "02": "february",
                "03": "march",
                "04": "april",
                "05": "may",
                "06": "june",
                "07": "july",
                "08": "august",
                "09": "september",
                "10": "october",
                "11": "november",
                "12": "december",
            }

            customer_months: dict[str, set[str]] = {}
            customer_spend: dict[str, float] = {}
            for item in records:
                cid = item.get("customer_id", "").strip()
                date_value = item.get("date", "").strip()
                if not cid or len(date_value) < 7:
                    continue

                month_num = date_value[5:7]
                month_name = month_names.get(month_num)
                if not month_name:
                    continue

                customer_months.setdefault(cid, set()).add(month_name)
                customer_spend[cid] = customer_spend.get(cid, 0.0) + to_amount(item)

            selected_customers = [
                cid for cid, months in customer_months.items() if {"january", "february"}.issubset(months)
            ]
            selected_customers.sort()

            total_spending = sum(customer_spend.get(cid, 0.0) for cid in selected_customers)
            customer_count = len(selected_customers)

            if customer_count == 0:
                return (
                    "No customers made transactions in both January and February. "
                    "Total spending for such customers is 0 and count is 0."
                )

            spend_text = int(total_spending) if total_spending.is_integer() else round(total_spending, 2)
            preview = ", ".join(selected_customers[:10])
            suffix = "" if customer_count <= 10 else ", ..."
            return (
                f"There are {customer_count} customers with transactions in both January and February. "
                f"Their total spending is {spend_text}. "
                f"Customers: {preview}{suffix}."
            )

        if (
            ("for each city" in lower_q or "each city" in lower_q or "city" in lower_q)
            and ("net spend" in lower_q or "net spending" in lower_q)
            and ("purchase" in lower_q and "refund" in lower_q)
        ):
            city_purchase: dict[str, float] = {}
            city_refund: dict[str, float] = {}
            for item in records:
                city = item.get("location", "").strip()
                if not city:
                    continue
                txn_type = item.get("transaction_type", "").strip().lower()
                amount = to_amount(item)
                if txn_type == "purchase":
                    city_purchase[city] = city_purchase.get(city, 0.0) + amount
                elif txn_type == "refund":
                    city_refund[city] = city_refund.get(city, 0.0) + amount

            cities = sorted(set(city_purchase) | set(city_refund))
            if not cities:
                return None

            city_net: dict[str, float] = {}
            for city in cities:
                city_net[city] = city_purchase.get(city, 0.0) - city_refund.get(city, 0.0)

            lines = []
            for city in cities:
                net = city_net[city]
                net_text = int(net) if net.is_integer() else round(net, 2)
                lines.append(f"{city}: {net_text}")

            lowest_value = min(city_net.values())
            lowest_cities = sorted([city for city, value in city_net.items() if value == lowest_value])
            low_text = int(lowest_value) if lowest_value.is_integer() else round(lowest_value, 2)
            if len(lowest_cities) == 1:
                lowest_text = f"{lowest_cities[0]} ({low_text})"
            else:
                lowest_text = f"{', '.join(lowest_cities)} ({low_text})"

            return (
                "Net spend by city (Purchase - Refund): "
                + "; ".join(lines)
                + f". City with the lowest net spend: {lowest_text}."
            )

        if "transaction id" in lower_q or "transaction_id" in lower_q:
            value = row.get("transaction_id")
            if value:
                return f"Transaction ID is {value}."
        if "customer id" in lower_q or "customer_id" in lower_q:
            value = row.get("customer_id")
            if value:
                return f"Customer ID is {value}."

        if (
            ("city" in lower_q or "location" in lower_q)
            and (
                "highest" in lower_q
                or "maximum" in lower_q
                or "most" in lower_q
                or "lowest" in lower_q
                or "minimum" in lower_q
                or "least" in lower_q
            )
        ):
            city_totals: dict[str, float] = {}
            city_counts: dict[str, int] = {}
            for item in records:
                city = item.get("location", "").strip()
                if not city:
                    continue
                city_counts[city] = city_counts.get(city, 0) + 1
                city_totals[city] = city_totals.get(city, 0.0) + to_amount(item)

            if not city_counts:
                return None

            by_amount = (
                "amount" in lower_q
                or "spending" in lower_q
                or "total" in lower_q
                or "sum" in lower_q
                or "collected" in lower_q
                or "collection" in lower_q
                or "revenue" in lower_q
            )
            if by_amount:
                metric = city_totals
                metric_name = "total amount"
            else:
                metric = {k: float(v) for k, v in city_counts.items()}
                metric_name = "transaction count"

            choose_low = "lowest" in lower_q or "minimum" in lower_q or "least" in lower_q
            extreme_value = min(metric.values()) if choose_low else max(metric.values())
            winners = sorted([city for city, value in metric.items() if value == extreme_value])
            value_text = int(extreme_value) if float(extreme_value).is_integer() else round(extreme_value, 2)

            if len(winners) == 1:
                direction = "lowest" if choose_low else "highest"
                return (
                    f"{winners[0]} has the {direction} {metric_name} "
                    f"with {value_text}."
                )

            direction = "lowest" if choose_low else "highest"
            return (
                f"Multiple cities are tied for the {direction} {metric_name} "
                f"with {value_text}: {', '.join(winners)}."
            )

        if "amount" in lower_q and ("total" not in lower_q and "sum" not in lower_q):
            value = row.get("amount")
            if value:
                return f"Amount is {value}."
        if "location" in lower_q or "city" in lower_q:
            value = row.get("location")
            if value:
                return f"Location is {value}."
        if "date" in lower_q:
            value = row.get("date")
            if value:
                return f"Date is {value}."
        if "type" in lower_q or "transaction type" in lower_q:
            value = row.get("transaction_type")
            if value:
                return f"Transaction type is {value}."

        if (
            ("each month" in lower_q or "per month" in lower_q or "for each month" in lower_q)
            and ("total" in lower_q or "sum" in lower_q or "spending" in lower_q)
        ):
            month_totals: dict[str, float] = {}
            for item in records:
                date_value = item.get("date", "")
                month = date_value[:7] if len(date_value) >= 7 else "unknown"
                month_totals[month] = month_totals.get(month, 0.0) + to_amount(item)

            if not month_totals:
                return None

            sorted_totals = sorted(month_totals.items(), key=lambda kv: kv[0])
            lines = [
                f"{month}: {int(total) if float(total).is_integer() else round(total, 2)}"
                for month, total in sorted_totals
            ]
            max_month, max_total = max(month_totals.items(), key=lambda kv: kv[1])
            max_text = int(max_total) if float(max_total).is_integer() else round(max_total, 2)
            return (
                "Monthly totals are "
                + "; ".join(lines)
                + f". Highest spending month is {max_month} with {max_text}."
            )

        if (
            "month" in lower_q
            and ("average" in lower_q or "avg" in lower_q)
            and ("transaction" in lower_q or "amount" in lower_q)
        ):
            month_values: dict[str, list[float]] = {}
            for item in records:
                date_value = item.get("date", "")
                if len(date_value) < 7:
                    continue
                month = date_value[:7]
                month_values.setdefault(month, []).append(to_amount(item))

            if not month_values:
                return None

            month_avg: dict[str, float] = {
                month: (sum(vals) / len(vals)) for month, vals in month_values.items() if vals
            }
            if not month_avg:
                return None

            sorted_avg = sorted(month_avg.items(), key=lambda kv: kv[0])
            lines = [f"{month}: {round(avg, 2)}" for month, avg in sorted_avg]

            ask_low = "lowest" in lower_q or "minimum" in lower_q or "least" in lower_q
            if ask_low:
                target_month, target_avg = min(month_avg.items(), key=lambda kv: kv[1])
                return (
                    "Monthly average transaction amounts are "
                    + "; ".join(lines)
                    + f". Month with the lowest average transaction is {target_month} ({round(target_avg, 2)})."
                )

            target_month, target_avg = max(month_avg.items(), key=lambda kv: kv[1])
            return (
                "Monthly average transaction amounts are "
                + "; ".join(lines)
                + f". Month with the highest average transaction is {target_month} ({round(target_avg, 2)})."
            )

        if (
            ("highest" in lower_q or "maximum" in lower_q or "max" in lower_q)
            and ("number of" in lower_q or "count" in lower_q)
            and ("refund" in lower_q or "purchase" in lower_q)
            and ("customer" in lower_q)
        ):
            counts: dict[str, int] = {}
            for item in records:
                customer_id = item.get("customer_id", "")
                if customer_id:
                    counts[customer_id] = counts.get(customer_id, 0) + 1

            if not counts:
                return None

            highest = max(counts.values())
            winners = sorted([cid for cid, c in counts.items() if c == highest])
            if len(winners) == 1:
                return f"Customer {winners[0]} has the highest count with {highest} transactions."
            return (
                "Multiple customers are tied for the highest count "
                f"with {highest} transactions each: {', '.join(winners)}."
            )

        if "how many" in lower_q or "count" in lower_q or "number of" in lower_q:
            return f"Count is {len(records)}."

        if "total" in lower_q or "sum" in lower_q:
            total = sum(to_amount(r) for r in records)
            if total.is_integer():
                return f"Total amount is {int(total)}."
            return f"Total amount is {total:.2f}."

        if "highest" in lower_q or "maximum" in lower_q or "max" in lower_q:
            best = max(records, key=to_amount)
            return (
                f"Highest amount is {best.get('amount', '0')} "
                f"for transaction {best.get('transaction_id', 'N/A')}."
            )

        if "lowest" in lower_q or "minimum" in lower_q or "min" in lower_q:
            best = min(records, key=to_amount)
            return (
                f"Lowest amount is {best.get('amount', '0')} "
                f"for transaction {best.get('transaction_id', 'N/A')}."
            )

        return None

    def retrieve(self, question: str) -> list[str]:
        self._ensure_models()
        if not self.data_loaded or self._vectorizer is None or self._chunk_matrix is None:
            return []

        query_vector = self._vectorizer.transform([question])
        scores = cosine_similarity(query_vector, self._chunk_matrix)[0]

        top_indices = scores.argsort()[::-1][: self.settings.top_k]
        return [self._chunks[index] for index in top_indices]

    def _generate_with_google(
        self,
        question: str,
        snippets: list[str],
        history: list[tuple[str, str]] | None,
    ) -> str:
        api_key = self.settings.google_api_key.strip()
        if not api_key:
            return (
                "Google API key is missing. Add GOOGLE_API_KEY in your .env file "
                "and restart the API server."
            )

        recent_history = (history or [])[-4:]
        history_block = "\n".join([f"User: {q}\nAssistant: {a}" for q, a in recent_history])
        context_block = "\n\n".join(snippets)

        prompt = (
            "You are a customer support assistant. "
            "Use only the provided context to answer. "
            "If context is insufficient, clearly say insufficient data. "
            "Do not invent numbers, IDs, dates, or names.\n\n"
            f"Conversation:\n{history_block or 'No prior conversation.'}\n\n"
            f"Context:\n{context_block}\n\n"
            f"Question: {question}\n"
            "Answer concisely and cite values exactly from context."
        )

        url = (
            f"{self.settings.google_api_base}/models/"
            f"{self.settings.google_model}:generateContent?key={api_key}"
        )
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": self.settings.temperature,
                "maxOutputTokens": self.settings.max_new_tokens,
            },
        }

        try:
            response = requests.post(
                url,
                json=payload,
                timeout=self.settings.request_timeout_seconds,
            )
            response.raise_for_status()
            data = response.json()
            candidates = data.get("candidates", [])
            if not candidates:
                return "No response returned from Google model."

            parts = candidates[0].get("content", {}).get("parts", [])
            text_parts = [part.get("text", "") for part in parts if isinstance(part, dict)]
            answer = "\n".join([part.strip() for part in text_parts if part.strip()]).strip()
            if answer:
                return answer
            return "Google model returned an empty answer."
        except requests.RequestException as exc:
            return f"Google API request failed: {exc}"

    def answer(self, question: str, history: list[tuple[str, str]] | None = None) -> tuple[str, list[str]]:
        snippets = self.retrieve(question)
        if not snippets:
            return EMPTY_DATA_MESSAGE, []

        # Analytics-assistant-first: deterministic local analytics is the primary path.
        local_analytics_answer = self._answer_with_local_analytics(question)
        if local_analytics_answer:
            return local_analytics_answer, snippets

        sql_answer = self._answer_with_sql_analytics(question)
        if sql_answer:
            return sql_answer, snippets

        structured_answer = self._answer_from_records(question)
        if structured_answer:
            return structured_answer, snippets

        answer = self._generate_with_google(question=question, snippets=snippets, history=history)
        return answer, snippets
