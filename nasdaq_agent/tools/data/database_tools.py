import glob
import os
import re
import sqlite3
import pandas as pd

VALID_MARKET_CAP_GROUPS = {"Small", "Medium", "Large", "Micro", "Mega"}
VALID_SECTORS = {
    "financial",
    "services",
    "consumergoods",
    "healthcare",
    "basicmaterials",
    "technology",
    "utilities",
    "industrialgoods",
    "unknownsector",
}


def _sanitize_table_name(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_]", "_", name)
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"t_{cleaned}"
    return cleaned


def _get_or_create_conn(
    conn: sqlite3.Connection | None = None,
    db_path: str = "./data/nasdaq.db",
) -> tuple[sqlite3.Connection, bool]:
    if conn is not None:
        return conn, False
    parent_dir = os.path.dirname(os.path.abspath(db_path))
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)
    return sqlite3.connect(db_path), True


def clean_prices(
    dataframes: dict[str, pd.DataFrame],
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """
    Validate price DataFrames (`ticker`, `date`, `open`, `high`, `low`, `close`, `volume`).
    - Drops rows with NaNs, invalid tickers/dates, or unconvertible types (`status="dropped"`).
    - For valid rows, sets `low` to the minimum of `(open, high, low, close)` and `high`
      to the maximum of `(open, high, low, close)`, clamping `open`/`close` within `[low, high]`.
    - Records every adjustment/issue on a row in `reason` (`status="fixed"`). This contains the
      original values.
    """
    cleaned: dict[str, pd.DataFrame] = {}
    errors: dict[str, pd.DataFrame] = {}

    price_cols = ["open", "high", "low", "close"]

    for name, df in dataframes.items():
        work = df.copy()
        row_reasons: dict[int, list[str]] = {idx: [] for idx in work.index}

        # 1. Drop rows with NaNs in required columns
        required_cols = [
            c for c in ["ticker", "date", *price_cols, "volume"] if c in work.columns
        ]
        nan_mask = work[required_cols].isna().any(axis=1)
        for idx in work.index[nan_mask]:
            row_reasons[idx].append("contains_nan")

        # 2. Validate ticker (non-empty string)
        if "ticker" in work.columns:
            ticker_str = work["ticker"].astype("string").str.strip()
            bad_ticker = ~nan_mask & (ticker_str.isna() | (ticker_str == ""))
            for idx in work.index[bad_ticker]:
                row_reasons[idx].append("invalid_ticker")
            work["ticker"] = ticker_str

        # 3. Validate date in YYYY-MM-DD format
        if "date" in work.columns:
            date_str = work["date"].astype("string").str.strip()
            parsed_date = pd.to_datetime(date_str, format="%Y-%m-%d", errors="coerce")
            bad_date = ~nan_mask & parsed_date.isna()
            for idx in work.index[bad_date]:
                row_reasons[idx].append("invalid_date_format_or_value")
            work["date"] = parsed_date.dt.strftime("%Y-%m-%d").astype("string")

        # 4. Convert open, high, low, close to float
        for col in price_cols:
            if col in work.columns:
                converted = pd.to_numeric(work[col], errors="coerce")
                bad_price = ~nan_mask & converted.isna()
                for idx in work.index[bad_price]:
                    row_reasons[idx].append(f"non_float_{col}")
                work[col] = converted.astype("float64")

        # 5. Convert volume to int (rejecting non-integer values)
        if "volume" in work.columns:
            vol_num = pd.to_numeric(work["volume"], errors="coerce")
            is_valid_int = (
                vol_num.notna()
                & ~vol_num.isin([float("inf"), float("-inf")])
                & (vol_num % 1 == 0)
            )
            bad_vol = ~nan_mask & ~is_valid_int
            for idx in work.index[bad_vol]:
                row_reasons[idx].append("non_int_volume")
            work["volume"] = vol_num.where(is_valid_int).astype("Int64")

        dropped_mask = pd.Series(
            [len(reasons) > 0 for reasons in row_reasons.values()],
            index=work.index,
        )

        # 6. Enforce low = row min and high = row max across all four price columns
        valid_rows = ~dropped_mask
        if all(c in work.columns for c in price_cols) and valid_rows.any():
            prices_valid = work.loc[valid_rows, price_cols]
            true_low = prices_valid.min(axis=1)
            true_high = prices_valid.max(axis=1)

            for idx in prices_valid.index:
                row_low = true_low.loc[idx]
                row_high = true_high.loc[idx]

                if work.loc[idx, "low"] != row_low:
                    work.loc[idx, "low"] = row_low
                    row_reasons[idx].append("low_set_to_row_min")

                if work.loc[idx, "high"] != row_high:
                    work.loc[idx, "high"] = row_high
                    row_reasons[idx].append("high_set_to_row_max")

                for col in ("open", "close"):
                    val = work.loc[idx, col]
                    if val < row_low:
                        work.loc[idx, col] = row_low
                        row_reasons[idx].append(f"floored_{col}_to_low")
                    elif val > row_high:
                        work.loc[idx, col] = row_high
                        row_reasons[idx].append(f"capped_{col}_to_high")

        issue_indices = [idx for idx, reasons in row_reasons.items() if reasons]
        if issue_indices:
            err_df = df.loc[issue_indices].copy()
            err_df["status"] = [
                "dropped" if dropped_mask.loc[idx] else "fixed" for idx in issue_indices
            ]
            err_df["reason"] = ["; ".join(row_reasons[idx]) for idx in issue_indices]
            errors[name] = err_df.reset_index(drop=True)
        else:
            errors[name] = pd.DataFrame(columns=[*df.columns, "status", "reason"])

        kept_df = work.loc[~dropped_mask].copy()
        if "volume" in kept_df.columns:
            kept_df["volume"] = kept_df["volume"].astype("int64")

        cleaned[name] = kept_df.reset_index(drop=True)

    return cleaned, errors


def clean_list(
    dataframes: dict[str, pd.DataFrame],
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """
    Validate list DataFrames against expected types and allowed values.
    Rows with NaNs, unconvertible types, or invalid enum values are dropped
    and recorded in `dropped` per DataFrame key. In the future, the dropped dataframes
    values can be obtained by searching online, since values are available publically.
    TODO:
    In the future the nans can be searched for online and the fixed if the tag exsists,
    without the tag it will require more work with possible recovery using the stock list
    and the date and exsisting data.
    """
    cleaned: dict[str, pd.DataFrame] = {}
    dropped: dict[str, pd.DataFrame] = {}

    for name, df in dataframes.items():
        work = df.copy()
        keep = pd.Series(True, index=work.index)

        keep &= ~work.isna().any(axis=1)

        for col in ("ticker", "company"):
            if col in work.columns:
                converted = work[col].astype("string")
                valid_str = keep & converted.notna() & (converted.str.strip() != "")
                keep &= valid_str
                work[col] = converted

        if "marketCap" in work.columns:
            numeric_cap = pd.to_numeric(work["marketCap"], errors="coerce")
            is_int = (
                numeric_cap.notna()
                & ~numeric_cap.isin([float("inf"), float("-inf")])
                & (numeric_cap % 1 == 0)
            )
            keep &= is_int
            work["marketCap"] = numeric_cap.where(is_int).astype("Int64")

        if "marketCapGroup" in work.columns:
            keep &= work["marketCapGroup"].isin(VALID_MARKET_CAP_GROUPS)

        if "sector" in work.columns:
            keep &= work["sector"].isin(VALID_SECTORS)

        dropped[name] = df.loc[~keep].reset_index(drop=True)

        kept_df = work.loc[keep].copy()
        if "marketCap" in kept_df.columns:
            kept_df["marketCap"] = kept_df["marketCap"].astype("int64")

        cleaned[name] = kept_df.reset_index(drop=True)

    return cleaned, dropped


def get_data(data_path: str = "./data") -> dict[str, dict[str, pd.DataFrame]]:
    csv_files = glob.glob(os.path.join(data_path, "**", "*.csv"), recursive=True)
    dataframes: dict[str, dict[str, pd.DataFrame]] = {
        "list": {},
        "prices": {},
    }

    for file in csv_files:
        if not os.path.isfile(file):
            continue

        rel_no_ext, _ = os.path.splitext(os.path.relpath(file, start=data_path))
        parts = rel_no_ext.split(os.sep)

        if len(parts) < 2:
            continue

        folder = parts[0]
        file_key = "__".join(parts[1:])

        try:
            df = pd.read_csv(file)
        except UnicodeDecodeError:
            print(f"Non-UTF-8 file: {file}")
            df = pd.read_csv(file, encoding="cp1252")

        dataframes.setdefault(folder, {})[file_key] = df

    return dataframes


def create_database(
    data_frames: dict[str, dict[str, pd.DataFrame]],
    db_path: str = "./data/nasdaq.db",
    conn: sqlite3.Connection | None = None,
) -> str:
    active_conn, owns_conn = _get_or_create_conn(conn, db_path)
    try:
        for folder, tables in data_frames.items():
            for file_key, df in tables.items():
                table_name = _sanitize_table_name(f"{folder}__{file_key}")
                df.to_sql(table_name, active_conn, if_exists="replace", index=False)
        active_conn.commit()
    finally:
        if owns_conn:
            active_conn.close()

    return db_path


def create_connection(db_path: str = "./data/nasdaq.db") -> sqlite3.Connection | None:
    try:
        return sqlite3.connect(db_path)
    except sqlite3.Error as e:
        print(e)
        return None


def get_tickers_by_company_names(
    company_names: list[str] | tuple[str, ...] | str,
    conn: sqlite3.Connection | None = None,
    db_path: str = "./data/nasdaq.db",
) -> list[str]:
    names_list = (
        [company_names] if isinstance(company_names, str) else list(company_names)
    )
    targets = [n.strip().lower() for n in names_list if n and n.strip()]
    if not targets:
        return []

    active_conn, owns_conn = _get_or_create_conn(conn, db_path)
    try:
        list_table = _sanitize_table_name("list__nasdaq_list")
        cols_info = active_conn.execute(f'PRAGMA table_info("{list_table}")').fetchall()
        col_names = {info[1] for info in cols_info}
        if not {"ticker", "company"}.issubset(col_names):
            return []

        placeholders = ", ".join(["?"] * len(targets))
        rows = active_conn.execute(
            f'SELECT ticker FROM "{list_table}" WHERE LOWER(TRIM(company)) IN ({placeholders})',
            targets,
        ).fetchall()

        tickers: list[str] = []
        for row in rows:
            if row[0] is not None and str(row[0]).strip():
                t = str(row[0]).strip()
                if t not in tickers:
                    tickers.append(t)
        return tickers
    finally:
        if owns_conn:
            active_conn.close()


def create_company_tables(
    company_names: list[str] | tuple[str, ...] | str,
    output_table: str = "company_filtered_prices",
    conn: sqlite3.Connection | None = None,
    db_path: str = "./data/nasdaq.db",
) -> pd.DataFrame:
    names_list = (
        [company_names] if isinstance(company_names, str) else list(company_names)
    )
    clean_names = [n.strip() for n in names_list if n and n.strip()]
    if not clean_names:
        return pd.DataFrame()

    active_conn, owns_conn = _get_or_create_conn(conn, db_path)
    try:
        tickers = get_tickers_by_company_names(
            company_names=clean_names,
            conn=active_conn,
            db_path=db_path,
        )
        safe_out = _sanitize_table_name(output_table)
        if not tickers:
            empty_df = pd.DataFrame()
            empty_df.to_sql(safe_out, active_conn, if_exists="replace", index=False)
            active_conn.commit()
            return empty_df

        cursor = active_conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name LIKE 'prices__%'"
        )
        price_tables = [row[0] for row in cursor.fetchall()]
        frames: list[pd.DataFrame] = []

        placeholders = ", ".join(["?"] * len(tickers))
        upper_tickers = [t.upper() for t in tickers]

        for tbl in price_tables:
            safe_tbl = _sanitize_table_name(tbl)
            cols_info = active_conn.execute(
                f'PRAGMA table_info("{safe_tbl}")'
            ).fetchall()
            col_names = {info[1] for info in cols_info}
            if "ticker" not in col_names:
                continue

            query = f'SELECT * FROM "{safe_tbl}" WHERE UPPER(TRIM(ticker)) IN ({placeholders})'
            frames.append(pd.read_sql_query(query, active_conn, params=upper_tickers))

        result = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        result.to_sql(safe_out, active_conn, if_exists="replace", index=False)
        active_conn.commit()
        return result
    finally:
        if owns_conn:
            active_conn.close()


def create_date_tables(
    start_date: str,
    end_date: str | None = None,
    source_table: str | None = None,
    output_table: str = "date_filtered_prices",
    conn: sqlite3.Connection | None = None,
    db_path: str = "./data/nasdaq.db",
) -> pd.DataFrame:
    finish_date = end_date if end_date is not None else start_date
    low_d, high_d = (
        (start_date, finish_date)
        if start_date <= finish_date
        else (finish_date, start_date)
    )

    active_conn, owns_conn = _get_or_create_conn(conn, db_path)
    try:
        if source_table is not None:
            target_tables = [_sanitize_table_name(source_table)]
        else:
            cursor = active_conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name LIKE 'prices__%'"
            )
            target_tables = [_sanitize_table_name(row[0]) for row in cursor.fetchall()]

        frames: list[pd.DataFrame] = []
        for tbl in target_tables:
            cols_info = active_conn.execute(f'PRAGMA table_info("{tbl}")').fetchall()
            col_names = {info[1] for info in cols_info}
            if "date" not in col_names:
                continue

            query = f'SELECT * FROM "{tbl}" WHERE date >= ? AND date <= ?'
            frames.append(pd.read_sql_query(query, active_conn, params=[low_d, high_d]))

        result = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        safe_out = _sanitize_table_name(output_table)
        result.to_sql(safe_out, active_conn, if_exists="replace", index=False)
        active_conn.commit()
        return result
    finally:
        if owns_conn:
            active_conn.close()


def get_name(
    ticker: str,
    conn: sqlite3.Connection | None = None,
    db_path: str = "./data/nasdaq.db",
) -> str | None:
    active_conn, owns_conn = _get_or_create_conn(conn, db_path)
    try:
        cursor = active_conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name LIKE 'list__%'"
        )
        list_tables = [row[0] for row in cursor.fetchall()]
        clean_ticker = ticker.strip()

        for tbl in list_tables:
            safe_tbl = _sanitize_table_name(tbl)
            cols_info = active_conn.execute(
                f'PRAGMA table_info("{safe_tbl}")'
            ).fetchall()
            col_names = {info[1] for info in cols_info}
            if {"ticker", "company"}.issubset(col_names):
                row = active_conn.execute(
                    f'SELECT company FROM "{safe_tbl}" WHERE LOWER(TRIM(ticker)) = LOWER(?) LIMIT 1',
                    (clean_ticker,),
                ).fetchone()
                if row and row[0] is not None:
                    return str(row[0])
        return None
    finally:
        if owns_conn:
            active_conn.close()


def main() -> None:
    raw_data = get_data(data_path="./data")

    cleaned_list, dropped_list = clean_list(raw_data.get("list", {}))
    cleaned_prices, error_prices = clean_prices(raw_data.get("prices", {}))

    # Optional: log counts of dropped/fixed rows
    for k, df in dropped_list.items():
        if not df.empty:
            print(f"[list:{k}] dropped {len(df)} rows")
    for k, df in error_prices.items():
        if not df.empty:
            print(f"[prices:{k}] {len(df)} rows flagged (dropped/fixed)")

    # Write cleaned tables (and optionally error/dropped audit tables) into SQLite
    db_payload: dict[str, dict[str, pd.DataFrame]] = {
        "list": cleaned_list,
        "prices": cleaned_prices,
        "list_dropped": dropped_list,
        "prices_errors": error_prices,
    }
    db_path = create_database(db_payload, db_path="./data/nasdaq.db")
    print(f"Database ready at: {db_path}")
    db_connection = create_connection(db_path)
    if db_connection is not None:
        try:
            create_company_tables(
                company_names=["amazon"],
                output_table="company_filtered_prices",
                conn=db_connection,
                db_path=db_path,
            )
            create_date_tables(
                start_date="2018-01-29",
                end_date="2019-01-29",
                source_table="company_filtered_prices",
                output_table="final_filtered_prices",
                conn=db_connection,
                db_path=db_path,
            )
        finally:
            db_connection.close()


if __name__ == "__main__":
    main()
