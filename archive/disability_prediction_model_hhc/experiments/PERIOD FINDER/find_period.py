from datetime import datetime

PERIOD_LENGTH_MONTHS = 6

MONTHS = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}

def parse_dt(s: str) -> datetime:
    s = s.strip()
    # Try common numeric formats first
    for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            pass

    # Try "YYYY monthname DD" (e.g., "2025 december 15")
    parts = s.replace(",", " ").split()
    if len(parts) == 3:
        y = int(parts[0])
        m_str = parts[1].lower()
        d = int(parts[2])
        if m_str in MONTHS:
            return datetime(y, MONTHS[m_str], d)

    raise ValueError("Invalid date. Use 'YYYY-MM-DD' or 'YYYY monthname DD' (e.g., '2025 december 15').")

def month_diff_sql_style(older: datetime, newer: datetime) -> int:
    # Matches SQL Server DATEDIFF(MONTH, older, newer) behavior for bucketing
    return (newer.year - older.year) * 12 + (newer.month - older.month)

def period_of_date(input_dt: datetime, recent_dt: datetime, period_len_months: int = 6) -> int:
    months = month_diff_sql_style(input_dt, recent_dt)
    if months < 0:
        raise ValueError("Input date is AFTER the recent admit date.")
    return months // period_len_months  # 0: 0-5 months back, 1: 6-11, 2: 12-17, ...

def main():
    print("6-Month Period Finder (counting backwards from recent admit)")
    print("Examples: 2025-12-15  OR  2025 december 15\n")

    # recent admit (anchor)
    while True:
        try:
            recent = parse_dt(input("Recent Admit Date (anchor)> "))
            break
        except Exception as e:
            print(f"❌ {e}\n")

    print("\nNow enter other dates. Type 'q' to quit.\n")
    while True:
        s = input("Input Admit Date> ").strip()
        if s.lower() in ("q", "quit", "exit"):
            break
        try:
            inp = parse_dt(s)
            months = month_diff_sql_style(inp, recent)
            period = period_of_date(inp, recent, PERIOD_LENGTH_MONTHS)
            print(f"✅ Months back: {months}")
            print(f"✅ Period (6-month buckets): {period}\n")
        except Exception as e:
            print(f"❌ {e}\n")

if __name__ == "__main__":
    main()
