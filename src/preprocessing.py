import re
import pandas as pd

COMPANY_NAMES = {"AAPL": ["Apple"], "MSFT": ["Microsoft"], "GOOGL": ["Google", "Alphabet"], "META": ["Meta", "Facebook"], "AMZN": ["Amazon"], "NVDA": ["Nvidia"], "NFLX": ["Netflix"], 
                 "ADBE": ["Adobe"], "INTC": ["Intel"], "AMD": ["AMD", "Advanced Micro Devices"], "IBM": ["IBM", "International Business Machines", "I.B.M."], "CSCO": ["Cisco"]}

CANONICAL_NAMES = {ticker: names[0] for ticker, names in COMPANY_NAMES.items()}

def company_mentioned(row):
    for name in COMPANY_NAMES[row["ticker"]]:

        pattern = rf"(?<!\w){re.escape(name)}(?!\w)"
        if re.search(pattern, row["text"], flags=re.IGNORECASE):
            return True
    return False

def preprocess_articles(data: pd.DataFrame) -> pd.DataFrame:
    """
    Функция подготавливает новости и оставляет явные упоминания компании.

    Parameters
    ----------
    data : pd.DataFrame
        Сырые данные из Massive API.

    Returns
    -------
    pd.DataFrame
        Данные с добавленными колонками company_name и text.

    Raises
    -------
    ValueError:
        Если в датафрейме отсутствуют необходимые колонки.
    """

    required_columns = ["published_utc", "ticker", "title", "description"]

    missing_columns = [col for col in required_columns if col not in data.columns]

    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    data_preprocessed = data.copy()

    data_preprocessed["company_name"] = data_preprocessed["ticker"].map(CANONICAL_NAMES)
    data_preprocessed = data_preprocessed.dropna(subset=["company_name"])

    data_preprocessed["title"] = data_preprocessed["title"].fillna("")
    data_preprocessed["description"] = data_preprocessed["description"].fillna("")
    data_preprocessed = data_preprocessed[
        (data_preprocessed["title"] != "") | (data_preprocessed["description"] != "")
    ]

    data_preprocessed["text"] = (data_preprocessed["title"] + ". " + data_preprocessed["description"])
    if data_preprocessed.empty:
        return data_preprocessed.reset_index(drop=True)

    data_preprocessed["has_mention"] = data_preprocessed.apply(company_mentioned, axis=1)
    data_preprocessed = data_preprocessed[data_preprocessed["has_mention"]].copy()

    data_preprocessed = data_preprocessed.drop_duplicates(
        subset=["published_utc", "title", "description", "ticker"],
        keep="first"
    )

    return data_preprocessed.reset_index(drop=True)