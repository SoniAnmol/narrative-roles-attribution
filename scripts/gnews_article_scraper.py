"""This script contains code to download news articles from google news"""

# %%
# * Import libraries
import datetime
import pandas as pd
import ast
from gnews import GNews
from newspaper import Article
import os
from newspaper import Config


# %%
def check_path_exists(path):
    if os.path.exists(path):
        return True
    else:
        raise FileNotFoundError(f"The specified path '{path}' does not exist.")


# * Define methods
def search_news_articles(
    keyword,
    start_date,
    end_date,
    path=None,
    delta=7,
    verbose=True,
    country="IT",
    language="it",
    # exclude_websites=["yahoo.com"],
):
    """Search Google News for a keyword over an inclusive date range.

    Args:
        keyword (_type_): keyword to search for news articles
        start_date (_type_): first publication date to search, as a datetime.date
        end_date (_type_): last publication date to search, as a datetime.date
        delta (int, optional): Interval of days for building search query. Defaults to 7.
        verbose (bool, optional): Print logs. Defaults to True.
        country (str, optional): Country of search. Defaults to "IT".
        language (str, optional): Search for articles published in particular language. Defaults to "it".
        exclude_websites (list, optional): List of websites to exclude. Defaults to ["yahoo.com"].
        path (str, optional): directory for the raw search-results CSV. Defaults to None.
    """
    file_name = keyword + "-" + str(start_date) + "-to-" + str(end_date) + ".csv"
    if isinstance(delta, bool) or not isinstance(delta, int) or delta <= 0:
        raise ValueError("delta must be a positive integer number of days.")
    if start_date > end_date:
        raise ValueError("start_date must be on or before end_date.")

    delta = datetime.timedelta(days=delta)
    end_date_exclusive = end_date + datetime.timedelta(days=1)

    # create an instance of gnews
    google_news = GNews()
    # google_news.period = '7m'  # News from last 7 months
    # google_news.max_results = 10  # number of responses across a keyword
    google_news.country = country  # News from a specific country
    google_news.language = language  # News in a specific language
    # google_news.exclude_websites = exclude_websites

    # iterating through dates and keywords to scape news articles
    news_df = []
    while start_date < end_date_exclusive:
        # iterating through the dates and incrementing the dates with delta
        period_end = min(start_date + delta, end_date_exclusive)
        google_news.end_date = period_end
        google_news.start_date = start_date
        news = google_news.get_news(keyword)
        if verbose:
            print(
                f" Found {len(news)} news articles for {keyword} "
                f"from {start_date} until {period_end - datetime.timedelta(days=1)}"
            )

        news_df.append(pd.DataFrame(news))  # create a dataframe of news articles
        start_date = start_date + delta
    news_df = pd.concat(news_df, ignore_index=True)
    if path is not None:
        news_df.to_csv(os.path.join(path, file_name), index=False)
    return news_df


def parse_publisher(publisher):
    if isinstance(publisher, str):
        try:
            publisher = ast.literal_eval(publisher)
        except (ValueError, SyntaxError):
            return publisher
    if isinstance(publisher, dict):
        return publisher.get("title")
    if isinstance(publisher, str):
        return publisher
    return None


def fetch_full_article(url, config=None):
    """
    Fetches and retrieves various details from the provided URL.

    Args:
        url (str): The URL of the article to fetch.

    Returns:
      - 'text' (str): The main text content of the article.
    """
    try:
        article = Article(url, config=config) if config is not None else Article(url)
        article.download()
        article.parse()
        return article.text

    except Exception as e:
        print(f"An error occurred: {e}")
        return None


# %%
# * main
if __name__ == "__main__":
    path = "/Users/anmolsoni/Documents/Newspaper"
    os.makedirs(path, exist_ok=True)
    check_path_exists(path=path)
    start_date = datetime.date.fromisoformat("2023-04-01")
    end_date = datetime.date.fromisoformat("2024-04-30")
    topics = [
        "alluvione OR alluvioni",
        "inondazione OR inondazioni",
        "esondazione OR esondazioni",
        '"rischio idraulico"',
        '"rischio idrogeologico"',
        '"rischio alluvionale"',
        '"gestione delle acque"',
        '"gestione idrica"',
        '"protezione civile"',
        '"pianificazione territoriale"',
        '"pianificazione urbanistica"',
        '"consumo di suolo"',
        '"difesa del suolo"',
        '"manutenzione dei fiumi"',
        '"dissesto idrogeologico"',
        '"prevenzione delle alluvioni"',
    ]
    location_query = '("Emilia-Romagna" OR "Emilia Romagna")'

    # Search each topic separately so broad OR queries cannot hide less common topics.
    search_results = []
    for topic in topics:
        keyword = f"{location_query} AND ({topic})"
        print(f"Searching topic: {topic}")
        topic_results = search_news_articles(
            keyword=keyword,
            start_date=start_date,
            end_date=end_date,
            country="IT",
            language="it",
        )
        search_results.append(topic_results)

    news_df = pd.concat(search_results, ignore_index=True)
    if news_df.empty:
        raise RuntimeError("Google News returned no articles for the configured queries.")
    news_df.drop_duplicates(subset="url", inplace=True)
    news_df.dropna(subset="url", inplace=True)
    news_df["publisher"] = news_df["publisher"].apply(parse_publisher)
    news_df["publisher_name"] = news_df["publisher"]
    # %%
    config = Config()
    config.memoize_articles = False
    config.fetch_images = False
    config.language = "it"

    # * Download full articles
    news_df.loc[:, "text"] = news_df["url"].apply(lambda url: fetch_full_article(url, config=config))

    # * Format output
    print(f"Total unique articles on Google News Archive = {len(news_df)}")
    has_text = news_df["text"].notna() & news_df["text"].str.strip().ne("")
    print(f"Unable to retrieve full text for {(~has_text).sum()} articles")
    print(f"Full text downloaded for {has_text.sum()} articles")

    news_df = news_df.loc[has_text].copy()
    if news_df.empty:
        raise RuntimeError("No non-empty full article text was retrieved; no output file was saved.")
    news_df.reset_index(drop=True, inplace=True)

    # %%
    # * Store output
    news_df.to_csv(
        os.path.join(
            path,
            f"emilia-romagna-news-{start_date}-to-{end_date}_"
            f"{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv.gz",
        ),
        index=False,
        compression="gzip",
    )
