"""
Scraper for varmepumpsforum.com (SMF 2.0.19).

Crawls boards → topics → posts, saves each topic as a JSON file.
Rate-limited (2s between requests), resumable (skips already-scraped topics).
"""

import json
import re
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup
from tqdm import tqdm

BASE = "https://www.varmepumpsforum.com/vpforum/index.php"
DELAY = 2  # seconds between requests
DATA_DIR = Path("data/raw")
HEADERS = {"User-Agent": "VPForumResearchBot/1.0 (educational project)"}

# All known board IDs from the forum index
BOARDS = [
    1, 26, 34, 37, 61, 147, 156, 160,  # heat pumps
    78,   # solar, pellets, wood
    166,  # electricity prices
    4,    # VVS, tanks, radiators
    8,    # logging forum
    3,    # ventilation, humidity, radon
    134,  # DIY
    25,   # general
    84,   # refrigeration tech
    5,    # articles
    35,   # forum news
    86,   # polls
    69,   # manufacturer forum
    162,  # sponsored
]


def fetch(url: str, session: requests.Session) -> BeautifulSoup | None:
    """Fetch a URL with rate limiting, return parsed soup or None on error."""
    time.sleep(DELAY)
    try:
        resp = session.get(url, headers=HEADERS, timeout=30)
        resp.raise_for_status()
        return BeautifulSoup(resp.text, "lxml")
    except requests.RequestException as e:
        print(f"  Error fetching {url}: {e}")
        return None


def get_topic_ids_from_board(board_id: int, session: requests.Session) -> list[int]:
    """Get all topic IDs from a board by paginating through it."""
    topic_ids = []
    start = 0

    while True:
        url = f"{BASE}?board={board_id}.{start}"
        soup = fetch(url, session)
        if soup is None:
            break

        # Topic links look like: <span id="msg_XXXXX"><a href="...topic=NNNNN.0">
        found = []
        for span in soup.find_all("span", id=re.compile(r"^msg_\d+")):
            link = span.find("a", href=re.compile(r"topic=\d+"))
            if link:
                match = re.search(r"topic=(\d+)", link["href"])
                if match:
                    found.append(int(match.group(1)))

        if not found:
            break

        topic_ids.extend(found)
        start += 20

        # Check if there's a next page
        page_links = soup.find_all("a", href=re.compile(rf"board={board_id}\.\d+"))
        max_start = 0
        for pl in page_links:
            m = re.search(rf"board={board_id}\.(\d+)", pl["href"])
            if m:
                max_start = max(max_start, int(m.group(1)))

        if start > max_start:
            break

    return list(dict.fromkeys(topic_ids))  # dedupe, preserve order


def scrape_topic(topic_id: int, session: requests.Session) -> dict | None:
    """Scrape all posts from a topic across all pages."""
    posts = []
    title = ""
    page = 0

    while True:
        url = f"{BASE}?topic={topic_id}.{page}"
        soup = fetch(url, session)
        if soup is None:
            break

        if page == 0:
            # Get topic title from the page title or breadcrumb
            title_tag = soup.find("title")
            if title_tag:
                # Title format: "topic title - Board - Forum"
                title = title_tag.text.split(" - ")[0].strip()

        # Posts are in: <div class="inner" id="msg_XXXXX">
        for div in soup.find_all("div", class_="inner", id=re.compile(r"^msg_\d+")):
            msg_id = div["id"].replace("msg_", "")

            # Get author from the poster info area
            # The post wrapper contains a link to the author profile
            post_wrapper = div.find_parent("div", class_="postarea")
            author = ""
            date_str = ""

            if post_wrapper:
                keyinfo = post_wrapper.find("div", class_="keyinfo")
                if keyinfo:
                    # Subject header has the date: "skrivet: <date>"
                    smalltext = keyinfo.find("div", class_="smalltext")
                    if smalltext:
                        date_str = smalltext.get_text(strip=True)

            # Try to find author from the poster area (sibling of postarea)
            poster_div = None
            if post_wrapper and post_wrapper.parent:
                poster_div = post_wrapper.parent.find("div", class_="poster")
            if poster_div:
                author_link = poster_div.find("a")
                if author_link:
                    author = author_link.get_text(strip=True)

            # Clean post text: get text content, strip quotes optionally
            post_text = div.get_text(separator="\n", strip=True)

            posts.append({
                "msg_id": msg_id,
                "author": author,
                "date": date_str,
                "text": post_text,
            })

        # Check for next page
        found_next = False
        nav_pages = soup.find_all("a", href=re.compile(rf"topic={topic_id}\.\d+"))
        for np in nav_pages:
            m = re.search(rf"topic={topic_id}\.(\d+)", np["href"])
            if m:
                next_start = int(m.group(1))
                if next_start > page:
                    page = next_start
                    found_next = True

        if not found_next:
            break

    if not posts:
        return None

    return {
        "topic_id": topic_id,
        "title": title,
        "posts": posts,
    }


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    session = requests.Session()

    # Track progress
    progress_file = DATA_DIR / "_progress.json"
    progress = {}
    if progress_file.exists():
        progress = json.loads(progress_file.read_text())

    scraped_topics = set(progress.get("scraped_topics", []))
    print(f"Already scraped: {len(scraped_topics)} topics")

    for board_id in BOARDS:
        print(f"\n--- Board {board_id} ---")

        # Get topic list for this board
        topic_ids = get_topic_ids_from_board(board_id, session)
        new_topics = [t for t in topic_ids if t not in scraped_topics]
        print(f"  Found {len(topic_ids)} topics, {len(new_topics)} new")

        for topic_id in tqdm(new_topics, desc=f"Board {board_id}"):
            out_file = DATA_DIR / f"topic_{topic_id}.json"
            if out_file.exists():
                scraped_topics.add(topic_id)
                continue

            data = scrape_topic(topic_id, session)
            if data:
                data["board_id"] = board_id
                out_file.write_text(json.dumps(data, ensure_ascii=False, indent=2))

            scraped_topics.add(topic_id)

            # Save progress periodically
            if len(scraped_topics) % 50 == 0:
                progress["scraped_topics"] = list(scraped_topics)
                progress_file.write_text(json.dumps(progress))

    # Final progress save
    progress["scraped_topics"] = list(scraped_topics)
    progress_file.write_text(json.dumps(progress))
    print(f"\nDone! Scraped {len(scraped_topics)} topics total.")


if __name__ == "__main__":
    main()
