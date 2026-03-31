"""Quick e2e test: scrape 1 page of board 1 (20 topics), then exit."""

import json
from pathlib import Path

import requests
from tqdm import tqdm

from src.scraper.scrape import BASE, DELAY, HEADERS, fetch, scrape_topic

import re
import time
from bs4 import BeautifulSoup

DATA_DIR = Path("data/raw")
DATA_DIR.mkdir(parents=True, exist_ok=True)

session = requests.Session()

# Get first page of board 1
print("Fetching board 1, page 1...")
time.sleep(DELAY)
resp = session.get(f"{BASE}?board=1.0", headers=HEADERS, timeout=30)
soup = BeautifulSoup(resp.text, "lxml")

topic_ids = []
for span in soup.find_all("span", id=re.compile(r"^msg_\d+")):
    link = span.find("a", href=re.compile(r"topic=\d+"))
    if link:
        match = re.search(r"topic=(\d+)", link["href"])
        if match:
            topic_ids.append(int(match.group(1)))

print(f"Found {len(topic_ids)} topics")

for tid in tqdm(topic_ids, desc="Scraping topics"):
    out_file = DATA_DIR / f"topic_{tid}.json"
    if out_file.exists():
        continue
    data = scrape_topic(tid, session)
    if data:
        data["board_id"] = 1
        out_file.write_text(json.dumps(data, ensure_ascii=False, indent=2))

print(f"Done! Check data/raw/ for {len(topic_ids)} topic files.")
