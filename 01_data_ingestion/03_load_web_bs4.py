"""
03_load_web_bs4.py
--------------------
Concept: Web Base HTML Loader (BeautifulSoup / BSHTMLLoader)

What it is:
BSHTMLLoader parses raw HTML pages using BeautifulSoup to extract clean document text.

Why we use it:
Web pages contain extra HTML tags, navigation bars, and scripts. Using BeautifulSoup cleans up the page so only meaningful content is indexed.

When to use it:
Use BSHTMLLoader when you have downloaded web pages or HTML files and want to parse out plain body text.

Best Practices:
1. Strip out script, style, and navigation elements to avoid dirtying your index.
2. Clean up temporary files properly after loading.
"""

import os
import tempfile
import requests
from langchain_community.document_loaders import BSHTMLLoader

print("\n🌐 WEB HTML LOADER (BS4) DEMO\n" + "-" * 40)

# 1. Fetch web page HTML
url = 'https://en.wikipedia.org/wiki/Web_scraping'
response = requests.get(url)
html_content = response.text

# 2. Save temporarily to parse with BSHTMLLoader
tmp_file = tempfile.mktemp(suffix=".html")
try:
    with open(tmp_file, "w", encoding="utf-8") as f:
        f.write(html_content)

    # 3. Load clean text content
    loader = BSHTMLLoader(tmp_file)
    documents = loader.load()

    # 4. Display results
    print(f"Loaded {len(documents)} document(s).")
    print("\nFirst document content snippet:\n", documents[0].page_content[:500])
    print("\nFirst document metadata:\n", documents[0].metadata)
finally:
    if os.path.exists(tmp_file):
        os.remove(tmp_file)

