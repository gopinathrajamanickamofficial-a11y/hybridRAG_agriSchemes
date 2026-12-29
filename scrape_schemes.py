
import re
from pathlib import Path
from datetime import datetime
from urllib.parse import urljoin

from playwright.sync_api import sync_playwright
from bs4 import BeautifulSoup
from markdownify import markdownify as md


# ==========================================
# Configuration
# ==========================================

URL = (
    "https://agritech.tnau.ac.in/"
    "expert_system/paddy/Schemes.html"
)

OUTPUT_DIR = Path(__file__).parent / "output"
OUTPUT_FILE = OUTPUT_DIR / "paddy_schemes_playwright.md"

REQUIRED_SECTIONS = [
    "Tamil Nadu",
    "Kerala",
    "Karnataka",
    "Central Schemes"
]


# ==========================================
# Step 1: Extract HTML using Playwright
# ==========================================

def scrape_webpage():

    print("Launching Chromium browser...")

    with sync_playwright() as p:

        browser = p.chromium.launch(
            headless=False
        )

        try:

            page = browser.new_page()

            print(f"Opening website: {URL}")

            response = page.goto(
                URL,
                wait_until="domcontentloaded",
                timeout=90000
            )

            if response is None or not response.ok:
                raise RuntimeError(
                    "Unable to load the webpage."
                )

            # Wait until the final scheme section is loaded
            page.get_by_text(
                "Institutional Credit Facilities",
                exact=False
            ).first.wait_for(
                state="attached",
                timeout=30000
            )

            # Capture complete rendered HTML
            html_content = page.content()

            print("Webpage extracted successfully.")

            return html_content

        finally:

            browser.close()


# ==========================================
# Step 2: Clean and prepare HTML
# ==========================================

def clean_html(html_content):

    soup = BeautifulSoup(
        html_content,
        "html.parser"
    )

    body = soup.body

    if body is None:
        raise ValueError("HTML body not found.")

    # Remove non-content elements
    for tag in body.find_all([
        "script",
        "style",
        "noscript",
        "iframe",
        "header",
        "footer",
        "nav"
    ]):
        tag.decompose()

    # Remove navigation links
    navigation_labels = {
        "home",
        "about us",
        "contact us",
        "top",
        "state level schemes",
        "central schemes"
    }

    for link in body.find_all("a"):

        label = link.get_text(
            " ", strip=True
        ).lower()

        href = link.get("href", "")

        # Remove navigation without removing
        # actual scheme headings
        if label in navigation_labels and href:
            link.decompose()
            continue

        # Convert relative URLs to absolute URLs
        if href:
            link["href"] = urljoin(URL, href)

    # Convert image paths to absolute URLs
    for img in body.find_all("img"):

        src = img.get("src")

        if src:
            img["src"] = urljoin(URL, src)

    # Identify layout tables and unwrap them
    # without deleting their contents.
    # Preserve tables containing scheme data.
    for table in reversed(body.find_all("table")):

        nested_tables = table.find("table")

        rows = [
            row for row in table.find_all("tr")
            if row.find_parent("table") is table
        ]

        max_columns = max(
            (
                len(row.find_all(
                    ["td", "th"],
                    recursive=False
                ))
                for row in rows
            ),
            default=0
        )

        if nested_tables or max_columns <= 1:

            for tag in reversed(
                table.find_all(
                    ["td", "th", "tr",
                     "tbody", "thead", "tfoot"]
                )
            ):

                if tag.find_parent("table") is table:

                    tag.name = "div"
                    tag.attrs = {}

            table.name = "div"
            table.attrs = {}

    print("HTML cleaning completed.")

    return body


# ==========================================
# Step 3: Normalize section headings
# ==========================================

def normalize_headings(body):

    heading_map = {
        "schemes": ("h1", "Paddy Agricultural Schemes"),
        "state level schemes": ("h2", "State Level Schemes"),
        "tamil nadu": ("h3", "Tamil Nadu"),
        "tamilnadu": ("h3", "Tamil Nadu"),
        "kerala": ("h3", "Kerala"),
        "karnataka": ("h3", "Karnataka"),
        "central schemes": ("h2", "Central Schemes")
    }

    for tag in list(body.find_all([
        "p", "div", "span", "strong",
        "b", "font", "a", "h1",
        "h2", "h3", "h4", "h5", "h6"
    ])):

        if tag.parent is None:
            continue

        # Avoid replacing text inside data tables
        if tag.find_parent("table"):
            continue

        text = tag.get_text(" ", strip=True)

        normalized = re.sub(
            r"\s+", " ", text
        ).strip().lower()

        if normalized in heading_map:

            heading_tag, heading_text = (
                heading_map[normalized]
            )

            tag.name = heading_tag
            tag.attrs = {}
            tag.clear()
            tag.append(heading_text)

    return body


# ==========================================
# Step 4: Convert HTML to Markdown
# ==========================================

def convert_to_markdown(body):

    markdown_content = md(
        str(body),
        heading_style="ATX",
        bullets="-",
        table_infer_header=True
    )

    # Remove unnecessary blank lines
    markdown_content = re.sub(
        r"\n{3,}",
        "\n\n",
        markdown_content
    )

    return markdown_content.strip()


# ==========================================
# Step 5: Validate extracted content
# ==========================================

def validate_content(markdown_content):

    print("\nValidating extracted content...")

    missing_sections = []

    for section in REQUIRED_SECTIONS:

        pattern = (
            r"(?im)^#{1,6}\s+"
            + re.escape(section)
            + r"\s*$"
        )

        if re.search(pattern, markdown_content):

            print(f"[PASS] {section}")

        else:

            print(f"[FAIL] {section}")

            missing_sections.append(section)

    # Validate representative schemes from
    # different portions of the webpage
    required_content = [
        "Seed Multiplication Scheme",
        "Seed Village Scheme",
        "Agricultural Mechanisation Programme",
        "Crop Insurance Scheme",
        "Sustainable Development of Rice Based Farming System",
        "Pledge Loan Scheme",
        "Institutional Credit Facilities",
        "Minikit Programme for Rice",
        "Minimum support price scheme"
    ]

    normalized_content = re.sub(
        r"\s+",
        " ",
        markdown_content
    ).lower()

    missing_content = []

    for scheme in required_content:

        if scheme.lower() in normalized_content:

            print(f"[PASS] {scheme}")

        else:

            print(f"[FAIL] {scheme}")

            missing_content.append(scheme)

    if missing_sections or missing_content:

        raise ValueError(
            "Content validation failed.\n"
            f"Missing sections: {missing_sections}\n"
            f"Missing schemes: {missing_content}"
        )

    print("\nContent validation successful.")


# ==========================================
# Step 6: Save Markdown file
# ==========================================

def save_markdown(markdown_content):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    metadata = (
        "# TNAU Paddy Agricultural Schemes\n\n"
        f"**Source:** {URL}\n\n"
        f"**Extracted on:** "
        f"{datetime.now():%Y-%m-%d %H:%M:%S}\n\n"
        "**Source Institution:** "
        "Tamil Nadu Agricultural University\n\n"
        "> Note: Scheme details are reproduced "
        "from the source webpage. Verify current "
        "eligibility and subsidy information "
        "with official government sources.\n\n"
        "---\n\n"
    )

    OUTPUT_FILE.write_text(
        metadata + markdown_content + "\n",
        encoding="utf-8"
    )

    print("\nMarkdown file generated successfully.")

    print(f"Output File: {OUTPUT_FILE}")

    print(
        f"Total Characters: "
        f"{len(markdown_content):,}"
    )

    print(
        f"Total Words: "
        f"{len(markdown_content.split()):,}"
    )


# ==========================================
# Main execution
# ==========================================

def main():

    print("=" * 60)
    print("TNAU AGRICULTURAL SCHEMES WEB SCRAPER")
    print("=" * 60)

    # Extract rendered HTML
    html_content = scrape_webpage()

    # Clean HTML
    cleaned_html = clean_html(html_content)

    # Normalize headings
    structured_html = normalize_headings(
        cleaned_html
    )

    # Convert to Markdown
    markdown_content = convert_to_markdown(
        structured_html
    )

    # Validate content
    validate_content(markdown_content)

    # Save Markdown output
    save_markdown(markdown_content)

    print("\nScraping completed successfully.")


if __name__ == "__main__":
    main()
