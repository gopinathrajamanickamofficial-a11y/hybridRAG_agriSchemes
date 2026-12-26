import requests
from bs4 import BeautifulSoup
from markdownify import markdownify as md

# Step 1: Source website (drop #cs so you fetch the full page cleanly)
url = "https://agritech.tnau.ac.in/expert_system/paddy/Schemes.html"

# Step 2: Fetch the website
response = requests.get(url, timeout=30)
print("Status Code:", response.status_code)
response.raise_for_status()

# Step 3: Parse the HTML content
soup = BeautifulSoup(response.content, "html.parser")

# Optional: Remove scripts, styles, and navigation clutter before converting
for tag in soup(["script", "style", "noscript"]):
    tag.decompose()

# Step 4: Display page title
title = soup.title.get_text(strip=True) if soup.title else "TNAU Paddy Schemes"
print("Page Title:", title)

# Step 5: Convert HTML to Markdown
body = soup.body if soup.body else soup
markdown_content = md(str(body), heading_style="ATX", strip=["img"])

# Clean up excessive blank lines
lines = [line.rstrip() for line in markdown_content.splitlines()]
cleaned_md = "\n".join(lines).replace("\n\n\n", "\n\n")

# Step 6: Save the Markdown file
output_file = "tnau_paddy_schemes.md"
with open(output_file, "w", encoding="utf-8") as file:
    file.write(cleaned_md)

# Step 7: Display a sample of extracted Markdown
print("\nSample Markdown Content:")
print(cleaned_md[:1500])

print(f"\nMarkdown file saved successfully as '{output_file}'!")
