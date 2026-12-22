import os
import requests

os.makedirs("pdfs", exist_ok=True)

# Search Internet Archive for open-access Chemical Engineering PDFs
search_url = "https://archive.org"
params = {
    "q": 'subject:"Chemical engineering" AND mediatype:texts AND format:"Text PDF"',
    "fl[]": ["identifier", "title"],
    "rows": 25,  # Change this number to fetch more or fewer books
    "page": 1,
    "output": "json"
}

print("Searching for open-access Chemical Engineering PDFs...")
response = requests.get(search_url, params=params).json()
docs = response.get("response", {}).get("docs", [])

for doc in docs:
    identifier = doc["identifier"]
    title = "".join(c for c in doc.get("title", identifier) if c.isalnum() or c in " _-")[:50]
    pdf_path = f"pdfs/{title}.pdf"
    
    if os.path.exists(pdf_path):
        continue
        
    # Fetch file list for this item to find the PDF filename
    meta_url = f"https://archive.org{identifier}"
    meta = requests.get(meta_url).json()
    
    for file_info in meta.get("files", []):
        name = file_info.get("name", "")
        if name.endswith(".pdf"):
            download_url = f"https://archive.org{identifier}/{name}"
            print(f"Downloading: {title}.pdf ...")
            try:
                pdf_data = requests.get(download_url, timeout=30)
                if pdf_data.status_code == 200:
                    with open(pdf_path, "wb") as f:
                        f.write(pdf_data.content)
                    print(f"Saved -> {pdf_path}")
            except Exception as e:
                print(f"Failed {title}: {e}")
            break

print("Done! Run `streamlit run app.py` to index and search your new books.")
