
import json

import pymupdf

from app.config import PDF_PATH, EXTRACTED_DIR


def extract_text():

    if not PDF_PATH.is_file():
        raise FileNotFoundError(
            f"Reference PDF not found: {PDF_PATH}"
        )

    EXTRACTED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    extracted_pages = []
    full_text = []

    total_words = 0
    total_blocks = 0

    print("=" * 65)
    print("NIDUSLAB - PDF TEXT EXTRACTION")
    print("=" * 65)

    with pymupdf.open(str(PDF_PATH)) as document:

        total_pages = len(document)

        print(f"PDF: {PDF_PATH.name}")
        print(f"Total Pages: {total_pages}")
        print("-" * 65)

        for page_number, page in enumerate(
            document,
            start=1
        ):

            # Extract text in reading order
            text = page.get_text(
                "text",
                sort=True
            ).strip()

            # Extract text blocks and coordinates
            blocks = []

            for block in page.get_text(
                "blocks",
                sort=True
            ):

                if block[6] != 0:
                    continue

                block_text = block[4].strip()

                if not block_text:
                    continue

                blocks.append({
                    "block_id": len(blocks) + 1,
                    "bbox": [
                        round(float(value), 2)
                        for value in block[:4]
                    ],
                    "text": block_text
                })

            word_count = len(text.split())

            page_data = {
                "page": page_number,
                "type": "text",
                "word_count": word_count,
                "character_count": len(text),
                "block_count": len(blocks),
                "text": text,
                "blocks": blocks
            }

            extracted_pages.append(page_data)

            full_text.append(
                f"\n{'=' * 65}\n"
                f"PDF PAGE {page_number}\n"
                f"{'=' * 65}\n\n"
                f"{text}\n"
            )

            total_words += word_count
            total_blocks += len(blocks)

            print(
                f"Page {page_number:02d} | "
                f"Words: {word_count:4d} | "
                f"Blocks: {len(blocks):3d}"
            )

    result = {
        "pdf_name": PDF_PATH.name,
        "total_pages": total_pages,
        "pages_with_text": sum(
            bool(page["text"])
            for page in extracted_pages
        ),
        "total_words": total_words,
        "total_blocks": total_blocks,
        "pages": extracted_pages
    }

    # Save structured JSON
    json_path = (
        EXTRACTED_DIR / "extracted_text.json"
    )

    with json_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            result,
            file,
            indent=4,
            ensure_ascii=False
        )

    # Save readable TXT
    txt_path = (
        EXTRACTED_DIR / "extracted_text.txt"
    )

    txt_path.write_text(
        "\n".join(full_text),
        encoding="utf-8"
    )

    print("=" * 65)
    print("TEXT EXTRACTION SUMMARY")
    print("=" * 65)

    print("Total Pages:", total_pages)

    print(
        "Pages with Text:",
        result["pages_with_text"]
    )

    print("Total Words:", total_words)
    print("Total Text Blocks:", total_blocks)

    print(f"\nJSON saved: {json_path}")
    print(f"TXT saved: {txt_path}")

    print("\nText Extraction Completed Successfully!")


if __name__ == "__main__":
    extract_text()
