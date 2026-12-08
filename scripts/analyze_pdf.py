
import json
import re

import pymupdf

from app.config import PDF_PATH, EXTRACTED_DIR


def analyze_pdf():

    if not PDF_PATH.is_file():
        raise FileNotFoundError(
            f"Reference PDF not found: {PDF_PATH}"
        )

    EXTRACTED_DIR.mkdir(parents=True, exist_ok=True)

    pages = []
    all_tables = []
    all_figures = []
    all_equations = []

    print("=" * 65)
    print("NIDUSLAB - PDF CONTENT ANALYSIS")
    print("=" * 65)

    with pymupdf.open(str(PDF_PATH)) as document:

        print(f"PDF Name: {PDF_PATH.name}")
        print(f"Total Pages: {len(document)}")
        print("-" * 65)

        for page_number, page in enumerate(document, start=1):

            text = page.get_text()

            captions = re.findall(
                r"(?m)^\s*(Table|Figure)\s+"
                r"([\dA-Z]+\.\d+\.\d+)\.",
                text
            )

            tables = [
                f"Table {number}"
                for kind, number in captions
                if kind == "Table"
            ]

            figures = [
                f"Figure {number}"
                for kind, number in captions
                if kind == "Figure"
            ]

            equations = re.findall(
                r"\((\d+\.\d+\.\d+)\)",
                text
            )

            embedded_images = len(page.get_images())

            page_info = {
                "page": page_number,
                "characters": len(text),
                "words": len(text.split()),
                "has_text": bool(text.strip()),
                "tables": tables,
                "figures": figures,
                "numbered_equations": equations,
                "embedded_images": embedded_images
            }

            pages.append(page_info)

            for table in tables:
                all_tables.append({
                    "label": table,
                    "page": page_number
                })

            for figure in figures:
                all_figures.append({
                    "label": figure,
                    "page": page_number
                })

            for equation in equations:
                all_equations.append({
                    "label": equation,
                    "page": page_number
                })

            print(
                f"Page {page_number:02d} | "
                f"Words: {len(text.split()):4d} | "
                f"Tables: {len(tables)} | "
                f"Figures: {len(figures)} | "
                f"Equations: {len(equations)}"
            )

        report = {
            "pdf_name": PDF_PATH.name,
            "total_pages": len(document),
            "pages_with_text": sum(
                p["has_text"] for p in pages
            ),
            "total_tables": len(all_tables),
            "total_figures": len(all_figures),
            "total_numbered_equations": len(all_equations),
            "total_embedded_images": sum(
                p["embedded_images"] for p in pages
            ),
            "tables": all_tables,
            "figures": all_figures,
            "numbered_equations": all_equations,
            "pages": pages
        }

    output_path = EXTRACTED_DIR / "pdf_analysis.json"

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("=" * 65)
    print("PDF ANALYSIS SUMMARY")
    print("=" * 65)

    print("Total Pages:", report["total_pages"])
    print("Pages with Text:", report["pages_with_text"])
    print("Total Tables:", report["total_tables"])
    print("Total Figures:", report["total_figures"])

    print(
        "Numbered Equations:",
        report["total_numbered_equations"]
    )

    print(
        "Embedded Images:",
        report["total_embedded_images"]
    )

    print(f"\nReport saved: {output_path}")
    print("PDF Analysis Completed Successfully!")


if __name__ == "__main__":
    analyze_pdf()
