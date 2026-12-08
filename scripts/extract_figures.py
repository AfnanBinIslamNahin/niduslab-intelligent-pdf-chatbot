
import json
import re

import pymupdf

from app.config import (
    BASE_DIR,
    PDF_PATH,
    FIGURES_DIR,
    EXTRACTED_DIR
)


# Verified figure layouts for the reference PDF.
# Format: PDF page, section, upper crop boundary.

FIGURE_LAYOUTS = {
    "Figure 1.5.1": (
        8, "1.5 The Machine Learning Workflow", 84
    ),
    "Figure 2.2.1": (
        12, "2.2 Probability and Uncertainty", 137
    ),
    "Figure 2.3.1": (
        13, "2.3 Optimisation", 207
    ),
    "Figure 3.2.1": (
        16, "3.2 Fitting by Least Squares", 51
    ),
    "Figure 3.3.1": (
        17, "3.3 Flexibility, Underfitting and Overfitting", 99
    ),
    "Figure 3.4.1": (
        18, "3.4 The Bias–Variance Trade-off", 48
    ),
    "Figure 4.1.1": (
        21, "4.1 Logistic Regression", 48
    ),
    "Figure 5.2.1": (
        25, "5.2 Cross-Validation", 48
    ),
    "Figure 5.3.1": (
        27, "5.3 Measuring Classification Performance", 48
    ),
    "Figure 5.5.1": (
        27, "5.5 Diagnosing Problems", 460
    ),
    "Figure 6.1.1": (
        29, "6.1 k-Nearest Neighbours", 490
    ),
    "Figure 7.1.1": (
        33, "7.1 Decision Trees", 406
    ),
    "Figure 7.1.2": (
        34, "7.1 Decision Trees", 185
    ),
    "Figure 7.3.1": (
        36, "7.3 Support Vector Machines", 48
    ),
    "Figure 8.1.1": (
        39, "8.1 From Neurons to Networks", 48
    ),
    "Figure 8.2.1": (
        39, "8.2 Activation Functions", 432
    ),
    "Figure 9.1.1": (
        43, "9.1 Clustering", 435
    ),
    "Figure 9.3.1": (
        45, "9.3 Dimensionality Reduction", 238
    )
}


def find_figure_captions(page):
    """Find figure captions and their coordinates."""

    captions = {}

    pattern = (
        r"^\s*(Figure [\dA-Z]+\.\d+\.\d+)\."
    )

    for block in page.get_text("blocks"):

        text = block[4].strip()

        match = re.match(pattern, text)

        if match:

            label = match.group(1)

            captions[label] = {
                "caption": " ".join(text.split()),
                "bbox": list(block[:4])
            }

    return captions


def extract_figures():

    if not PDF_PATH.is_file():

        raise FileNotFoundError(
            f"Reference PDF not found: {PDF_PATH}"
        )

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    figures = []

    print("=" * 65)
    print("NIDUSLAB - PDF FIGURE EXTRACTION")
    print("=" * 65)

    with pymupdf.open(str(PDF_PATH)) as document:

        if len(document) != 48:

            raise ValueError(
                "Unexpected reference PDF page count"
            )

        for label, layout in FIGURE_LAYOUTS.items():

            page_number, section, top = layout

            page = document[page_number - 1]

            captions = find_figure_captions(page)

            if label not in captions:

                raise ValueError(
                    f"Caption not found: {label}"
                )

            caption_info = captions[label]

            caption_bbox = caption_info["bbox"]

            # Crop the visual figure above its caption.
            crop_bbox = pymupdf.Rect(
                35,
                top,
                page.rect.width - 35,
                caption_bbox[1] - 2
            )

            if crop_bbox.is_empty:

                raise ValueError(
                    f"Invalid crop region: {label}"
                )

            # Render vector graphics at 3x resolution.
            pixmap = page.get_pixmap(
                matrix=pymupdf.Matrix(3, 3),
                clip=crop_bbox,
                alpha=False
            )

            filename = (
                label.replace(" ", "_") + ".png"
            )

            image_path = FIGURES_DIR / filename

            pixmap.save(str(image_path))

            # Extract text inside the figure.
            figure_text = page.get_text(
                "text",
                clip=crop_bbox,
                sort=True
            ).strip()

            figure_data = {
                "type": "figure",
                "label": label,
                "section": section,
                "page": page_number,
                "caption": caption_info["caption"],
                "bbox": [
                    round(float(v), 2)
                    for v in crop_bbox
                ],
                "caption_bbox": caption_bbox,
                "image_path": image_path.relative_to(
                    BASE_DIR
                ).as_posix(),
                "width": pixmap.width,
                "height": pixmap.height,
                "figure_text": figure_text,
                "description": "",
                "description_status": "pending",
                "text": (
                    caption_info["caption"]
                    + "\n\n"
                    + figure_text
                )
            }

            figures.append(figure_data)

            print(
                f"{label:16s} | "
                f"Page {page_number:02d} | "
                f"{pixmap.width} x {pixmap.height} | "
                f"Saved"
            )

    # Verify that all expected figures were detected.

    analysis_path = (
        EXTRACTED_DIR / "pdf_analysis.json"
    )

    with analysis_path.open(
        encoding="utf-8"
    ) as file:

        analysis = json.load(file)

    expected = {
        (item["label"], item["page"])
        for item in analysis["figures"]
    }

    actual = {
        (item["label"], item["page"])
        for item in figures
    }

    assert len(figures) == 18
    assert expected == actual

    result = {
        "pdf_name": PDF_PATH.name,
        "total_figures": len(figures),
        "figures": figures
    }

    output_path = FIGURES_DIR / "figures.json"

    output_path.write_text(
        json.dumps(
            result,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print("=" * 65)
    print("FIGURE EXTRACTION SUMMARY")
    print("=" * 65)

    print("Total Figures:", len(figures))
    print("PNG Images:", len(figures))
    print("Metadata:", output_path)
    print("Inventory Validation: Passed")

    print(
        "\nFigure Extraction Completed Successfully!"
    )


if __name__ == "__main__":
    extract_figures()
