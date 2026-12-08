
import json
import re

import pymupdf

from app.config import PDF_PATH, TABLES_DIR


# Table layouts verified against the reference PDF.
# Format: section, column boundaries, row boundaries.
# Coordinates are measured in PDF points.

TABLE_LAYOUTS = {
    6: (
        "1.2 Data, Features and Targets",
        [50, 90, 146, 202, 265, 379, 448],
        [75, 94, 109, 121, 134, 146, 162]
    ),
    7: (
        "1.3 Types of Learning",
        [68, 140, 229, 315, 445],
        [112, 130, 155, 178, 201, 227]
    ),
    13: (
        "2.3 Optimisation",
        [63, 155, 235, 315, 450],
        [595, 611, 623, 633, 643, 653, 666]
    ),
    18: (
        "3.5 Regularisation",
        [50, 170, 271, 343, 448],
        [366, 383, 397, 409, 420, 432, 446]
    ),
    22: (
        "4.4 Generative and Discriminative Approaches",
        [72, 181, 303, 425],
        [443, 461, 486, 509, 521, 532, 555, 570]
    ),
    25: (
        "5.3 Measuring Classification Performance",
        [145, 196, 289, 385],
        [570, 583, 595, 610]
    ),
    26: (
        "5.3 Measuring Classification Performance",
        [65, 115, 280, 433],
        [249, 267, 280, 292, 304, 315, 330]
    ),
    28: (
        "5.5 Diagnosing Problems",
        [65, 135, 206, 290, 433],
        [75, 104, 141, 175, 190]
    ),
    30: (
        "6.1 k-Nearest Neighbours",
        [72, 156, 308, 425],
        [140, 157, 171, 194, 217, 243]
    ),
    31: (
        "6.2 Naive Bayes",
        [69, 165, 298, 443],
        [460, 477, 491, 503, 514, 526, 538, 552]
    ),
    35: (
        "7.2 Ensemble Methods",
        [50, 160, 305, 462],
        [307, 324, 339, 350, 362, 373, 388]
    ),
    36: (
        "7.3 Support Vector Machines",
        [72, 164, 317, 425],
        [476, 493, 519, 542, 568]
    ),
    40: (
        "8.2 Activation Functions",
        [75, 145, 222, 422],
        [75, 93, 106, 130, 142, 153, 167]
    ),
    46: (
        "9.3 Dimensionality Reduction",
        [69, 151, 252, 343, 429],
        [181, 199, 224, 247, 270, 293, 319]
    ),
    47: (
        "A.1 Algorithm Selection Guide",
        [70, 156, 215, 270, 328, 442],
        [252, 281, 306, 330, 341, 364,
         376, 388, 410, 436]
    )
}


def combine_cell_lines(parts):
    """Combine text fragments belonging to one cell."""

    lines = []

    for y, x, text in sorted(parts):

        if lines and abs(y - lines[-1][0]) <= 2:
            lines[-1][1].append((x, text))

        else:
            lines.append([y, [(x, text)]])

    return "\n".join(
        " ".join(
            text for _, text in sorted(items)
        )
        for _, items in lines
    )


def clean_cell(text):
    """Clean verified line-wrap artifacts."""

    replacements = {
        "ac-\ntions": "actions",
        "rep-\nresentations": "representations",
        "con-\ntrastive": "contrastive",
        "exam-\nples": "examples",
        "augmenta-\ntion": "augmentation",
        "im-\nage": "image",
        "inter-\nactions": "interactions",
        "func-\ntion": "function",
        "exam-\nple": "example",
        "probabili-\nties": "probabilities",
        "compo-\nnents": "components",
        "bottle-\nneck": "bottleneck",
        "Interpret-\nability": "Interpretability",
        "re-\ngression": "regression",
        "neigh-\nbours": "neighbours",
        "fea-\nture": "feature"
    }

    for old, new in replacements.items():
        text = text.replace(old, new)

    # Preserve meaningful hyphens.
    text = text.replace("-\n", "-")
    text = text.replace("–\n", "–")

    return " ".join(text.split())


def extract_grid(page, columns, rows):
    """Assign PDF text lines to their row and column."""

    grid = [
        [[] for _ in columns[1:]]
        for _ in rows[1:]
    ]

    for block in page.get_text("dict")["blocks"]:

        for line in block.get("lines", []):

            x0, y0, x1, y1 = line["bbox"]

            x = (x0 + x1) / 2
            y = (y0 + y1) / 2

            text = "".join(
                span["text"]
                for span in line["spans"]
            ).strip()

            if not text:
                continue

            for r, (top, bottom) in enumerate(
                zip(rows, rows[1:])
            ):

                if top <= y < bottom:

                    for c, (left, right) in enumerate(
                        zip(columns, columns[1:])
                    ):

                        if left <= x < right:

                            grid[r][c].append(
                                (y, x0, text)
                            )

                            break

                    break

    return [
        [
            combine_cell_lines(cell)
            for cell in row
        ]
        for row in grid
    ]


def get_table_caption(page):
    """Extract the table label and caption."""

    pattern = (
        r"^\s*(Table [\dA-Z]+\.\d+\.\d+)\."
    )

    for block in page.get_text("blocks"):

        text = block[4].strip()
        match = re.match(pattern, text)

        if match:

            return (
                match.group(1),
                " ".join(text.split()),
                list(block[:4])
            )

    raise ValueError("Table caption not found")


def to_markdown(headers, rows):

    def escape(value):
        return value.replace("|", "\\|")

    lines = [
        "| " + " | ".join(
            escape(v) for v in headers
        ) + " |",

        "| " + " | ".join(
            ["---"] * len(headers)
        ) + " |"
    ]

    for row in rows:

        lines.append(
            "| " + " | ".join(
                escape(v) for v in row
            ) + " |"
        )

    return "\n".join(lines)


def extract_tables():

    if not PDF_PATH.is_file():

        raise FileNotFoundError(
            f"PDF not found: {PDF_PATH}"
        )

    TABLES_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    tables = []

    print("=" * 65)
    print("NIDUSLAB - STRUCTURED TABLE EXTRACTION")
    print("=" * 65)

    with pymupdf.open(str(PDF_PATH)) as document:

        if len(document) != 48:

            raise ValueError(
                "Unexpected reference PDF page count"
            )

        for page_number, layout in TABLE_LAYOUTS.items():

            section, columns, rows = layout

            page = document[page_number - 1]

            label, caption, caption_bbox = (
                get_table_caption(page)
            )

            raw_grid = extract_grid(
                page,
                columns,
                rows
            )

            grid = [
                [
                    clean_cell(cell)
                    for cell in row
                ]
                for row in raw_grid
            ]

            headers = grid[0]
            body = grid[1:]

            # The confusion matrix has grouped
            # Actual and Predicted axis labels.
            if page_number == 25:

                headers = [
                    "Actual / Predicted",
                    "Predicted " + headers[1],
                    "Predicted " + headers[2]
                ]

            elif not headers[0]:

                headers[0] = "Criterion"

            if not all(headers):

                raise ValueError(
                    f"Missing header: {label}"
                )

            if any(
                not cell
                for row in body
                for cell in row
            ):

                raise ValueError(
                    f"Missing table cell: {label}"
                )

            markdown = to_markdown(
                headers,
                body
            )

            bbox = [
                columns[0],
                rows[0],
                columns[-1],
                rows[-1]
            ]

            if page_number == 25:
                bbox = [125, 554, 385, 610]

            table_data = {
                "type": "table",
                "label": label,
                "caption": caption,
                "section": section,
                "page": page_number,
                "bbox": bbox,
                "caption_bbox": caption_bbox,
                "column_count": len(headers),
                "row_count": len(body),
                "headers": headers,
                "rows": body,
                "raw_grid": raw_grid,
                "markdown": markdown,
                "text": (
                    caption + "\n\n" + markdown
                )
            }

            tables.append(table_data)

            filename = label.replace(" ", "_")

            output_file = (
                TABLES_DIR / f"{filename}.md"
            )

            output_file.write_text(
                caption + "\n\n"
                + f"Section: {section}\n"
                + f"PDF Page: {page_number}\n\n"
                + markdown,
                encoding="utf-8"
            )

            print(
                f"{label:16s} | "
                f"Page {page_number:02d} | "
                f"Rows: {len(body):2d} | "
                f"Columns: {len(headers)}"
            )

    assert len(tables) == 15
    assert len({t["label"] for t in tables}) == 15

    output = {
        "pdf_name": PDF_PATH.name,
        "total_tables": len(tables),
        "tables": tables
    }

    output_path = TABLES_DIR / "tables.json"

    output_path.write_text(
        json.dumps(
            output,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print("=" * 65)
    print("TABLE EXTRACTION SUMMARY")
    print("=" * 65)

    print("Total Tables:", len(tables))
    print("Structured JSON:", output_path)
    print("Markdown Files:", len(tables))

    print(
        "\nTable Extraction Completed Successfully!"
    )


if __name__ == "__main__":
    extract_tables()
