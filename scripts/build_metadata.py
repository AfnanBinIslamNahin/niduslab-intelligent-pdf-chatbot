"""Build a unified, page- and section-aware dataset for the reference book."""
import json
import re
from collections import Counter, defaultdict

import pymupdf
from app.config import PDF_PATH, EXTRACTED_DIR, TABLES_DIR, FIGURES_DIR, PROCESSED_DIR


def read_json(path, key):
    return json.loads(path.read_text(encoding='utf-8'))[key]


def normalize(text):
    return ' '.join(text.split())


def overlap_fraction(box, region):
    a, b = pymupdf.Rect(box), pymupdf.Rect(region)
    return (a & b).get_area() / max(a.get_area(), 1e-9)


def build_metadata():
    pages = read_json(EXTRACTED_DIR / 'extracted_text.json', 'pages')
    tables = read_json(TABLES_DIR / 'tables.json', 'tables')
    figures = read_json(FIGURES_DIR / 'figures_described.json', 'figures')
    formulas = read_json(EXTRACTED_DIR / 'formulas.json', 'formulas')
    examples = read_json(EXTRACTED_DIR / 'worked_examples.json', 'examples')
    if [p['page'] for p in pages] != list(range(1, 49)):
        raise ValueError('Unexpected page inventory')
    if list(map(len, (tables, figures, formulas, examples))) != [15, 18, 18, 10]:
        raise ValueError('Unexpected structured content inventory')
    if any(not f.get('description', '').strip() for f in figures):
        raise ValueError('Missing figure description; run Step 07')

    # Use bookmark titles to recognise real headings, not exercise numbers.
    with pymupdf.open(str(PDF_PATH)) as doc:
        toc = doc.get_toc()
        heights = {i: p.rect.height for i, p in enumerate(doc, 1)}
    chapters, headings = {}, {}
    chapter = None
    count = 0
    for level, title, page in toc:
        title = normalize(title)
        if level == 1:
            count += 1
            chapter = str(count) if count <= 9 else 'A'
            chapters[page] = f'{chapter} {title}'
            section_no = 0
        elif level == 2 and chapter and title != 'Exercises':
            section_no += 1
            number = f'{chapter}.{section_no}'
            headings[number] = f'{number} {title}'
    if len(chapters) != 10 or not headings:
        raise ValueError('Unexpected chapter bookmarks')

    # Exclude duplicated visual material from prose, but retain all
    # structured table/figure records separately below.
    visual_regions = defaultdict(list)
    for item in tables + figures:
        for key in ('bbox', 'caption_bbox'):
            if item.get(key):
                visual_regions[item['page']].append(item[key])

    records = []
    found_headings = set()
    section = ''
    chapter_title = ''
    for page in pages:
        n = page['page']
        if n < 5:  # front matter and contents are not answer evidence
            continue
        if n in chapters:
            chapter_title = chapters[n]
            section = chapter_title
        groups = []
        for block in sorted(page['blocks'], key=lambda b: (b['bbox'][1], b['bbox'][0])):
            raw = block['text'].strip()
            box = block['bbox']
            text = normalize(raw)
            if not text or box[3] < 40:
                continue
            if text.isdigit() and box[1] > heights[n] - 45:
                continue
            match = re.match(r'^((?:\d+|A)\.\d+)\s+', text)
            if match and headings.get(match.group(1)) == text:
                section = text
                found_headings.add(match.group(1))
                continue
            if text == 'Exercises':
                section = f'{chapter_title} — Exercises'
                continue
            if any(overlap_fraction(box, region) > 0.55 for region in visual_regions[n]):
                continue
            if not groups or groups[-1][0] != section:
                groups.append((section, []))
            groups[-1][1].append(block)

        for i, (name, blocks) in enumerate(groups, 1):
            text = '\n\n'.join(b['text'].strip() for b in blocks)
            if not text.strip():
                continue
            records.append({
                'id': f'text_p{n:02d}_{i:02d}', 'type': 'text', 'kind': 'prose',
                'page': n, 'section': name, 'label': '', 'text': text,
                'source_bboxes': [b['bbox'] for b in blocks],
                'indexable': not name.endswith('— Exercises'),
            })

    missing = set(headings) - found_headings
    if missing:
        raise ValueError(f'Section headings not found: {sorted(missing)}')

    # Keep original structured fields, including formulas, table cells,
    # figure paths and provenance. Standardise IDs and section titles.
    for kind, items in [('table', tables), ('figure', figures),
                        ('formula', formulas), ('worked_example', examples)]:
        for item in items:
            record = dict(item)
            original_section = item['section']
            section_number = original_section.split()[0]
            record['section'] = headings.get(section_number, original_section)
            record['original_section'] = original_section
            key = item.get('id') or item['label'].replace(' ', '_')
            record['id'] = f'{kind}_{key}'
            record['kind'] = kind
            # Formula and worked-example evidence is textual for citations.
            record['type'] = kind if kind in ('table', 'figure') else 'text'
            record['label'] = item.get('label') or ''
            record['indexable'] = True
            records.append(record)

    order = {'prose': 0, 'table': 1, 'figure': 2, 'formula': 3, 'worked_example': 4}
    records.sort(key=lambda r: (r['page'], order[r['kind']], r['id']))
    ids = set()
    for record in records:
        if record['id'] in ids:
            raise ValueError(f"Duplicate ID: {record['id']}")
        ids.add(record['id'])
        if not (record['text'].strip() and record['section'] and 5 <= record['page'] <= 48):
            raise ValueError(f"Invalid metadata: {record['id']}")
        record['source_pdf'] = PDF_PATH.name
    counts = dict(Counter(r['kind'] for r in records))
    for kind, expected in [('table', 15), ('figure', 18), ('formula', 18), ('worked_example', 10)]:
        assert counts[kind] == expected
    for label, page in [('Table A.1.1', 47), ('Table 3.5.1', 18), ('Figure 7.1.1', 33)]:
        assert any(r['label'] == label and r['page'] == page for r in records)
    assert any(r['id'] == 'formula_house_price' and r['page'] == 16 for r in records)
    assert any(r['section'] == '1.1 Defining Machine Learning' and r['page'] == 5 for r in records)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out = PROCESSED_DIR / 'unified_metadata.json'
    indexable = sum(r['indexable'] for r in records)
    result = {'pdf_name': PDF_PATH.name, 'total_records': len(records),
              'indexable_records': indexable, 'counts': counts, 'records': records}
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    print('Section headings matched:', len(found_headings))
    for kind, count in counts.items():
        print(f'{kind}: {count}')
    print('Total records:', len(records))
    print('Indexable records:', indexable)
    print('Metadata Validation: PASS')
    print('Output:', out)


if __name__ == '__main__':
    build_metadata()
