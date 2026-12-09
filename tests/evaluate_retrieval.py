"""Step 13: Check source retrieval with natural-language development questions."""
from app.retriever import retrieve

# Expected sources are evaluation labels only. They are not passed to retrieval.
CASES = [
    ('text', 'What is machine learning?', 5, '1.1', 'prose', None),
    ('table', 'Which algorithms are slow to scale to big data?', 47, None, 'table', 'Table A.1.1'),
    ('table', 'Can ridge and lasso shrink coefficients exactly to zero?', 18, None, 'table', 'Table 3.5.1'),
    ('figure', 'If income is above 40k and the debt ratio is 0.5, does the loan get approved?', 33, None, 'figure', 'Figure 7.1.1'),
    ('figure', 'Which classifier has the higher AUC in the ROC curve comparison?', 27, None, 'figure', 'Figure 5.3.1'),
    ('formula', 'Predict the house price for an area of 70 square metres and age of 5 years.', 16, None, 'formula', None),
    ('formula', 'What is the sigmoid output when z equals zero?', 20, None, 'formula', None),
    ('example', 'How does the medical test worked example illustrate Bayes theorem?', 11, None, 'worked_example', None),
]


def matches(hit, page, section, kind, label):
    return (hit['page'] == page and hit['kind'] == kind
            and (section is None or hit['section'].startswith(section + ' '))
            and (label is None or hit['label'] == label))


def main():
    ranks = []
    for category, question, page, section, kind, label in CASES:
        hits = retrieve(question, top_k=6)
        rank = next((h['rank'] for h in hits if matches(h, page, section, kind, label)
                     and (category != 'formula' or (h['parent_id'] == ('formula_house_price' if page == 16 else 'formula_4.1.1')))), None)
        ranks.append(rank)
        print(f"\n[{category}] {question}")
        print(f"Expected: page {page}, {kind}, {label or section or '-'}")
        print('Result:', f'PASS (rank {rank})' if rank else 'MISS')
        for h in hits:
            print(f"  #{h['rank']} | p{h['page']} | {h['kind']} | {h['label'] or h['section']} | {h['dense_score']:.3f}")
    n = len(ranks)
    print('\nRETRIEVAL EVALUATION SUMMARY')
    print(f'Top-1 hit rate: {sum(r == 1 for r in ranks)}/{n}')
    print(f'Top-3 hit rate: {sum(r is not None and r <= 3 for r in ranks)}/{n}')
    print(f'Top-6 hit rate: {sum(r is not None for r in ranks)}/{n}')
    print(f'MRR@6: {sum(1/r for r in ranks if r is not None)/n:.4f}')
    print('Note: development retrieval tests only; not final chatbot accuracy.')
    try:
        retrieve('   ')
    except ValueError:
        print('Empty question rejection: PASS')
    else:
        raise AssertionError('Empty question was accepted')


if __name__ == '__main__':
    main()
