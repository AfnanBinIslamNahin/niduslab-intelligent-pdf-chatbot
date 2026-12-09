import json
import pymupdf
from app.config import PDF_PATH, EXTRACTED_DIR

# (id, PDF page, section, source block prefixes, normalized formula)
FORMULA_SPECS = [
    ('2.2.1', 11, '2.2 Probability and Uncertainty',
     ['P(hypothesis | evidence)', 'P(evidence)'],
     'P(H|E) = P(E|H) * P(H) / P(E)'),
    ('2.3.1', 13, '2.3 Optimisation', ['new weights ='],
     'w_new = w_old - learning_rate * gradient'),
    ('3.1.1', 15, '3.1 The Linear Model', ['predicted value ='],
     'prediction = intercept + weight * feature'),
    ('4.1.1', 20, '4.1 Logistic Regression', ['sigmoid(z) ='],
     'sigmoid(z) = 1 / (1 + exp(-z))'),
    ('dot_product', 10, '2.1 Representing Data', ['Dot product.'],
     'dot(a,b) = sum(a_i * b_i)'),
    ('expected_value', 11, '2.2 Probability and Uncertainty', ['Expected value.'],
     'E[X] = sum(x_i * p_i) for discrete X'),
    ('variance', 11, '2.2 Probability and Uncertainty', ['Variance and standard deviation.'],
     'variance = E[(X - E[X])**2]; std = sqrt(variance)'),
    ('residual_mse', 15, '3.2 Fitting by Least Squares', ['Residual.', 'Mean squared error.'],
     'residual = actual - predicted; MSE = mean(residual**2)'),
    ('rmse_mae', 18, '3.6 Measuring Regression Quality', ['RMSE and MAE.'],
     'RMSE = sqrt(MSE); MAE = mean(abs(residual))'),
    ('house_price', 16, '3.2 Fitting by Least Squares', ['A model for house prices'],
     'price_in_thousands = 40 + 2.1 * area_m2 - 1.5 * age_years'),
    ('odds', 20, '4.1 Logistic Regression', ['Odds and log-odds.'],
     'odds = p / (1-p); log_odds = ln(odds)'),
    ('classification_metrics', 26, '5.3 Measuring Classification Performance', ['Accuracy (TP + TN)'],
     'accuracy = (TP+TN)/(TP+TN+FP+FN); precision = TP/(TP+FP); recall = TP/(TP+FN); specificity = TN/(TN+FP); F1 = 2*precision*recall/(precision+recall)'),
    ('knn_vote', 30, '6.1 k-Nearest Neighbours', ['A bank stores past customers'],
     'vote_fraction = votes_for_class / k'),
    ('information_gain', 34, '7.1 Decision Trees', ['Definition 7.1.2'],
     'gain = parent_impurity - sum(child_size/parent_size * child_impurity)'),
    ('neuron', 38, '8.1 From Neurons to Networks', ['Definition 8.1.1'],
     'output = activation(sum(w_i*x_i) + bias)'),
    ('network_parameters', 39, '8.1 From Neurons to Networks', ['Figure 8.1.1.'],
     'weights = 3*4 + 4*4 + 4*2; biases = 4+4+2; total = 46'),
    ('relu', 39, '8.2 Activation Functions', ['ReLU.'],
     'ReLU(z) = max(0,z)'),
    ('centroid_inertia', 43, '9.1 Clustering', ['Centroid.', 'Within-cluster sum of squares.'],
     'centroid = mean(points_in_cluster); inertia = sum(squared_distance_to_assigned_centroid)')
]

EXAMPLE_SECTIONS = {
    11: '2.2 Probability and Uncertainty',
    16: '3.2 Fitting by Least Squares',
    21: '4.2 Training a Classifier',
    22: '4.3 More Than Two Classes',
    26: '5.3 Measuring Classification Performance',
    30: '6.1 k-Nearest Neighbours',
    31: '6.2 Naïve Bayes',
    40: '8.3 How Networks Learn',
    44: '9.1 Clustering',
    45: '9.3 Dimensionality Reduction'
}

def blocks(page):
    return [b for b in page.get_text('blocks', sort=True)
            if b[6] == 0 and b[4].strip()]

def normalize(text):
    return ' '.join(text.split())

def source_fields(selected):
    return {
        'source_text': '\n'.join(b[4].strip() for b in selected),
        'source_bboxes': [[round(float(v), 2) for v in b[:4]] for b in selected]
    }

def extract_formulas():
    EXTRACTED_DIR.mkdir(parents=True, exist_ok=True)
    formulas, examples = [], []
    with pymupdf.open(str(PDF_PATH)) as doc:
        if len(doc) != 48:
            raise ValueError('Unexpected reference PDF page count')
        for formula_id, page, section, prefixes, formula in FORMULA_SPECS:
            selected = []
            for prefix in prefixes:
                matches = [b for b in blocks(doc[page-1])
                           if normalize(b[4]).startswith(prefix)]
                if len(matches) != 1:
                    raise ValueError(f'{formula_id}: source not uniquely found: {prefix}')
                selected.append(matches[0])
            source = source_fields(selected)
            numbered = formula_id[0].isdigit()
            formulas.append({
                'id': formula_id, 'type': 'formula', 'label': '',
                'equation_number': formula_id if numbered else '',
                'section': section, 'page': page, 'formula': formula,
                'method': 'normalized_equation' if numbered else 'derived_from_book_description',
                **source,
                'text': f'{section}\n{formula}\n\nBook evidence:\n{source["source_text"]}'
            })
            print(f'Formula: {formula_id} | PDF page {page}')
        for page, pdf_page in enumerate(doc, start=1):
            page_blocks = blocks(pdf_page)
            for i, block in enumerate(page_blocks):
                if not block[4].strip().startswith('Worked Example:'):
                    continue
                body = page_blocks[i+1]
                if page not in EXAMPLE_SECTIONS or body[1] <= block[1]:
                    raise ValueError(f'Unexpected worked example on page {page}')
                source = source_fields([block, body])
                examples.append({
                    'id': f'example_{page}', 'type': 'text', 'label': '',
                    'kind': 'worked_example', 'section': EXAMPLE_SECTIONS[page],
                    'page': page, 'title': normalize(block[4]), **source,
                    'text': source['source_text']
                })
                print(f'Example: {normalize(block[4])} | PDF page {page}')
    assert len(formulas) == 18
    assert sum(bool(f['equation_number']) for f in formulas) == 4
    assert len(examples) == 10
    assert {e['page'] for e in examples} == set(EXAMPLE_SECTIONS)
    for name, key, records in [('formulas.json', 'formulas', formulas),
                                ('worked_examples.json', 'examples', examples)]:
        (EXTRACTED_DIR / name).write_text(json.dumps({key: records}, indent=2, ensure_ascii=False), encoding='utf-8')
    print('\nNumbered Equations: 4')
    print('Formula Records:', len(formulas))
    print('Worked Examples:', len(examples))
    print('Formula Extraction Completed Successfully!')

if __name__ == '__main__':
    extract_formulas()
