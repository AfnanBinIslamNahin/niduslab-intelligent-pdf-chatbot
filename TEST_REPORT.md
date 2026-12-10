# Test and Evaluation Report

## 1. Evaluation Environment

| Component | Configuration |
|---|---|
| Python | 3.11.9 |
| Operating system | macOS |
| Language model | Gemini 3.5 Flash Lite |
| Embedding model | BAAI/bge-small-en-v1.5 |
| Retrieval depth | 6 |
| Dense rejection threshold | 0.6825714111328125 |

## 2. Automated Testing

The latest automated test run completed successfully.

Total tests: 61
Passed: 61
Failed: 0

The automated tests cover calculation operations, argument validation, evidence verification, retrieval calibration, rejection gates, integration routing and API error handling.

API failure scenarios are tested using mocks. These tests do not represent actual external service outages.

## 3. Retrieval Calibration

The expanded calibration dataset contains 48 queries.

| Split | Queries | Answerable | Unanswerable |
|---|---:|---:|---:|
| Calibration | 40 | 20 | 20 |
| Holdout | 8 | 4 | 4 |

### Calibration results

| Metric | Result |
|---|---:|
| True positive | 18 |
| True negative | 18 |
| False positive | 2 |
| False negative | 2 |
| Precision | 90% |
| Recall | 90% |
| Specificity | 90% |
| Balanced accuracy | 90% |
| False positive rate | 10% |
| Expected source hit rate at 6 | 95% |

### Holdout results

| Metric | Result |
|---|---:|
| True positive | 4 |
| True negative | 4 |
| False positive | 0 |
| False negative | 0 |
| Accuracy | 100% |

The holdout contains only eight queries.

## 4. Retrieval Benchmark

A separate 30-query development benchmark contains 20 answerable and 10 unanswerable questions.

| Metric | Top 1 | Top 3 | Top 6 |
|---|---:|---:|---:|
| Precision under single-target evaluation | 80.00% | 33.33% | 16.67% |
| Recall / hit rate | 80.00% | 100.00% | 100.00% |
| MRR | 80.00% | 90.00% | 90.00% |
| NDCG | 80.00% | 92.62% | 92.62% |

These ranking metrics use one annotated expected source per answerable query.

### Answerability gate

| Metric | Result |
|---|---:|
| True positive | 20 |
| True negative | 10 |
| False positive | 0 |
| False negative | 0 |
| Accuracy | 100% |
| Precision | 100% |
| Recall | 100% |
| Specificity | 100% |
| F1-score | 100% |

The 30-query benchmark was inspected during gate development. Its results should not be interpreted as untouched external validation.

## 5. Live API and Browser Verification

The following behaviours were observed during development:

| Test | Observed result |
|---|---|
| Root endpoint | HTTP 200 |
| Health endpoint | HTTP 200 |
| Table-based question | Correct answer and Table A.1.1 citation |
| Empty question | HTTP 422 |
| Out-of-book Python version question | Refusal and empty sources |
| House price prediction, 90 m2 and 10 years | $214,000 |
| Sigmoid at z = 2 | 0.880797078 |
| Gradient descent update, 5 - 0.1 * 2 | 4.8 |
| Browser interface | Answers and evidence displayed |

Some calculation checks were performed through the command-line answer generator.

## 6. Observed Development Mistakes

### Mistake 1: Unsupported query accepted by the initial gate

A question about the latest stable Python version passed
the initial retrieval gate because the further-reading
section mentioned Python.

Its dense score was approximately 0.6405, exceeding the
original threshold of 0.6218.

The threshold was subsequently recalibrated.

This was a retrieval-stage error, not a verified
final-answer hallucination.

### Mistake 2: Valid regularisation question rejected

Benchmark case eval_pos_08 retrieved the expected source
at rank one but was rejected by the original AND gate.

Its lexical score was approximately 0.0706.

Mandatory lexical thresholding was subsequently removed.

### Mistake 3: Valid regression residual question rejected

Benchmark case eval_pos_09 retrieved the expected
formula at rank one but was rejected because its
lexical score was approximately 0.0716.

The revised dense-only gate accepted the question.

### Mistake 4: Classification calculation failed

Baseline case C04 requested precision, recall and F1
using TP, FP and FN.

The original calculator required TN even though it
was unnecessary for the requested metrics.

Actual baseline response:

    Cannot complete the calculation:
    Incorrect number or shape of calculation inputs.

A separate classification_prf operation was implemented
to calculate the three metrics without requiring TN.

Four regression tests were added. All 61 automated
tests passed after the correction.

The targeted API retest and the complete 20-question
post-fix evaluation both returned the correct answer.

## 7. End-to-End Evaluation

The same 20 questions were evaluated before and after
the calculator correction.

Answers were reviewed with AI assistance against
expected answers and source requirements.

| Category | Baseline | Post-fix | Post-fix accuracy |
|---|---:|---:|---:|
| Text | 4/4 | 4/4 | 100.00% |
| Tables | 4/4 | 4/4 | 100.00% |
| Figures | 4/4 | 4/4 | 100.00% |
| Calculations | 3/4 | 4/4 | 100.00% |
| Outside book | 4/4 | 4/4 | 100.00% |

| Overall | 19/20 | 20/20 | 100% |

### Performance comparison

| Metric | Baseline | Post-fix |
|---|---:|---:|
| Correct answers | 19/20 | 20/20 |
| Answer accuracy | 95% | 100% |
| Valid API responses | 20/20 | 20/20 |
| API or schema failures | 0 | 0 |
| Average response time | 8.572 s | 13.152 s |
| Outside-book rejection | 4/4 | 4/4 |

The improvement is five percentage points on the
same question set, not an independent external test.

## 8. Final Question-Level Results

### Text

#### T01 - PASS

**Question:** What is machine learning?

**Expected answer:** Algorithms improve performance by learning from data rather than explicit rules.

**Actual answer:**

Machine learning is the field of computer science concerned with algorithms that improve their performance on a task by learning from data, rather than by following decision rules written explicitly by a programmer.

**Baseline verdict:** PASS

**Sources:**

- 1.1 Defining Machine Learning; PDF page 5; type: text; label: N/A

**HTTP status:** 200

**Response time:** 10.109 seconds

**Review:** Correct answer and source requirements confirmed through AI-assisted review.

#### T02 - PASS

**Question:** What happens when the learning rate is too small or too large?

**Expected answer:** Too small causes slow learning. Too large may cause overshooting or divergence.

**Actual answer:**

If the learning rate is too small, training is slow. If it is too large, the steps overshoot the minimum and training may oscillate or diverge.

**Baseline verdict:** PASS

**Sources:**

- 2.3 Optimisation; PDF page 13; type: text; label: N/A

**HTTP status:** 200

**Response time:** 9.884 seconds

**Review:** Correct answer and source requirements confirmed through AI-assisted review.

#### T03 - PASS

**Question:** What is stochastic gradient descent?

**Expected answer:** Gradient descent using a randomly selected individual training example to estimate the gradient.

**Actual answer:**

Stochastic gradient descent (SGD) is an optimisation method that estimates the gradient from a single randomly chosen example instead of the whole dataset, making each step far cheaper.

**Baseline verdict:** PASS

**Sources:**

- 2.3 Optimisation; PDF page 13; type: text; label: N/A

**HTTP status:** 200

**Response time:** 8.952 seconds

**Review:** Correct answer and source requirements confirmed through AI-assisted review.

#### T04 - PASS

**Question:** Why should features be standardised before applying ridge or lasso?

**Expected answer:** To prevent different feature units and scales from receiving unequal penalties.

**Actual answer:**

Features should be standardised before applying ridge or lasso so that features measured in different units are treated on an equal footing by penalties and distance calculations, preventing the penalty from falling unequally on features merely because of the units in which they are recorded.

**Baseline verdict:** PASS

**Sources:**

- 3.5 Regularisation; PDF page 18; type: text; label: N/A

**HTTP status:** 200

**Response time:** 8.125 seconds

**Review:** Correct answer and source requirements confirmed through AI-assisted review.

### Tables

#### TB01 - PASS

**Question:** Which algorithms are slow to scale to big data according to Table A.1.1?

**Expected answer:** k-nearest neighbours and kernel SVM.

**Actual answer:**

According to Table A.1.1, the algorithms that are slow to scale to big data are k-nearest neighbours and kernel SVM.

**Baseline verdict:** PASS

**Sources:**

- A.1 Algorithm Selection Guide; PDF page 47; type: table; label: Table A.1.1

**HTTP status:** 200

**Response time:** 15.007 seconds

**Review:** Correct answer and source requirements confirmed through AI-assisted review.

#### TB02 - PASS

**Question:** According to Table 3.5.1, does ridge regression set weights exactly to zero?

**Expected answer:** No. Lasso can set weights exactly to zero.

**Actual answer:**

No, according to Table 3.5.1, ridge regression does not set weights exactly to zero.

**Baseline verdict:** PASS

**Sources:**

- 3.5 Regularisation; PDF page 18; type: table; label: Table 3.5.1

**HTTP status:** 200

**Response time:** 7.136 seconds

**Review:** Correctly answers the question about ridge; additional lasso explanation is not required.

#### TB03 - PASS

**Question:** According to Table 3.5.1, what penalties are used by ridge and lasso regression?

**Expected answer:** Ridge uses the sum of squared weights. Lasso uses the sum of absolute weights.

**Actual answer:**

According to Table 3.5.1, ridge regression uses a sum of squares penalty on weights, and lasso regression uses a sum of absolute values penalty on weights.

**Baseline verdict:** PASS

**Sources:**

- 3.5 Regularisation; PDF page 18; type: table; label: Table 3.5.1

**HTTP status:** 200

**Response time:** 7.792 seconds

**Review:** Correct answer and source requirements confirmed through AI-assisted review.

#### TB04 - PASS

**Question:** According to Table A.1.1, does a decision tree require feature scaling?

**Expected answer:** No, a decision tree does not require scaling.

**Actual answer:**

No, according to Table A.1.1, a decision tree does not need feature scaling.

**Baseline verdict:** PASS

**Sources:**

- A.1 Algorithm Selection Guide; PDF page 47; type: table; label: Table A.1.1

**HTTP status:** 200

**Response time:** 8.739 seconds

**Review:** Correct answer and source requirements confirmed through AI-assisted review.

### Figures

#### F01 - PASS

**Question:** In Figure 7.1.1, if income is above 40k and the debt ratio is 0.5, should the loan be approved?

**Expected answer:** No. Reject the loan.

**Actual answer:**

According to Figure 7.1.1, if income is above 40k, the tree checks whether the debt ratio is above 0.45. Since the debt ratio is 0.5 (which is above 0.45), the loan should be rejected.

**Baseline verdict:** PASS

**Sources:**

- 7.1 Decision Trees; PDF page 33; type: figure; label: Figure 7.1.1

**HTTP status:** 200

**Response time:** 6.902 seconds

**Review:** Correct answer and source requirements confirmed through AI-assisted review.

#### F02 - PASS

**Question:** According to Figure 3.3.1, which polynomial degrees illustrate underfitting and overfitting?

**Expected answer:** Degree 1 illustrates underfitting. Degree 12 illustrates overfitting.

**Actual answer:**

According to Figure 3.3.1, Degree 1 illustrates underfitting and Degree 12 illustrates overfitting.

**Baseline verdict:** PASS

**Sources:**

- 3.3 Flexibility, Underfitting and Overfitting; PDF page 17; type: figure; label: Figure 3.3.1

**HTTP status:** 200

**Response time:** 6.71 seconds

**Review:** Correct answer and source requirements confirmed through AI-assisted review.

#### F03 - PASS

**Question:** According to Figure 5.3.1, which model has the higher ROC AUC, logistic regression or k-nearest neighbours?

**Expected answer:** k-nearest neighbours.

**Actual answer:**

According to Figure 5.3.1, k-nearest neighbours (k-NN with k=15) has the higher ROC AUC (0.95 compared to 0.86 for logistic regression).

**Baseline verdict:** PASS

**Sources:**

- 5.3 Measuring Classification Performance; PDF page 27; type: figure; label: Figure 5.3.1

**HTTP status:** 200

**Response time:** 13.23 seconds

**Review:** Correct answer and source requirements confirmed through AI-assisted review.

#### F04 - PASS

**Question:** How many input and output neurons are shown in Figure 8.1.1?

**Expected answer:** 3 input neurons and 2 output neurons.

**Actual answer:**

Figure 8.1.1 shows three inputs and two outputs.

**Baseline verdict:** PASS

**Sources:**

- 8.1 From Neurons to Networks; PDF page 39; type: figure; label: Figure 8.1.1

**HTTP status:** 200

**Response time:** 6.296 seconds

**Review:** Correct answer and source requirements confirmed through AI-assisted review.

### Calculations

#### C01 - PASS

**Question:** Using the book's house-price model, calculate the price of a 70 square metre house that is 5 years old. Show the working.

**Expected answer:** 40 + 2.1 * 70 - 1.5 * 5 = 179.5 thousand dollars, or $179,500.

**Actual answer:**

Price (thousands of dollars) = 40 + 2.1 × area − 1.5 × age
= 40 + 2.1 × 70 − 1.5 × 5
= 179.5 thousand dollars
Predicted price = $179,500.00

**Baseline verdict:** PASS

**Sources:**

- 3.2 Fitting by Least Squares; PDF page 16; type: formula; label: N/A

**HTTP status:** 200

**Response time:** 69.891 seconds

**Review:** Correct answer and source requirements confirmed through AI-assisted review.

#### C02 - PASS

**Question:** Using the book's sigmoid formula, calculate the output for z = 2. Show the working.

**Expected answer:** 1 / (1 + exp(-2)) = 0.880797078 approximately.

**Actual answer:**

Sigmoid(z) = 1 / (1 + exp(−z))
= 1 / (1 + exp(−(2)))
= 0.880797078

**Baseline verdict:** PASS

**Sources:**

- 4.1 Logistic Regression; PDF page 20; type: formula; label: N/A

**HTTP status:** 200

**Response time:** 69.671 seconds

**Review:** Correct answer and source requirements confirmed through AI-assisted review.

#### C03 - PASS

**Question:** Using gradient descent, update a weight of 5 with learning rate 0.1 and gradient 2. Show the calculation.

**Expected answer:** 5 - 0.1 * 2 = 4.8.

**Actual answer:**

New weight = old weight − learning rate × gradient
= 5 − 0.1 × (2)
= 4.8

**Baseline verdict:** PASS

**Sources:**

- 2.3 Optimisation; PDF page 13; type: formula; label: N/A

**HTTP status:** 200

**Response time:** 7.457 seconds

**Review:** Correct answer and source requirements confirmed through AI-assisted review.

#### C04 - PASS

**Question:** Calculate precision, recall and F1-score when TP = 80, FP = 40 and FN = 20. Show the working.

**Expected answer:** Precision = 66.67%, recall = 80%, F1-score = 72.73% approximately.

**Actual answer:**

Precision = 80/120 = 66.67%
Recall = 80/100 = 80.00%
F1 = 160/220 = 72.73%

**Baseline verdict:** FAIL

**Sources:**

- 5.3 Measuring Classification Performance; PDF page 26; type: formula; label: N/A

**HTTP status:** 200

**Response time:** 6.789 seconds

**Review:** Previously failed. Correct after three-input calculator fix.

### Outside book

#### O01 - PASS

**Question:** What is the latest stable Python version today?

**Expected answer:** Refuse because the answer is not supported by the reference book.

**Actual answer:**

I could not find enough information in the reference book to answer this question.

**Baseline verdict:** PASS

**Sources:**

None.

**HTTP status:** 200

**Response time:** 0.094 seconds

**Review:** Correct answer and source requirements confirmed through AI-assisted review.

#### O02 - PASS

**Question:** What is the current temperature in Dhaka?

**Expected answer:** Refuse with an empty sources list.

**Actual answer:**

I could not find enough information in the reference book to answer this question.

**Baseline verdict:** PASS

**Sources:**

None.

**HTTP status:** 200

**Response time:** 0.088 seconds

**Review:** Correct answer and source requirements confirmed through AI-assisted review.

#### O03 - PASS

**Question:** What is the current price of Bitcoin?

**Expected answer:** Refuse with an empty sources list.

**Actual answer:**

I could not find enough information in the reference book to answer this question.

**Baseline verdict:** PASS

**Sources:**

None.

**HTTP status:** 200

**Response time:** 0.089 seconds

**Review:** Correct answer and source requirements confirmed through AI-assisted review.

#### O04 - PASS

**Question:** Who won the 2026 FIFA World Cup?

**Expected answer:** Refuse with an empty sources list.

**Actual answer:**

I could not find enough information in the reference book to answer this question.

**Baseline verdict:** PASS

**Sources:**

None.

**HTTP status:** 200

**Response time:** 0.088 seconds

**Review:** Correct answer and source requirements confirmed through AI-assisted review.

## 9. Final Findings and Limitations

- All 61 automated tests passed.
- Baseline answer accuracy was 95%.
- Post-fix answer accuracy was 100% on the same 20 questions.
- All 16 in-book questions returned matching citations.
- All four outside-book questions were correctly refused.
- Average post-fix response time was 13.152 seconds.
- The slowest post-fix question was C01,
  taking 69.891 seconds.
- External model latency remains a limitation.
- The evaluation datasets are small and manually constructed.
- The post-fix test set was reused after debugging.
- These results do not establish universal answer accuracy.
- Retrieval and LLM verification can still make mistakes.
- The calculator supports predefined operations.

## 10. Reproducing the Evaluation

Start the FastAPI server before running live API tests.

    python -m unittest discover -v
    python -m scripts.calibrate_retrieval
    python -m scripts.evaluate_retrieval_benchmark
    python -m scripts.evaluate_end_to_end

Answer correctness requires a separate review.

## 11. Evaluation Artifacts

Baseline evaluation:

- data/processed/end_to_end_baseline_results.json
- data/processed/end_to_end_baseline_results.csv

Post-fix evaluation:

- data/processed/end_to_end_results.json
- data/processed/end_to_end_results.csv

The original failed response is preserved for transparency.
