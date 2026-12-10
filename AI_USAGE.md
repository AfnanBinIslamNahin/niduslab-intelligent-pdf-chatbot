# AI Usage Disclosure

## 1. AI Tools Used

### ChatGPT

ChatGPT was used extensively as an AI-assisted development tool for this assessment.

Its contributions included:

- Project planning and development roadmap
- Python code drafting
- PDF extraction approaches
- Figure description drafting
- Metadata and chunking design
- Embedding and retrieval implementation
- Calculation engine implementation
- Gemini integration
- Evidence verification
- FastAPI implementation
- Automated test drafting
- Debugging assistance
- Frontend development
- Documentation drafting

### Gemini

Gemini is the language model integrated into the application.

It is used at runtime for evidence-grounded answer generation, calculation planning and second-pass factual verification.

## 2. AI and Developer Contributions

AI generated substantial portions of the initial implementation and test code.

My contributions included:

- Setting up the local Python development environment
- Creating and maintaining the GitHub repository
- Organizing project files
- Configuring dependencies and environment variables
- Integrating the generated code
- Running PDF extraction and indexing pipelines
- Executing automated and live tests
- Inspecting terminal errors and evaluation outputs
- Applying and validating debugging changes
- Testing the browser interface
- Reviewing results and managing Git commits

The implementation was developed incrementally rather than accepted as an untested single AI-generated output.

## 3. AI-Suggested Approach That Was Not Retained

An earlier AI-assisted approach required both dense and lexical retrieval scores to exceed separate thresholds.

Benchmark testing showed that this combined AND gate incorrectly rejected valid questions about regularisation and regression residuals, even though their expected evidence was retrieved at rank one.

The project therefore replaced mandatory lexical thresholding with a recalibrated dense-only rejection gate.

Lexical retrieval remains part of hybrid ranking.

## 4. An AI-Assisted Implementation Mistake

After introducing second-pass evidence verification, an existing calculator regression test failed.

The test expected a synthetic answer to pass unchanged, but it was not correctly isolated from the newly introduced verifier.

The problem was identified when the automated test suite reported a failure.

The test was corrected by supplying consistent synthetic evidence and injecting a deterministic verifier stub.

The calculator and verification regression tests then passed.

This demonstrated the importance of rerunning existing tests after introducing new dependencies or verification stages.

## 5. Verification and Responsibility

AI-generated code was not assumed to be correct.

The implementation was tested through:

- Automated unit and integration tests
- PDF extraction inventory checks
- Retrieval calibration
- Retrieval benchmark evaluation
- Numerical calculation checks
- Live FastAPI requests
- Browser interface testing

The evaluation reports distinguish observed results from expected behaviour.

## 6. AI Usage Limitations

AI-assisted development can introduce implementation mistakes, inaccurate assumptions and incomplete test coverage.

Saved visual descriptions may omit information.

LLM-based verification cannot guarantee complete hallucination prevention.

These limitations are acknowledged rather than hidden.

I take responsibility for reviewing, understanding and explaining the submitted implementation.

## 7. Additional End-to-End Testing Finding

The AI-assisted calculator initially required all
four confusion-matrix counts.

The baseline live API evaluation revealed a failure
when only TP, FP and FN were supplied.

With ChatGPT assistance, the developer integrated
a separate three-input calculation operation and
four regression tests.

The developer reran all 61 automated tests and the
complete 20-question live API evaluation.

The baseline achieved 95% accuracy and the
post-fix run achieved 100% on the same questions.

The answers were reviewed with AI assistance.

The original failure was retained in the test report.
