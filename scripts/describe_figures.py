
import json

from app.config import FIGURES_DIR


# AI-assisted descriptions prepared by inspecting
# the reference PDF figures, captions and labels.
#
# These descriptions are specific to
# Machine_Learning_Essentials.pdf.

FIGURE_DESCRIPTIONS = {

    "Figure 1.5.1": (
        "An iterative machine learning workflow diagram. "
        "The process begins with defining the problem, "
        "collecting and cleaning data, engineering features, "
        "and training the model. The model is evaluated on "
        "the validation set and hyperparameters are tuned. "
        "Training and validation can be repeated. "
        "The final test set is checked only after tuning "
        "is complete. The model is then deployed and monitored. "
        "New data can restart the workflow."
    ),

    "Figure 2.2.1": (
        "The left panel compares three univariate Gaussian "
        "distributions: mean 0 and standard deviation 1; "
        "mean 0 and standard deviation 2; and mean 2 "
        "and standard deviation 0.7. "
        "The distribution with standard deviation 2 "
        "is wider and flatter. The distribution with "
        "mean 2 is shifted to the right and has "
        "a narrower, higher peak. "
        "The right panel shows a bivariate Gaussian "
        "with correlation coefficient 0.7. "
        "Its elliptical contours slope upward, "
        "indicating positive correlation."
    ),

    "Figure 2.3.1": (
        "Two gradient descent trajectories on a narrow "
        "elliptical objective-function valley. "
        "The horizontal axis is weight w1 and the vertical "
        "axis is weight w2. "
        "With learning rate 0.1, the trajectory approaches "
        "the minimum smoothly. "
        "With learning rate 0.6, the trajectory overshoots "
        "and zig-zags across the valley. "
        "The star represents the objective minimum."
    ),

    "Figure 3.2.1": (
        "A scatter plot of 30 noisy observations with "
        "a fitted least-squares regression line. "
        "The horizontal axis is feature x and the "
        "vertical axis is target y. "
        "The fitted equation is y_hat = 1.91*x + 3.43. "
        "The slope is 1.91 and the intercept is 3.43. "
        "Dotted vertical segments show residuals between "
        "observations and predictions. Least squares "
        "minimises the sum of squared residuals."
    ),

    "Figure 3.3.1": (
        "Three polynomial regression models are fitted "
        "to noisy observations. "
        "Degree 1 underfits because a straight line "
        "cannot capture the underlying curved pattern. "
        "Degree 3 provides a good fit. "
        "Degree 12 overfits, closely following training "
        "observations while oscillating between them. "
        "The dashed curve represents the true underlying "
        "pattern."
    ),

    "Figure 3.4.1": (
        "A bias-variance trade-off graph. "
        "The horizontal axis represents model complexity "
        "and the vertical axis represents error. "
        "Squared bias decreases as complexity increases. "
        "Variance increases with complexity. "
        "Irreducible noise remains constant. "
        "Expected test error is lowest at an intermediate "
        "complexity, the sweet spot. "
        "Very simple models have high bias, while highly "
        "complex models have high variance."
    ),

    "Figure 4.1.1": (
        "The left panel shows the S-shaped sigmoid function "
        "sigma(z) = 1 / (1 + exp(-z)). "
        "It approaches zero for large negative inputs "
        "and one for large positive inputs. "
        "At z = 0, the output is exactly 0.5. "
        "The right panel shows logistic regression "
        "probabilities for two groups of data points. "
        "The black straight decision boundary corresponds "
        "to a class-1 probability of 0.5."
    ),

    "Figure 5.2.1": (
        "A five-fold cross-validation diagram with five "
        "rounds. In each round, one fold is used for "
        "validation and the remaining four folds "
        "are used for training. "
        "The validation fold moves from the first fold "
        "to the fifth fold over successive rounds. "
        "Every example is used for validation exactly once. "
        "The final cross-validation score is the average "
        "of the five validation scores."
    ),

    "Figure 5.3.1": (
        "ROC curves compare logistic regression and "
        "k-nearest neighbours on the same test data. "
        "The horizontal axis is false positive rate "
        "and the vertical axis is true positive rate. "
        "Logistic regression has an AUC of 0.86. "
        "The k-NN classifier with k = 15 has an AUC "
        "of 0.95 and the higher ROC curve overall. "
        "The dashed diagonal represents random guessing. "
        "According to this figure, k-NN achieves "
        "the higher AUC."
    ),

    "Figure 5.5.1": (
        "Training and validation loss plotted against "
        "training epochs. Both losses decrease initially. "
        "Training loss continues to decrease while "
        "validation loss eventually stops improving "
        "and begins to increase slightly. "
        "A vertical dashed line marks the early stopping "
        "point, approximately epoch 75. "
        "The widening gap between training and validation "
        "loss indicates overfitting."
    ),

    "Figure 6.1.1": (
        "Three k-nearest neighbours decision-region plots "
        "for two interleaved crescent-shaped classes. "
        "With k = 1, the boundary is irregular and overfits "
        "individual training observations. "
        "With k = 15, the boundary is smoother and captures "
        "the overall class structure. "
        "With k = 75, the boundary becomes excessively "
        "smooth and loses important local structure."
    ),

    "Figure 7.1.1": (
        "A two-level decision tree for loan approval. "
        "The root asks whether income is above 40k. "
        "If income is not above 40k, the tree asks "
        "whether the applicant has a guarantor. "
        "If the applicant has a guarantor, approve the loan; "
        "otherwise reject the loan. "
        "If income is above 40k, the tree asks whether "
        "the debt ratio is above 0.45. "
        "If debt ratio is above 0.45, reject the loan; "
        "otherwise approve the loan. "
        "Every root-to-leaf path represents a decision rule."
    ),

    "Figure 7.1.2": (
        "A graph comparing three binary-class impurity "
        "measures: entropy in bits, twice the Gini impurity, "
        "and misclassification impurity. "
        "The horizontal axis is the proportion p "
        "of class 1. "
        "All three measures are zero at p = 0 and p = 1, "
        "where the group is pure. "
        "They reach their maximum at p = 0.5, "
        "where the two classes are equally represented. "
        "Entropy and scaled Gini peak at 1, while "
        "misclassification impurity peaks at 0.5."
    ),

    "Figure 7.3.1": (
        "The left panel shows a linear support vector "
        "machine separating two classes using a straight "
        "maximum-margin hyperplane. "
        "Dashed lines indicate the margin boundaries. "
        "Circled observations are support vectors. "
        "The right panel shows an RBF kernel SVM with "
        "a curved nonlinear decision boundary separating "
        "two interleaved crescent-shaped classes."
    ),

    "Figure 8.1.1": (
        "A fully connected neural network architecture. "
        "The network has three input units, "
        "a first hidden layer with four units, "
        "a second hidden layer with four units, "
        "and two output units. "
        "Each unit is connected to every unit in the "
        "following layer. "
        "There are 3*4 + 4*4 + 4*2 = 36 weights "
        "and 4 + 4 + 2 = 10 biases. "
        "The total number of trainable parameters is 46."
    ),

    "Figure 8.2.1": (
        "A comparison of four activation functions: "
        "sigmoid, tanh, ReLU and Leaky ReLU. "
        "Sigmoid has a smooth S-shaped curve between "
        "zero and one. "
        "Tanh has a smooth curve between minus one and one "
        "and passes through the origin. "
        "ReLU produces zero for negative inputs and "
        "increases linearly for positive inputs. "
        "Leaky ReLU retains a small nonzero negative slope "
        "for negative inputs."
    ),

    "Figure 9.1.1": (
        "Three panels illustrate k-means clustering "
        "with three clusters after one, two and ten "
        "iterations. "
        "Cross marks represent cluster centroids. "
        "Initially the centroids are poorly positioned. "
        "With repeated assignment and update steps, "
        "the centroids move towards the centres of "
        "the three groups. "
        "After ten iterations the groups are more "
        "clearly represented by the centroids."
    ),

    "Figure 9.3.1": (
        "The left panel illustrates principal component "
        "analysis on correlated two-dimensional data. "
        "PC1 follows the direction of greatest spread, "
        "while PC2 is perpendicular to PC1. "
        "The right panel is a scree plot showing individual "
        "and cumulative explained variance for 8-by-8 "
        "handwritten digit images with 64 components. "
        "Approximately 20 of the 64 components retain "
        "90 percent of the total variation."
    )
}


def describe_figures():

    input_path = FIGURES_DIR / "figures.json"

    if not input_path.is_file():

        raise FileNotFoundError(
            "figures.json not found. "
            "Run scripts.extract_figures first."
        )

    with input_path.open(
        encoding="utf-8"
    ) as file:

        data = json.load(file)

    figures = data["figures"]

    expected_labels = {
        figure["label"]
        for figure in figures
    }

    actual_labels = set(
        FIGURE_DESCRIPTIONS
    )

    if (
        len(figures) != 18
        or expected_labels != actual_labels
    ):

        raise ValueError(
            "Figure description inventory mismatch"
        )

    print("=" * 65)
    print("NIDUSLAB - FIGURE DESCRIPTION GENERATION")
    print("=" * 65)

    for figure in figures:

        label = figure["label"]

        description = FIGURE_DESCRIPTIONS[label]

        figure["description"] = description

        figure["description_status"] = "completed"

        figure["description_method"] = (
            "AI-assisted precomputed visual description"
        )

        # Combine visual meaning with original
        # caption and extracted figure text.

        figure["text"] = (
            f"{label}\n"
            f"Section: {figure['section']}\n"
            f"PDF Page: {figure['page']}\n\n"
            f"Caption: {figure['caption']}\n\n"
            f"Visual Description: {description}\n\n"
            f"Extracted Labels:\n"
            f"{figure['figure_text']}"
        )

        print(
            f"{label:16s} | "
            f"Page {figure['page']:02d} | "
            f"Words: {len(description.split()):3d} | "
            f"Completed"
        )

    completed_count = sum(
        f["description_status"] == "completed"
        for f in figures
    )

    result = {
        "pdf_name": data["pdf_name"],
        "total_figures": len(figures),
        "described_figures": completed_count,
        "description_method": (
            "AI-assisted precomputed descriptions"
        ),
        "figures": figures
    }

    output_path = (
        FIGURES_DIR / "figures_described.json"
    )

    output_path.write_text(
        json.dumps(
            result,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print("=" * 65)
    print("FIGURE DESCRIPTION SUMMARY")
    print("=" * 65)

    print("Total Figures:", len(figures))
    print("Described Figures:", completed_count)

    print(
        "Pending Figures:",
        len(figures) - completed_count
    )

    print("Vision API Required: No")
    print("Output:", output_path)

    print(
        "\nFigure Description Generation "
        "Completed Successfully!"
    )


if __name__ == "__main__":

    describe_figures()
