
import json
import shutil
from pathlib import Path


NOTEBOOK = Path(
    "notebooks/MSIS822_Phase1_Phase2.ipynb"
)

BACKUP = NOTEBOOK.with_suffix(".ipynb.bak")


def markdown_cell(text):

    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": text.strip().splitlines(keepends=True)
    }


def code_cell(text):

    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.strip().splitlines(keepends=True)
    }


with NOTEBOOK.open(encoding="utf-8") as file:

    notebook = json.load(file)


cells = notebook["cells"]

original_count = len(cells)


# Prevent duplicate Phase 4 sections

if any(
    "# Phase 4 – Advanced Model Development"
    in "".join(cell.get("source", []))
    for cell in cells
):

    raise RuntimeError(
        "Phase 4 already exists in the notebook."
    )


# Preserve the original notebook

if not BACKUP.exists():

    shutil.copy2(NOTEBOOK, BACKUP)


# Remove empty markdown cells and exact duplicates

cleaned = []
seen_markdown = set()

for cell in cells:

    source = "".join(
        cell.get("source", [])
    ).strip()

    if cell["cell_type"] == "markdown":

        if not source:

            continue

        if source in seen_markdown:

            continue

        seen_markdown.add(source)

    cleaned.append(cell)


cells = cleaned


# Phase 4 documentation

cells.append(markdown_cell("""
# Phase 4 – Advanced Model Development

## 4.1 Introduction

This phase extends the preliminary machine learning
experiments through assigned stylometric features,
extended feature representations, pretrained AraBERT
embeddings, hyperparameter tuning, and deep learning.

A total of 23 model-feature configurations were
included in the comprehensive evaluation.

Model selection was based on validation macro F1-score.
"""))


cells.append(code_cell("""
from pathlib import Path
import pandas as pd
from IPython.display import display, Image

root = Path.cwd()

if not (root / "reports").exists():
    root = root.parent

assert (root / "reports").exists()

results_dir = root / "reports" / "results"

comprehensive_dir = (
    root / "reports" / "comprehensive"
)

print("Project root:", root)
"""))


cells.append(markdown_cell("""
## 4.2 Assigned and Extended Feature Experiments

Five assigned stylometric features were investigated:

- Letter ratio.
- Short word ratio.
- Word frequency entropy.
- Double quotes count.
- Function words count.

Three feature representations were evaluated:

- Assigned features: 5 dimensions.
- Extended linguistic features: 12 dimensions.
- Extended hybrid features: 20,012 dimensions.

Nine additional model-feature configurations were
evaluated using Logistic Regression, Linear SVM,
Gaussian Naive Bayes, and Random Forest.
"""))


cells.append(code_cell("""
assigned_results = pd.read_csv(
    results_dir / "assigned_validation_results.csv"
)

display(
    assigned_results.sort_values(
        "f1_macro",
        ascending=False
    )
)
"""))


cells.append(markdown_cell("""
## 4.3 AraBERT Contextual Embeddings

Pretrained AraBERT was used to extract
768-dimensional contextual embeddings.

Three traditional classifiers were evaluated:

- Logistic Regression.
- Linear SVM.
- Gaussian Naive Bayes.

AraBERT was used as a feature extractor rather
than an end-to-end fine-tuned classifier.

The embedding extraction workflow is documented in
MSIS822_Phase4_BERT.ipynb.
"""))


cells.append(code_cell("""
bert_results = pd.read_csv(
    results_dir / "bert_validation_results.csv"
)

display(
    bert_results.sort_values(
        "f1_macro",
        ascending=False
    )
)
"""))


cells.append(markdown_cell("""
## 4.4 Hyperparameter Tuning

Linear SVM and Logistic Regression were optimized
using extended hybrid features.

The investigated C values were:

0.01, 0.1, 0.5, 1, 5, and 10.

The best validation configurations were:

- Linear SVM: C = 0.1.
- Logistic Regression: C = 5.

Hyperparameter selection was based on validation
macro F1-score.
"""))


cells.append(code_cell("""
tuning_results = pd.read_csv(
    results_dir / "hyperparameter_tuning_results.csv"
)

display(
    tuning_results.sort_values(
        "f1_macro",
        ascending=False
    )
)
"""))


cells.append(markdown_cell("""
## 4.5 Deep Learning: AraBERT + MLP

A Multilayer Perceptron neural network was trained
using pretrained AraBERT embeddings.

Architecture:

- Input: 768 features.
- Hidden layer 1: 256 neurons.
- Hidden layer 2: 128 neurons.
- Activation: ReLU.
- Optimizer: Adam.
- Learning rate: 0.001.
- Batch size: 128.
- Maximum epochs: 50.
- Early stopping patience: 7.

Balanced sample weights were used during training.

The best validation performance was achieved at
epoch 6, and training stopped at epoch 13.
"""))


cells.append(code_cell("""
mlp_history = pd.read_csv(
    results_dir / "mlp_training_history.csv"
)

mlp_validation = pd.read_csv(
    results_dir / "mlp_validation_results.csv"
)

display(mlp_history)
display(mlp_validation)
"""))


cells.append(code_cell("""
for name in [
    "mlp_training_loss.png",
    "mlp_validation_f1.png"
]:

    file = root / "reports" / "figures" / name

    assert file.exists(), file

    display(Image(filename=str(file)))
"""))


cells.append(markdown_cell("""
## 4.6 Comprehensive Model Evaluation

All 23 model-feature configurations were evaluated
using the same test partition of 6,375 texts.

Evaluation metrics included:

- Accuracy.
- Macro precision.
- Macro recall.
- Macro F1-score.
- ROC-AUC.
- Confusion matrices.

The comprehensive results were integrated with
validation results to support consistent comparison.
"""))


cells.append(code_cell("""
combined_results = pd.read_csv(
    comprehensive_dir / "final_combined_results.csv"
)

summary_results = pd.read_csv(
    comprehensive_dir /
    "final_results_summary_percent.csv"
)

assert len(combined_results) == 23

display(summary_results)
"""))


cells.append(markdown_cell("""
## 4.7 Final Selected Model

AraBERT + MLP achieved the highest validation
macro F1-score and the highest observed test
macro F1-score.

| Metric | Validation | Test |
|---|---:|---:|
| Accuracy | 98.81% | 98.38% |
| Macro Precision | 97.76% | 97.13% |
| Macro Recall | 98.57% | 97.87% |
| Macro F1 | 98.16% | 97.50% |
| ROC-AUC | 99.82% | 99.79% |

The validation-test macro F1 difference was
approximately 0.66 percentage points.
"""))


cells.append(code_cell("""
selected = combined_results[
    combined_results["selected_on_validation"] == True
]

assert len(selected) == 1
assert selected.iloc[0]["model"] == "bert_mlp"

display(selected)
"""))


cells.append(markdown_cell("""
## 4.8 Comprehensive Visualizations
"""))


cells.append(code_cell("""
figures_dir = comprehensive_dir / "figures"

for file in sorted(figures_dir.glob("*.png")):

    if (
        file.name.startswith("roc_")
        and file.name != "roc_comparison.png"
    ):

        continue

    print(file.name)

    display(Image(filename=str(file)))
"""))


cells.append(markdown_cell("""
## 4.9 Confusion Matrix and ROC Curve

The final selected model correctly classified
6,272 of the 6,375 test samples.

- True negatives: 1,237.
- False positives: 38.
- False negatives: 65.
- True positives: 5,035.

The overall error rate was approximately 1.62%.

AI-generated text is treated as the positive class.
"""))


cells.append(code_cell("""
cm_file = (
    comprehensive_dir /
    "confusion_matrices" /
    "bert_mlp.png"
)

display(Image(filename=str(cm_file)))

roc_files = list(
    figures_dir.glob("*bert_mlp*.png")
)

for file in roc_files:

    display(Image(filename=str(file)))
"""))


cells.append(markdown_cell("""
## 4.10 Error Analysis

The selected model produced 103 classification errors.

Human-written texts had a higher error rate
(2.98%) than AI-generated texts (1.27%).

Among the investigated AI generation sources,
Llama-generated texts were the most challenging.

The by_polishing subset also had the highest
observed error rate.

These findings are specific to the investigated
dataset and do not establish causal relationships.
"""))


cells.append(code_cell("""
error_dir = comprehensive_dir / "error_analysis"

for name in [
    "errors_by_class.csv",
    "errors_by_source_model.csv",
    "errors_by_subset.csv",
    "errors_by_subset_and_class.csv",
    "text_length_analysis.csv",
    "errors_by_length_group.csv"
]:

    print(name)

    display(pd.read_csv(error_dir / name))
"""))


cells.append(code_cell("""
for file in sorted(error_dir.glob("*.png")):

    print(file.name)

    display(Image(filename=str(file)))
"""))


cells.append(markdown_cell("""
## 4.11 Discussion

The experimental results indicate that TF-IDF
features provided stronger performance than
handcrafted linguistic features alone.

The assigned stylometric features demonstrated
limited performance independently.

Combining assigned features with existing
representations improved some validation results,
but improvements were not consistent across models.

Hyperparameter tuning improved validation performance
without guaranteeing improved test performance.

The AraBERT-based MLP achieved the strongest
overall performance among the evaluated configurations.
"""))


cells.append(markdown_cell("""
## 4.12 Limitations and Reproducibility

- The dataset is limited to Arabic academic abstracts.
- The dataset contains an imbalanced class distribution.
- Generalization to unseen AI models was not evaluated.
- Independent external validation was not performed.
- Statistical significance was not established.
- Near-duplicate and semantic similarities may remain.
- The test partition was evaluated during earlier
  preliminary experiments.
- Repeated validation use may introduce selection bias.
- AraBERT was not fine-tuned end-to-end.
- Error analysis findings are descriptive.

AraBERT classifiers were originally trained using
Scikit-learn 1.6.1 and subsequently evaluated locally
using Scikit-learn 1.9.1.

Accuracy, macro precision, macro recall, and macro F1
matched exactly across the original and local
evaluations for the three traditional AraBERT models.

This does not guarantee full cross-version compatibility
or identical individual predictions.
"""))


cells.append(markdown_cell("""
# Phase 5 – Analysis and Final Reporting

The remaining work includes feature importance
analysis, interpretation of experimental findings,
final reporting, presentation preparation,
and verification against course requirements.
"""))


# Save updated notebook

notebook["cells"] = cells

with NOTEBOOK.open("w", encoding="utf-8") as file:

    json.dump(
        notebook,
        file,
        ensure_ascii=False,
        indent=1
    )


print("=" * 60)
print("NOTEBOOK UPDATE COMPLETED")
print("=" * 60)

print("Original cells:", original_count)
print("Updated cells:", len(cells))
print("Backup:", BACKUP)
print("Notebook:", NOTEBOOK)

print("No model retraining was performed.")
