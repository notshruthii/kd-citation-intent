# Knowledge Distillation for Citation Intent Classification

Can a small model do the job of a large one? This project compresses a SciBERT **teacher** into smaller **student** models that classify why a paper is cited: **method**, **background** or **result comparison**.

## Highlights

- Distilled `L4_H512` is **3.8x smaller** and about **6.5x faster on CPU** than the teacher, with macro-F1 lower by 0.017.
- Soft-label distillation raised macro-F1 at all four student sizes (+0.006 to +0.019).
- The rare *result comparison* class loses the most as models shrink (F1 0.799 to about 0.72).

## Pipeline

<img width="800" alt="System design (planned)" src="https://github.com/user-attachments/assets/94cd6b2c-cbe8-46e9-82be-4a0fd12ddd21" />

The diagram is the planned design. So far, soft-label and feature-based distillation are implemented, and experiments run on Google Colab.

## Results (official SciCite test set)

| Model | Accuracy | Macro-F1 | Result F1 | Size (MB) | CPU ms per sentence |
| --- | --- | --- | --- | --- | --- |
| SciBERT teacher | 0.863 | 0.848 | 0.799 | 440 | 278.8 |
| DistilBERT distilled | 0.860 | 0.844 | 0.796 | 268 | 139.0 |
| DistilBERT alone | 0.847 | 0.829 | 0.780 | 268 | 174.0 |
| L4_H512 distilled | 0.849 | 0.831 | 0.773 | 115 | 42.7 |
| L4_H512 alone | 0.831 | 0.813 | 0.754 | 115 | 44.7 |
| L4_H256 distilled | 0.849 | 0.829 | 0.761 | 45 | 14.9 |
| L4_H256 feature | 0.838 | 0.819 | 0.755 | 45 | 14.5 |
| L4_H256 alone | 0.833 | 0.815 | 0.749 | 45 | 15.3 |
| L2_H128 distilled | 0.826 | 0.804 | 0.726 | 18 | 4.0 |
| L2_H128 alone | 0.820 | 0.799 | 0.722 | 18 | 4.0 |

![Accuracy and macro-F1 against size and CPU latency](frontier_4panel.png)

Each model was trained with one seed and the 95% confidence intervals overlap, so statistical significance is not established. CPU timings vary between runs.

## Method

- **Data:** [SciCite](https://huggingface.co/datasets/allenai/scicite), 8,194 train / 916 validation / 1,859 test sentences.
- **Teacher:** `allenai/scibert_scivocab_uncased`, 3 epochs, learning rate 2e-5.
- **Students:** compact BERT models and DistilBERT, 8 epochs, learning rate 5e-5, seed 42.
- **Soft-label loss:** `0.7 * T^2 * KL(teacher || student) + 0.3 * cross-entropy`, with `T = 4`.
- **Feature loss:** cross-entropy plus MSE to the teacher's sentence vector.

## Repository contents

| File | Contents |
| --- | --- |
| `kd_citation_intent.ipynb` | Training, distillation, evaluation and tests |
| `harness.py` | Shared measurement code (accuracy, F1, size, latency) |
| `results.csv` | Full measurements for every model |
| `final.csv` | Macro-F1 with confidence intervals and re-timed CPU latency |

## How to run

1. Open `kd_citation_intent.ipynb` in Google Colab and select a GPU runtime.
2. Install dependencies if needed: `pip install -r requirements.txt`.
3. The notebook saves models and results to Google Drive. Change `PROJECT_DIR` to use another folder.
4. Run the cells from the top. Model checkpoints are not stored in this repository.

## Next steps

- More seeds and paired significance tests
- Augmentation-based distillation
- Noisy-input tests on all students
- Streamlit dashboard

## Author

Shruthi Gupta, B.Tech CSE, REVA University. Guide: Dr. Nikita Himanshu.
