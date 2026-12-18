# Noise-Temperature-Lab

A small terminal program that tests, on a toy of five made-up word scores, whether the size of random noise acts like a sampling temperature. It is inspired by Gupta et al. (2026), "Sampling a Language Model by Perturbing Its Weights" (arXiv 2612.27227, a preprint that has not been peer reviewed).

## What it does

A language model scores every possible next word. The usual way to get varied answers is to turn the scores into probabilities and draw one word at random, with a setting called temperature controlling how spread out the draw is. The paper instead adds random noise to the model's weights and always takes the top word. This toy asks a simpler version of the same question:

1. Take five made-up word scores.
2. Add Gaussian noise to the scores many thousands of times and count how often each word comes out on top.
3. Find the temperature whose softmax probabilities fit those counts best, for several noise sizes.
4. Repeat with Gumbel noise as a control. Gumbel noise reproduces softmax sampling exactly, so it checks that the fitting code works.
5. Time one ordinary sample against one noisy copy on a stand-in matrix.

The program prints a table, saves a plot as `noise_lab_plot.png`, and prints the timing.

## Limits

- Noise is added to the scores, not to model weights, so this does not reproduce the paper's setup.
- Only five made-up scores are used and no real language model is involved.
- The timing uses a random matrix and says nothing about the cost for a real model.
- The paper's reported tests are on code and maths, with accuracy described as similar to ordinary sampling, not better.

## Setup

You need Python 3.10 or newer. No API keys or other secrets are used, so there is no `.env` file.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Run

```powershell
python run.py
```

Press Enter when it finishes. To run the checks:

```powershell
python -m pytest -q
```

## Windows .exe

A prebuilt `Noise_Lab.exe` is available to [download from the latest release](https://github.com/polarvapourer/Noise-Temperature-Lab/releases/latest). See the [latest release notes](https://github.com/polarvapourer/Noise-Temperature-Lab/releases/latest) for its SHA256. It is not code-signed, so Windows SmartScreen may warn you. Compare its SHA256 with the one in the release notes before running it. The first launch can take a minute while it unpacks.

To build it yourself, with `assets/noise_lab.ico` in place:

```powershell
python -m pip install pyinstaller==6.22.3
pyinstaller --onefile --icon assets/noise_lab.ico --add-data "assets/noise_lab.ico;assets" --name noise_lab run.py
```

The file appears in `dist\`.

## References

Gupta, A., Lu, A., Lin, J.M., Ellis, M., Choshen, L., Anumanchipalli, G. and Li, C.-L. (2026). Sampling a language model by perturbing its weights. arXiv. Available at: [Sampling a language model by perturbing its weights Paper](https://arxiv.org/abs/2612.27227v1).

## License

MIT. See the [LICENSE file](https://github.com/polarvapourer/Noise-Temperature-Lab/blob/main/LICENSE).
