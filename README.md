# Chinchilla overtraining economics

Chinchilla scaling laws say how to split a fixed *training* budget between model size and training data. They say nothing about what the model costs to *run* afterwards. This code adds the serving cost to the bill and finds the cheapest model that reaches a target quality over its whole life. With heavy traffic, the answer is a smaller model trained on far more tokens than Chinchilla's "20 tokens per parameter". Everything is closed-form algebra or a one-dimensional search, so it runs on a laptop CPU in about 10 seconds. No model is trained.

## What the code does

1. Builds the Chinchilla loss law and finds the compute-optimal model for budgets from 10^21 to 10^25 FLOPs.
2. Adds lifetime serving tokens to the cost and finds the cheapest model that reaches a fixed loss, then checks the result against the derived formula.
3. Repeats this with serving FLOPs priced higher than training FLOPs, and computes how long a smaller, overtrained model takes to pay back its extra training cost.
4. Adds GPU memory limits as a step penalty on serving cost.
5. Reads a model card ("8B parameters, 15T tokens") backwards to find the traffic it was built for, and measures how far repeating a limited pool of data can go.

## Blog post

[Why frontier labs deliberately violate Chinchilla: the lifecycle economics of overtraining](https://neelesh-gupta.github.io/neeleshgupta.github.io/blog/2026/chinchilla-overtraining-economics/)

## Words used here

| Term | Meaning |
|---|---|
| `N` | Number of model parameters |
| `D`, `D_tr` | Number of training tokens |
| `D_inf` | Total tokens the model will serve (read or generate) over its life |
| `C` | Training compute in FLOPs, about `6 N D` for a dense transformer |
| `L(N, D)` | Test loss predicted by the scaling law `E + A / N^alpha + B / D^beta` |
| `E` | The loss floor no model can go below |
| Epoch fit | The Chinchilla law refitted by Besiroglu et al. (2024): `E = 1.82, A = 482.01, B = 2085.43, alpha = 0.3478, beta = 0.3658`. Used everywhere by default |
| Hoffmann fit | The original Chinchilla coefficients, kept for comparison |
| Iso-loss curve | All `(N, D)` pairs that reach the same loss |
| Compute-optimal | The lowest loss for a fixed training budget |
| Overtraining | Training on more tokens per parameter than the compute-optimal ratio |
| `c_inf / c_tr` | How much more a serving FLOP costs than a training FLOP |
| Breakeven | The number of served tokens at which two models' total bills are equal |
| `minimize_scalar` | SciPy's one-dimensional bounded minimizer, used to search over model size |

## How it works

![Flowchart: target loss, lifetime served tokens and the cost ratio set training and serving cost; their sum is minimized on the iso-loss curve, and the answer is checked against GPU memory, data repetition and quantization.](results/lifecycle-cost-map.png)

*The whole method on one page (a diagram, not data). Green boxes are the three inputs: the target loss, the expected traffic and the price of serving relative to training. They set the training and serving costs (purple). Minimizing the total (red) gives the model size and training tokens (blue). The orange boxes are the real-world limits the answer is then checked against.*

![Flowchart of how a scaling law is used: train many small models, measure their loss, fit L(N, D), extrapolate to a large budget, choose N and D for the big run.](results/scaling-law-workflow.png)

*How scaling laws are used in general (a diagram, not data). Cheap training runs are used to fit a formula, and the formula then predicts what a much larger run will achieve.*

![Animated log-log plot: seven small runs fall on a straight line, which is extended to predict a run at 10^23 FLOPs.](results/scaling-law-extrapolation.gif)

*Why extrapolation works (an illustration). The x-axis is training compute and the y-axis is the reducible loss `L - E`, both on log scales. The teal dots are points generated from the Epoch fit, not real training runs. They lie on a straight line (yellow), so the line can be extended to predict the orange star, a run 100 times larger than the biggest dot.*

![Hand-drawn comparison of Gopher (280B parameters, 300B tokens) and Chinchilla (70B parameters, 1.4T tokens), drawn to scale.](results/gopher-vs-chinchilla.png)

*The experiment from the Chinchilla paper (a diagram of published numbers, not output of this code). Box area is model size and bar length is training data, both to scale. Both models used about the same training compute; the smaller one trained on more data did better.*

![Animation of a fixed compute budget: a dot slides along the iso-compute line while the loss traces a U-shaped curve with its minimum near 70B parameters.](results/isoflop-profile.gif)

*Same compute, different splits (computed from the Epoch fit inside the animation script). The left panel is every way to split a budget of about 5.9 x 10^23 FLOPs between parameters and tokens. The right panel is the resulting loss. Very large models see too little data, very small ones cannot use it, and the minimum sits near 70B parameters (73B in the Epoch fit). These loss values are computed in `animations/isoflop_profile.py`, not in the main code.*

![Hand-drawn diagram: test loss as an irreducible floor E, a "model too small" term and a "too little data" term; a compute budget C ~ 6ND pays for shrinking the last two.](results/two-error-budgets.png)

*The intuition behind the Chinchilla law (a diagram, not data). The grey floor cannot be removed. The blue block shrinks with more parameters and the orange block with more tokens. A fixed budget pays for both, so the question is how to divide it.*

## What each part of the code does

### Part 1: setup

Pins the library versions, imports them and sets a seed (nothing in the code is random).

**Result:** `numpy 2.3.3 | scipy 1.16.2 | matplotlib 3.10.8`

### Part 2: the Chinchilla optimum

Defines the loss law for both fits and uses the closed-form solution to find the best model size `N*` and token count `D*` for five compute budgets. Then it plots the iso-loss curves and the iso-compute lines.

![Contour plot of loss over log10 N and log10 D with dotted compute lines; red dots at the tangency points lie on the D = 20N line.](results/compute_optimal_tangency_epoch_fit.png)

*Computed from the Epoch fit. Coloured curves are loss levels; dotted black lines are fixed budgets from 10^21 to 10^25 FLOPs. Each red dot is where a compute line just touches a loss curve, which is the cheapest way to reach that loss. The dots sit almost exactly on the red dashed line of 20 tokens per parameter.*

![Animation: a fixed-compute line sweeps across the loss contours and its tangency point climbs along the D = 20N line.](results/chinchilla-frontier.gif)

*The same geometry, animated (computed from the Epoch fit). As the budget grows from 10^21 to 10^25 FLOPs, the touching point (red dot) moves along the 20-tokens-per-parameter line, and the live readout shows the ratio drifting from 21.6 to 17.1.*

**Result:**

| Compute (FLOPs) | Epoch N* | Epoch D* | Epoch D/N | Hoffmann D/N |
|---|---|---|---|---|
| 1e21 | 2.78e9 | 6.00e10 | 21.6 | 50.1 |
| 1e23 | 2.94e10 | 5.66e11 | 19.2 | 78.2 |
| 1e25 | 3.12e11 | 5.34e12 | 17.1 | 122.1 |

The Epoch fit keeps the ratio near 20; the original Hoffmann coefficients do not reproduce it.

### Part 3: adding the serving cost

Fixes the target loss at the loss of the Chinchilla-optimal model for 10^23 FLOPs (`L0 = 2.0349`, a 29.4B model on 0.57T tokens). For each amount of lifetime traffic `D_inf`, it solves the loss law for the training tokens each model size needs and minimizes `6 N D_tr + 2 N D_inf` over model size. It also prints both sides of the optimality condition `alpha A N^-alpha / (beta B D_tr^-beta) = 1 + D_inf / (3 D_tr)`.

![Log-log plot against lifetime served tokens: the optimal model size (blue) falls and the tokens per parameter (red) rise.](results/optimal_size_vs_serving_traffic.png)

*Computed. As lifetime traffic rises (left to right), the best model size at a fixed loss (blue) falls from about 29B toward 6B, and the training tokens per parameter (red) rise from about 20 to several thousand.*

![Animation: on a fixed iso-loss curve, the cost curve tilts as traffic grows and the optimum slides into the overtrained region.](results/sliding-optimum.gif)

*The same result, animated (computed from the Epoch fit). The teal curve is every model with the target loss. The yellow curve is every model with the same total cost. As traffic grows, the yellow curve tilts and the cheapest point slides up and to the left, into the shaded overtrained region.*

**Result:**

| D_inf | N* | D_tr* | D/N | Left side | 1 + D_inf/(3 D_tr) |
|---|---|---|---|---|---|
| 0 | 2.94e10 | 5.66e11 | 19 | 1.000 | 1.000 |
| 1e12 | 1.97e10 | 9.07e11 | 46 | 1.367 | 1.367 |
| 1e13 | 1.14e10 | 2.43e12 | 214 | 2.373 | 2.373 |
| 1e14 | 7.47e9 | 9.48e12 | 1269 | 4.518 | 4.518 |
| 1e15 | 5.82e9 | 4.38e13 | 7511 | 8.619 | 8.619 |

The two right-hand columns match in every row, so the numerical optimum satisfies the derived condition. With no traffic, the optimizer recovers the closed-form Chinchilla model (`True`).

### Part 4: pricier inference

Serving runs the GPU less efficiently than training, so a serving FLOP can cost more. This part repeats Part 3 with the serving cost multiplied by `c_inf / c_tr` = 1, 5 and 10.

![Log-log plot of optimal model size against served tokens for three cost ratios; the curves have the same shape, shifted left.](results/optimal_size_vs_inference_cost_ratio.png)

*Computed. Each line is the best model size for one price of inference. Making inference 5 or 10 times more expensive moves the curve to the left, the same as 5 or 10 times more traffic.*

**Result:** a cost ratio of 10 gives the same optimum as a ratio of 1 with ten times the traffic (`[True, True, True]` at three traffic levels). At `D_inf = 1e13`, the best model is 1.14e10 parameters at ratio 1, 8.30e9 at ratio 5 and 7.47e9 at ratio 10.

### Part 5: when does overtraining pay back?

Compares the 29.4B Chinchilla model with smaller models trained to the same loss, with serving priced 5 times training. For each, it prints the extra training cost and the number of served tokens (and days, at three traffic levels) until the smaller model's total bill drops below Chinchilla's.

![Line plot of cumulative cost over 60 days: the 8B model starts higher, crosses the Chinchilla line at day 11 and stays below.](results/cumulative_cost_chinchilla_vs_overtrained_8b.png)

*Computed, at an assumed 10^11 served tokens per day. The y-axis is total cost divided by the Chinchilla model's training cost. The 8B model (orange) starts higher because it needs more training, but each day adds less to its bill. The lines cross on day 11.*

![Animation of the same two cost lines, with the growing gap after day 11 shaded green.](results/cost-crossover-race.gif)

*The same comparison, animated (computed from the same numbers). After the lines cross, the green area is the money the smaller model saves, and it keeps growing.*

**Result:**

| Model | Training tokens | Tokens per parameter | Training cost vs Chinchilla | Breakeven tokens | Days at 1e11 tokens/day |
|---|---|---|---|---|---|
| 6B | 34.31T | 5718 | 12.35x | 4.84e12 | 48 |
| 8B | 7.08T | 884 | 3.40x | 1.12e12 | 11 |
| 10B | 3.37T | 337 | 2.02x | 5.26e11 | 5 |
| 14B | 1.56T | 112 | 1.31x | 2.03e11 | 2 |
| 20B | 0.89T | 44 | 1.06x | 6.79e10 | 1 |

At 10^9 tokens per day, the 8B model takes 1,117 days to break even, so the payoff depends on traffic.

### Part 6: GPU memory limits

A model must fit in GPU memory to be served. Assuming 2.4 bytes per parameter (bf16 weights plus 20% headroom), a 24 GB card holds about 10B parameters and an 80 GB card about 33B. Bigger models are split across GPUs, which costs extra. The code adds an assumed cost multiplier per memory tier (0.7, 1.0, 1.3, 1.6, 1.9) and grid-searches model size.

![Left: heatmap of lifecycle cost with memory limits as dashed lines and two optima marked. Right: optimal size against traffic, with and without memory limits.](results/vram_cliffs_cost_heatmap_and_optimum.png)

*Computed with assumed (not measured) cost multipliers. Left: total cost at `D_inf = 6e12`, darker is cheaper; dashed white lines are the 24, 80 and 160 GB limits and the cyan curve is the target loss. The best model moves from 12.8B (white dot) to 10.0B (star), the largest that fits one 24 GB card. Right: across a wide range of traffic, the memory-aware optimum (cyan) stays at 10B while the smooth optimum (dashed) keeps moving.*

**Result:** memory tiers hold up to 10.0B (1x24GB), 33.3B (1x80GB), 66.7B (2x80GB), 133.3B (4x80GB) and 266.7B (8x80GB) parameters.

### Part 7: reading a model card

Takes an 8B model trained on 15T tokens, computes its loss, and solves the optimality condition backwards for the lifetime traffic that would make it the cheapest choice. It also finds the Chinchilla model with the same loss, and uses Muennighoff et al.'s formula for repeated data to see how far a pool of 5T unique tokens can be stretched.

**Result:**

- The 8B/15T model has 1,875 tokens per parameter (about 94 times Chinchilla) and a loss of 2.0249.
- It is the cheapest choice at about 1.9e14 lifetime served tokens if serving and training FLOPs cost the same, 3.8e13 if serving costs 5 times more, and 1.9e13 at 10 times.
- The Chinchilla model with the same loss is 33.8B parameters on 0.64T tokens: 5.5 times cheaper to train, 4.2 times more expensive per served token.

| Epochs over 5T unique tokens | Tokens seen | Effective tokens | Share | 8B loss |
|---|---|---|---|---|
| 1 | 5T | 5.0T | 100% | 2.0405 |
| 3 | 15T | 14.4T | 96% | 2.0254 |
| 4 | 20T | 18.6T | 93% | 2.0225 |
| 16 | 80T | 52.9T | 66% | 2.0132 |
| 32 | 160T | 71.7T | 45% | 2.0111 |

No number of epochs gets past 82T effective tokens.

## Limits

- The loss is the pretraining loss from a fitted law. Downstream task quality and the effects of instruction tuning are not modelled.
- Costs use the simple `6 N D` (training) and `2 N` per token (serving) FLOP counts. Context length, batching and latency targets are folded into one cost ratio.
- The cost ratios (1, 5, 10), the traffic levels and the memory-tier multipliers are illustrative assumptions, not measurements.
- Only dense transformers are covered; mixture-of-experts models are not.
- The fitted constants carry real uncertainty; the original Hoffmann coefficients give different answers, as Part 2 shows.
- Quantization is discussed in the blog post but not modelled here.

## Files

| Path | What it is |
|---|---|
| `chinchilla_overtraining_economics.py` | All the code, as notebook cells (`# %%` markers) |
| `chinchilla_overtraining_economics.ipynb` | The same code, already run, with outputs |
| `results/chinchilla_overtraining_economics_outputs.txt` | The printed output of every part |
| `results/*.png`, `results/*.gif` | The plots, animations and diagrams shown above |
| `animations/*.py` | Manim scripts for the five animations |
| `animations/*.mmd`, `animations/*.excalidraw` | Sources for the four diagrams (Mermaid and Excalidraw) |
| `requirements.txt` | Pinned library versions |

## Run it

```bash
pip install -r requirements.txt
jupyter notebook chinchilla_overtraining_economics.ipynb
```

Or open `chinchilla_overtraining_economics.py` in VS Code and run the cells. Tested with Python 3.11.9; all seven parts run on a laptop CPU in about 10 seconds. The first line of the code is a `%pip install` command, so run it inside Jupyter or IPython, not plain Python.

To re-render an animation (needs Manim and a LaTeX installation):

```bash
manim -qm animations/isoflop_profile.py IsoflopProfile
```
