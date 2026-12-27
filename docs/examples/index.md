---
icon: lucide/images
---

# Examples

Figures with the code that draws them, most of them on real data. Open one, copy its code into a
notebook, or into a script that ends with `plt.show()`, and change the data. Each runs in a few
seconds on a laptop, after

```bash
pip install "torchregress[viz]" scikit-learn statsmodels
```

<!-- generated below: tools/render_figures.py -->

## Predict

A distribution for every row: of an amount, a count, two targets or a whole path.

<div class="grid cards tr-gallery" markdown>

-   [![Predict a mean and a spread](../assets/gallery/gaussian-head.png)](gaussian-head.md)

    :lucide-waves: **[Predict a mean and a spread](gaussian-head.md)**

    A point prediction says nothing about how far off it may be; a Gaussian head predicts the spread too.

-   [![Repair the quantiles of any model](../assets/gallery/conformalized-quantiles.png)](conformalized-quantiles.md)

    :lucide-chart-no-axes-column: **[Repair the quantiles of any model](conformalized-quantiles.md)**

    Quantile regression gives intervals whose width follows the data, but they hold too few new rows. Conformalized quantile regression (CQR) moves both ends by one calibrated amount.

-   [![When two answers are right](../assets/gallery/mixture-density.png)](mixture-density.md)

    :lucide-git-fork: **[When two answers are right](mixture-density.md)**

    To hit a target, a ball can fly low or high. The mean of the two angles hits nothing; a mixture density network gives both.

-   [![Draw a map from 300 points](../assets/gallery/map-from-points.png)](map-from-points.md)

    :lucide-map: **[Draw a map from 300 points](map-from-points.md)**

    The height is measured at 300 places. What is the land between them, and how sure is that? A Gaussian process gives a distribution for every place.

-   [![Predict two blood values together](../assets/gallery/joint-targets.png)](joint-targets.md)

    :lucide-scatter-chart: **[Predict two blood values together](joint-targets.md)**

    LDL is a part of the total cholesterol, so the two move together and one can never exceed the other. A joint prediction knows it; two separate intervals do not.

-   [![Forecast a whole year, not twelve months](../assets/gallery/whole-path.png)](whole-path.md)

    :lucide-route: **[Forecast a whole year, not twelve months](whole-path.md)**

    Twelve good monthly forecasts do not tell how the year will be: a warm June goes with a warm July. A copula ties the months together.

-   [![Read an angle from an image](../assets/gallery/rotated-digits.png)](rotated-digits.md)

    :lucide-image: **[Read an angle from an image](rotated-digits.md)**

    How far is this digit turned? A convolutional network answers with an angle and a spread, and the spread grows when the image gets noisy.

</div>

## Compose

Whole models from small pieces: laws, instruments, constraints, ensembles, repairs.

<div class="grid cards tr-gallery" markdown>

-   [![Seven operators in one picture](../assets/gallery/operators.png)](operators.md)

    :lucide-blocks: **[Seven operators in one picture](operators.md)**

    A prediction is a distribution, and seven functions make new distributions from old ones.

-   [![See through noise and limits](../assets/gallery/measurement-model.png)](measurement-model.md)

    :lucide-telescope: **[See through noise and limits](measurement-model.md)**

    The labels of an instrument carry its errors and stop at its detection limit; two operators put both into the likelihood, and the network learns what lies behind.

-   [![Learn from two instruments at once](../assets/gallery/two-instruments.png)](two-instruments.md)

    :lucide-combine: **[Learn from two instruments at once](two-instruments.md)**

    One instrument reads true values, but few of them; the other gives many, on a scale of its own that nobody calibrated. One prediction can explain both.

-   [![Find the year when a river changed](../assets/gallery/change-point.png)](change-point.md)

    :lucide-milestone: **[Find the year when a river changed](change-point.md)**

    A change of regime is a mixture of two laws whose weights move with time, and its date is one more parameter to fit.

-   [![Put in what you know](../assets/gallery/known-laws.png)](known-laws.md)

    :lucide-scale: **[Put in what you know](known-laws.md)**

    With few rows, what you know about the answer is worth as much as the data: a range goes in as a transform, a trend as a penalty.

-   [![From raw networks to intervals you can report](../assets/gallery/repair-chain.png)](repair-chain.md)

    :lucide-link: **[From raw networks to intervals you can report](repair-chain.md)**

    An ensemble, a temperature, a conformal step and a change of units: each takes a prediction and returns one, so the whole repair is a chain of calls.

-   [![Pool models of different kinds](../assets/gallery/pool-models.png)](pool-models.md)

    :lucide-layers: **[Pool models of different kinds](pool-models.md)**

    A line, boosted trees and the most similar cases err in different ways; a mixture of their predictions, weighted by a few held-out rows, does better than the best of them.

-   [![Let the score choose a law for counts](../assets/gallery/doctor-visits.png)](doctor-visits.md)

    :lucide-stethoscope: **[Let the score choose a law for counts](doctor-visits.md)**

    In a year, one person in three sees no doctor and a few go forty times. Which law is that? Build the candidates in a line each, and let the held-out score decide.

</div>

## Trust

Check what a model promises, and repair it.

<div class="grid cards tr-gallery" markdown>

-   [![Intervals with guaranteed coverage](../assets/gallery/split-conformal.png)](split-conformal.md)

    :lucide-brackets: **[Intervals with guaranteed coverage](split-conformal.md)**

    Take any point predictor and 100 rows that it has not seen: split conformal turns them into intervals that hold the share of new rows that you ask for.

-   [![Read a PIT histogram](../assets/gallery/pit-diagnostics.png)](pit-diagnostics.md)

    :lucide-chart-column: **[Read a PIT histogram](pit-diagnostics.md)**

    The PIT value of a target is the predicted probability of a lower one. Over calibrated predictions these values are uniform, so a histogram shows at a glance what is wrong.

-   [![Repair a model that is too sure](../assets/gallery/recalibration.png)](recalibration.md)

    :lucide-gauge: **[Repair a model that is too sure](recalibration.md)**

    Boosted trees know their training rows too well, so the error on these rows is a poor guess of the error on new ones. A hundred held-out rows repair it.

-   [![Know when the model is guessing](../assets/gallery/deep-ensemble.png)](deep-ensemble.md)

    :lucide-dices: **[Know when the model is guessing](deep-ensemble.md)**

    One network is as sure of itself far from its training data as near it. Train five from different starts, and they disagree where they are guessing.

-   [![Is one law better, or only luckier?](../assets/gallery/compare-models.png)](compare-models.md)

    :lucide-trophy: **[Is one law better, or only luckier?](compare-models.md)**

    A proper score such as the log score ranks predictions; resampling whole years tells which differences would last.

-   [![Leave the hardest cases to a person](../assets/gallery/selective-prediction.png)](selective-prediction.md)

    :lucide-filter: **[Leave the hardest cases to a person](selective-prediction.md)**

    If a model may pass some patients on to a doctor, it should pass on those it is least sure about. Is its spread a good guide?

</div>

## Difficult data

Bad labels, limits, other people, other times.

<div class="grid cards tr-gallery" markdown>

-   [![Some labels are in the wrong unit](../assets/gallery/robust-losses.png)](robust-losses.md)

    :lucide-shield: **[Some labels are in the wrong unit](robust-losses.md)**

    A tenth of the labs send their result in mmol/L instead of mg/dL, and nobody notices. A robust loss follows the majority; squared error meets every label halfway.

-   [![Learn from patients who are still alive](../assets/gallery/censored-targets.png)](censored-targets.md)

    :lucide-heart-pulse: **[Learn from patients who are still alive](censored-targets.md)**

    At the end of a study some patients live on: their survival time is only known to be longer. `censor` learns from them what they do say.

-   [![Intervals for patients of another kind](../assets/gallery/covariate-shift.png)](covariate-shift.md)

    :lucide-move-right: **[Intervals for patients of another kind](covariate-shift.md)**

    When the new patients differ from those used for calibration, conformal intervals lose their coverage. Weights restore it.

-   [![Intervals that follow a time series](../assets/gallery/time-series.png)](time-series.md)

    :lucide-activity: **[Intervals that follow a time series](time-series.md)**

    Rows that calibrated an interval years ago stop standing for the new ones when the world changes. One line per new label keeps the coverage.

</div>

## Conclude

Averages and effects with honest intervals.

<div class="grid cards tr-gallery" markdown>

-   [![Estimate a mean from few labels](../assets/gallery/prediction-powered-mean.png)](prediction-powered-mean.md)

    :lucide-sigma: **[Estimate a mean from few labels](prediction-powered-mean.md)**

    A label is expensive, a prediction is cheap. With a few labels and many predictions, the confidence interval of the mean gets narrower, and stays valid even if the model is wrong.

-   [![Estimate the effect of a treatment](../assets/gallery/causal-effect.png)](causal-effect.md)

    :lucide-split: **[Estimate the effect of a treatment](causal-effect.md)**

    When sicker patients are treated more often, the treated do worse than the others even if the treatment helps. A doubly robust estimate removes the difference between the two groups.

</div>
