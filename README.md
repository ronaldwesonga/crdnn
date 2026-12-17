# crdnn: Scalable Covariance-Adaptive Neural Classification in R

**Statistical learning · High-dimensional statistics · Covariance regularization · Neural classification**

`crdnn` is an open-source R package for covariance-adaptive binary neural classification, particularly in settings where the predictor dimension exceeds the sample size.

The package integrates regularized covariance estimation, scale-matched predictor transformations, exact factorized computation, configurable neural architectures, and adaptive configuration selection within a unified statistical computing framework.

## Methodological contributions

The package provides:

- **Covariance-adaptive representations:** Positive-definite regularization of the empirical covariance matrix with aggregate training-energy preservation.
- **Condition calibration:** Direct specification of a target covariance condition number as an alternative to selecting a shrinkage intensity.
- **Scalable computation:** Exact thin-SVD transformation without explicit construction of the full predictor covariance matrix.
- **Information-preserving transformations:** Invertible representations without truncation of positive spectral directions.
- **Architectural flexibility:** Configurable neural depth and hidden-layer widths for nonlinear binary classification.
- **Adaptive estimation:** Fold-specific covariance estimation, joint configuration selection, and matched identity-endpoint comparisons.
- **Reproducible prediction:** Fitted numerical parameters stored in R, allowing prediction without a live neural training backend.

## Statistical formulation

For a centered predictor matrix with empirical covariance matrix S, the regularized covariance matrix is

```math
\widetilde{\Sigma}_{\alpha}
=
(1-\alpha)S+\alpha\tau I_p,
\qquad
\tau=\frac{\operatorname{tr}(S)}{p},
\quad 0<\alpha\leq1.
```

The corresponding covariance-adaptive transformation is

```math
T_{\alpha,n}(x)
=
\frac{s_\alpha}{\sqrt p}
\widetilde{\Sigma}_{\alpha}^{-1/2}
(x-\bar{x}),
```

where the scale factor is chosen to preserve aggregate empirical training-input energy.

At the identity endpoint, the transformation reduces to

```math
T_{1,n}(x)=\frac{x-\bar{x}}{\sqrt p}.
```

The identity endpoint provides a matched reference representation for investigating the predictive consequences of covariance adaptation.

For an exactly isotropic empirical covariance matrix, all admissible shrinkage intensities yield this same representation.

## Installation

The package requires R version 4.1.0 or later.

From a local copy of the source package:

```r
install.packages(
  "crdnn_0.0.2.9001.tar.gz",
  repos = NULL,
  type = "source"
)
```

Load the package:

```r
library(crdnn)
```

Covariance transformations, spectral diagnostics, and inverse transformations do not require a neural training backend.

For neural estimation, install and configure `keras3` with TensorFlow:

```r
install.packages("keras3")

keras3::install_keras(backend = "tensorflow")
```

Consult the official Keras for R documentation for platform-specific backend configuration.

## Quick start

### 1. Generate correlated high-dimensional predictors

```r
set.seed(2026)

n <- 100L
p <- 200L
rho <- 0.5

x <- sqrt(rho) * matrix(rnorm(n), n, p) +
     sqrt(1 - rho) * matrix(rnorm(n * p), n, p)

g <- 1.5 * x[, 1] - x[, 2] +
     0.5 * x[, 3] * x[, 4]

y <- rbinom(n, size = 1, prob = plogis(g))
```

### 2. Estimate a covariance-adaptive representation

```r
tr <- cr_transform(
  x,
  alpha = 0.25,
  engine = "factorized"
)

z <- predict(tr, x)

cr_diagnostics(tr)
```

The factorized engine avoids explicit construction of the p-by-p covariance matrix.

### 3. Recover the original predictor coordinates

```r
x_recovered <- inverse_transform(tr, z)

max(abs(x - x_recovered))
```

The reconstruction discrepancy should be small relative to the numerical scale of the input.

### 4. Reuse the fitted spectral state

```r
tr_new <- cr_retarget(tr, alpha = 0.75)

z_new <- predict(tr_new, x)
```

Retargeting permits exploration of different covariance representations without repeating the spectral decomposition.

### 5. Specify an interpretable condition target

```r
tr_condition <- cr_retarget(
  tr,
  target_condition = 10
)

cr_diagnostics(tr_condition)
```

Condition calibration determines a shrinkage intensity corresponding to the requested admissible covariance condition number.

### 6. Fit a neural classifier

```r
control <- crdnn_control(
  epochs = 30L,
  batch_size = 32L,
  seed = 2026L
)

fit <- crdnn(
  x,
  y,
  alpha = 0.75,
  lambda = 1e-4,
  eta = 0.5,
  hidden = c(16L, 8L),
  engine = "factorized",
  control = control
)

prob <- predict(fit, x, type = "response")

head(prob)
```

The neural estimator is obtained through finite-epoch regularized optimization.

The hidden-layer vector controls network architecture. For example, `hidden = 16L` specifies one hidden layer, whereas `hidden = c(32L, 16L, 8L)` specifies three.

### 7. Select a covariance-adaptive configuration

```r
set.seed(2026)

fold <- integer(n)

for (cl in c(0, 1)) {
  idx <- which(y == cl)

  fold[idx] <- sample(
    rep_len(seq_len(5L), length(idx))
  )
}

grid <- expand.grid(
  alpha = c(0.25, 0.75, 0.99, 1),
  lambda = c(1e-4, 1e-3),
  eta = 0.5
)

tuned <- tune_crdnn(
  x,
  y,
  grid = grid,
  fold = fold,
  hidden = c(16L, 8L),
  control = control
)

tuned$scores
```

The identity endpoint must be represented in the candidate grid. Its inclusion enables a matched comparison between the adaptive and identity-restricted configuration-selection procedures.

### 8. Evaluate independent predictions

```r
set.seed(2027)

m <- 200L

x_test <- sqrt(rho) * matrix(rnorm(m), m, p) +
          sqrt(1 - rho) * matrix(rnorm(m * p), m, p)

g_test <- 1.5 * x_test[, 1] - x_test[, 2] +
          0.5 * x_test[, 3] * x_test[, 4]

y_test <- rbinom(
  m,
  size = 1,
  prob = plogis(g_test)
)

rbind(
  adaptive = cr_evaluate(
    tuned$selected, x_test, y_test
  ),
  baseline = cr_evaluate(
    tuned$baseline, x_test, y_test
  )
)
```

Independent predictive assessment distinguishes development configuration selection from performance on previously unobserved data.

## Public interface

| Function | Purpose |
|---|---|
| `cr_transform()` | Estimate a covariance-adaptive transformation |
| `cr_retarget()` | Reuse a spectral state for an alternative representation |
| `cr_alpha_from_condition()` | Calibrate shrinkage to a target condition number |
| `inverse_transform()` | Recover original predictor coordinates |
| `cr_diagnostics()` | Inspect spectral, conditioning, energy, and storage properties |
| `crdnn_control()` | Specify neural optimization controls |
| `crdnn()` | Fit a fixed-configuration neural classifier |
| `tune_crdnn()` | Select and refit adaptive and identity-endpoint classifiers |
| `cr_evaluate()` | Evaluate predictive performance |

The package also provides S3 methods for prediction, printing, and summarization.

## Computational and statistical evidence

The reference implementation, version 0.0.2.9001, was evaluated through numerical verification, computational benchmarks, replicated simulations, and independent molecular-cohort assessment.

| Evaluation component | Reported evidence |
|---|---:|
| Integrated regression assertions passed | 149 |
| Core numerical configurations | 64 |
| Extended numerical and structural checks | 555 |
| Computational benchmark workers | 90 |
| Largest observed median paired transformation speedup | 44.80-fold |
| Production simulation replications | 360 |
| Simulation scenarios | 18 |
| Molecular predictor dimension | 22,283 |
| Molecular development p/n ratio | 72.82 |

The computational benchmarks demonstrate substantial dimension-dependent advantages of factorized covariance transformation.

The simulation results identify heterogeneous predictive effects, with the most favourable reductions in excess logistic risk occurring in contrast-direction signal configurations.

Independent molecular-cohort assessment illustrates the feasibility of covariance-adaptive neural estimation at substantially high predictor dimensions, while demonstrating the importance of distinguishing development selection from independent predictive performance.

## Scientific scope

`crdnn` is intended as a statistical computing framework for investigating covariance adaptation rather than as a universally superior classifier.

The package supports investigations involving:

- High-dimensional and singular empirical covariance matrices.
- Isotropic and anisotropic covariance structures.
- Covariance conditioning and regularization.
- Neural depth and architectural specification.
- Linear, interaction-based, and nonlinear response mechanisms.
- Independent predictive assessment.

The statistical utility of covariance adaptation depends on the covariance spectrum, predictive signal structure, configuration-selection procedure, and neural optimization settings.

## Related research

The complementary research repository, [CR-DNN](https://github.com/ronaldwesonga/CR-DNN), concerns the broader theoretical investigation of covariance-regularised deep neural networks.

The present package repository focuses specifically on statistical software, scalable numerical algorithms, reproducible implementation, and empirical software evaluation.

## Citation

Ronald Wesonga (2026). *crdnn: Scalable Covariance-Adaptive Neural Classification in R*. R package version 0.0.2.9001.

## License

GNU General Public License, version 3 (GPL-3).

## Author and maintainer

**Ronald Wesonga, PhD**

Data Science Analytics Lab  
Department of Statistics  
College of Science  
Sultan Qaboos University  
Muscat, Oman

- ORCID: [0000-0003-4887-9088](https://orcid.org/0000-0003-4887-9088)
- Email: wesonga@squ.edu.om
- Website: https://www.wesonga.com/