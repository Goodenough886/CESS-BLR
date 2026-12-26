# CESS-BLR-CA | Event-level confidence and adaptive correction

## II-E. Event reliability

A frozen single-channel CESS-BLR fit produces the corrected block $y$, a write mask $W$, and candidate events $k$ with peak $p_k$, half-open bounds $[s_k,e_k)$, detector peak score $z_k$, and detection pass. The controller evaluates all fitted candidates together, before rejecting any. It uses only the input signal $x$ and fit diagnostics. The dimensionless score $Q_k$ ranks reliability without estimating a posterior probability.

Let $\rho(u;l,h)=\min(1,\max(0,(u-l)/(h-l)))$. Define the five components by

$$
\begin{aligned}
a_k &= .60\rho(A_k/d_k;3,8)+.40\rho(z_k;3,8),\\
b_k &= .60[1-\rho(|L_k-R_k|/A_k;.12,.60)]
       +.40[1-\rho(d_k/\sigma;1,1.8)],\\
w_k &= \rho(D_k;45,85)[1-\rho(D_k;185,270)],\\
m_k &= .60\rho(G_k;.81,.98)+.40\rho(\sqrt{r_{k,-}^2 r_{k,+}^2};.65,.97),\\
c_k &=
\begin{cases}
.60\rho(C_k;.68,.94)+.40\min(1,v_k/3), & N_k>0,\\
.50, & N_k=0,
\end{cases}\\
Q_k &= \eta_k(.30a_k+.20b_k+.15w_k+.20m_k+.15c_k).
\end{aligned}
$$

**Amplitude and local scale.** Median-center the frozen zero-phase 12-Hz low-pass output $z[n]$. Orient each peak positively, using positive sign at zero. Extract $2H+1$ points with $H=\operatorname{round}(.30f_s)$, clipping indices to the block. Set $\eta_k=.70$ if any index is clipped and $1$ otherwise. Subtract the line connecting the medians $L_k,R_k$ of the first and last $\max(4,\operatorname{round}(.08 f_s))$ points. Floor the detrended center amplitude $A_k$ and fitted low-frequency background scale $\sigma$ at $\epsilon=\max(10^{-14},10^{-10}\max_n|z[n]|)$. If the fitted scale is unavailable, use $\operatorname{median}|z|/.67449$ before flooring.

For each peak, take the centered low-pass background within $\pm\operatorname{round}(2f_s)$ samples after excluding every candidate's inclusive $\pm H$ neighborhood. If more than $\operatorname{round}(.50 f_s)$ points remain, use their median absolute deviation about the local median divided by $.67448975$. Otherwise use $\sigma$. Clip this estimate to $[.70\sigma,3\sigma]$ to obtain $d_k$.

**Width and morphology.** On each detrended side, count from the center to the first point strictly below half the center height, using its zero-based offset or the side length if absent. Then $D_k=(l_k+r_k-1)1000/f_s$ ms. Event duration $(e_k-s_k)1000/f_s$ ms is recorded separately. Each $r_{k,\pm}^2$ is the squared positive part of the negative correlation with outward sample index, through the first point at or below 12% of center height, or the entire side if absent. Use at least $\max(5,\operatorname{round}(.025 f_s))$ points.

$G_k$ is the largest correlation with 20 asymmetric Gaussians $\exp[-t^2/(2u^2)]$. For integer offset $t<0$, $u=f_s b/1000$ with $b\in\{30,45,60,80,105\}$ ms. For $t\ge0$ multiply $u$ by $r\in\{.75,1,1.4,1.8\}$. Center each waveform and divide by its Euclidean norm floored at $10^{-18}$. At 200 Hz the five widths are exactly 6, 9, 12, 16 and 21 samples. At 200/256 Hz, $H$ is 60/77 and the endpoint median uses 16/20 samples.

**Leave-one-out consensus.** The $N_k$ references are all other non-edge, same-polarity first-pass candidates. $C_k$ is the dot product of the normalized candidate with the re-centered, re-normalized pointwise median of the normalized references. Each individual correlation $\ge .80$ contributes one vote to $v_k$. Without references set $C_k=v_k=0$. No reference crosses a block boundary.

## II-F. Adaptive correction

Independently form a pool of other non-edge first-pass candidates with $Q_j\ge .70$. Let $n_s,n_o$ count its same- and opposite-polarity members. A conflict occurs when $n_o\ge2$ and $n_o\ge .80(n_s+n_o)$. Set $F_k=z_k/\operatorname{median}_{j\in\mathrm{same}} z_j$, or zero for an empty same-polarity subset. A second-pass rescue qualifies ($B_k=1$) exactly when there is no conflict and

$$
n_s\ge2,\qquad v_k\ge2,\qquad C_k\ge.88,\qquad F_k\ge.25,\qquad Q_k\ge.65 .
$$

The prespecified primary controller **CESS-BLR-CA** (Guard) applies the following strength to the fitted subtraction.

$$
g_k=
\begin{cases}
0,&\text{pass 1},\ Q_k<.43,\\
.50+.50\rho(Q_k;.43,.58),&\text{pass 1},\ .43\le Q_k<.58,\\
1,&\text{pass 1},\ Q_k\ge.58,\\
0,&\text{pass 2},\ B_k=0,\\
.25+.25\rho(Q_k;.65,.90),&\text{pass 2},\ B_k=1.
\end{cases}
$$

The polarity veto applies only to rescues in Guard. The disjoint event interiors are $I_k=[s_k+1,e_k-1)$. With $W_{\mathrm{CA}}=\bigcup_{g_k>0}I_k\subseteq W$, the output is $x[n]+g_k(y[n]-x[n])$ on retained interiors and a direct copy of $x[n]$ elsewhere. Unit gain copies $y[n]$ directly. Rejected events leave no write interval. The controller does not refit the estimator.

### Mechanistic comparisons

V1 accepts seeds at $Q_k\ge.43$ and rescues at $v_k\ge2$, $C_k\ge.76$, $Q_k\ge.58$. V2 additionally vetoes conflicting seeds and uses $B_k$ for rescues. Define $h_t=.25+.75\rho(Q_k;.43,t)$, capped at $.85$ only on pass 2.

| Arm | Acceptance | Gain on acceptance |
|---|---|---|
| A0 | Frozen strict-local fit | 1 |
| NoP2 | Separate frozen fit with second pass disabled | 1 |
| P2Only | All seeds and V1 rescues | 1 |
| Gate | V1 | 1 |
| Gain | All | $h_{.80}$ |
| Full | V1 | $h_{.80}$ |
| V2Gate | V2 | 1 |
| V2 | V2 | $h_{.68}$ |
| Guard | Primary rules above | $g_k$ |

### Implementation and verification

The implementation generalizes the 2026-12-19 design from 200 Hz to the base estimator's 64–2048 Hz range. Strict mode admits 200 and 256 Hz. For blocks of at most 3 s the complete frozen short-block output and mask are retained, with the controller bypassed. Inputs shorter than the estimator minimum of 16 samples pass through unchanged. For extreme float64 inputs that risk overflow of squared Fourier magnitudes, the implementation uses a power-of-two unit conversion, restores untouched samples, and limits restored values to the representable range.

Single-block and non-overlapping evaluation return the waveform and diagnostics. The latter reports absolute sample indices and processes a final partial block separately. For long waveform reconstruction, frozen overlap-add uses 30-s windows and 4-s overlap by default. Each sample without a changed, positive-weight contribution is copied from the input. A rejection applies within its own window.

The 200-Hz comparison comprised 14 synthetic 30-s blocks and the first ten archived Klados training rows (133 candidates). All measured features and policy values had zero maximum absolute difference. Decisions and actions matched exactly, and all 216 waveform comparisons across the nine arms were bitwise identical.

For 10- and 30-s synthetic blocks, define $E(c)=\max_n|F(cx)[n]-cF(x)[n]|/\mathrm{RMS}(cx)$ for the primary cleaner $F$. Across $c\in\{.25,3.7\}$, the maximum $E(c)$ was approximately $2.545\times10^{-13}$ at 200 Hz and $4.158\times10^{-13}$ at 256 Hz. Polarity reversal had zero residual. Scores and gains were identical for .25 and −1. At 3.7, floating-point differences reached $2.032\times10^{-14}$ in score and $8.660\times10^{-15}$ in gain, with unchanged actions and support. These are implementation checks without independent-cohort performance estimates.

**Runtime per 30-s block.** Each rate used 20 synthetic signals, five paired repeats and four excluded warm-ups per method. Full calls alternated first position equally on logical CPU 2 with single-thread MKL and OpenMP. Elapsed time was measured by a monotonic performance counter. Overhead uses the ratio of means.

| Rate | CESS-BLR mean (ms) | CA mean (ms) | Mean increase (ms) | Overhead |
|---|---:|---:|---:|---:|
| 200 Hz | 12.811 | 17.040 | 4.229 | 33.01% |
| 256 Hz | 14.429 | 18.467 | 4.037 | 27.98% |

[Controller](../cess_blr_ca/controller.py) · [Standalone tests](../tests/test_standalone_ca.py) · [Independent evaluation](INDEPENDENT_VALIDATION.md)

The verification and timings above describe the source implementation before packaging.
The public package exposes the same block and overlap-add algorithms, plus a
buffered streaming wrapper. The streaming wrapper was outside the cohort evaluation.
