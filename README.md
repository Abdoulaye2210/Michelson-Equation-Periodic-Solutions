# Periodic solutions of the Michelson equation

The Michelson equation describes the steady solutions of the Kuramoto-Sivashinsky equation, a model of flame fronts and thin films. This repository computes its odd periodic solutions with Fourier series and follows them when the parameter changes. This is the numerical part of a computer-assisted proof: an accurate approximation, the exact matrix of derivatives, and the rate of decay of the coefficients.

## The equation

```math
y'''+y'+\tfrac12\,y^2=\lambda^2 .
```

An odd solution of period $2\pi/L$ is written $y(t)=\sum_{k\ge1}b_k\,\sin(kLt)$. Putting this series in the equation gives one equation for each cosine:

```math
\tfrac14\sum_{k\ge1}b_k^2=\lambda^2,\qquad
\left(kL-k^3L^3\right)b_k+\tfrac12\,c_k=0,\quad k\ge1,
```

where $c_k$ is the coefficient of $\cos(kLt)$ in $y^2$. The unknowns are $L$ and the $b_k$. The MATLAB files keep the cosines of $y$ too, with the condition $a_1=0$ to fix the origin of time.

## The method

1. The series is cut after $N$ terms and the system is solved by Newton's method. The products in $y^2$ are computed with the fast Fourier transform (MATLAB) or directly (Python).
2. The solution for one value of $\lambda$ is the starting point for the next one. The Python program follows the branch along its arc length and can pass the point where it turns back.
3. The computed solution is checked by a direct integration of the equation over one period.

## Results

<p align="center"><img src="figure.png" width="720" alt="The branch of periodic solutions, and its orbits"></p>

(a) The period against $\lambda$. The branch ends on the gray curve, twice the period of its first part. (b) Orbits along the branch in the plane $(y,y')$.

<p align="center"><img src="orbits.png" width="680" alt="Seventy periodic orbits of the branch in the space of y, y' and y''"></p>

Seventy orbits of the branch, coloured by their period, in the space $(y,y',y'')$, where the equation is a flow in three dimensions.

The files `S1.mat` and `S2.mat` contain two solutions for $\lambda=1$. They belong to the same branch.

| Point of the branch | $\lambda$ | Period |
|:---|---:|---:|
| start, amplitude 0 | 0 | $2\pi$ |
| S1 | 1 | 6.6499336629 |
| the branch turns back | 1.26623 | 7.50 |
| S2 | 1 | 9.2995801361 |
| end | 0.31938 | 12.62117 |

At the end of the branch the period is exactly twice the period 6.31059 of the first solution at the same $\lambda$: the second part of the branch starts there by period doubling.

Integrated over one period from the computed initial values, S1 returns to its starting point up to 4e-12, and S2 up to 6e-12.

## Files

| File | Contents |
|:---|:---|
| `michelson.py` | Newton's method, continuation and the check, in Python |
| `figure.py` | draws `figure.png` and `orbits.png` |
| `plotstyle.py` | the look of the figures |
| `S1.mat`, `S2.mat` | two solutions for $\lambda=1$ |
| `F_michelson.m`, `DF_michelson.m` | the equations and the matrix of their derivatives |
| `newton_michelson.m`<br>`cont_per_michelson.m` | Newton's method and the continuation in $\lambda$ |
| `quadratic_sumFFTee.m`<br>`quadratic_sumFFTeo.m`<br>`quadratic_sumFFToo.m` | products of Fourier series |
| `exp_decay_a_least_square.m`<br>`exp_decay_b_least_square.m`<br>`alg_decay_b_least_square.m` | rate of decay of the coefficients, by least squares |
| `finite_diff_michelson.m`<br>`F_michelson_test.m`<br>`plot_periodic.m` | tests and drawing |
| `Michelson.zip` | the first version of the MATLAB files |

## How to run

In Python:

```
pip install numpy scipy matplotlib
python michelson.py
python figure.py
```

In MATLAB or GNU Octave:

```
load S2
x = newton_michelson(x, 1.01);
cont_per_michelson
```

## References

1. D. Michelson, *Steady solutions of the Kuramoto-Sivashinsky equation*, Physica D 19 (1986), 89-111.
2. W. C. Troy, *The existence of steady solutions of the Kuramoto-Sivashinsky equation*, Journal of Differential Equations 82 (1989), 269-313.

## License

© 2026 Abdoulaye Thiam. The programs, the data, the tables and the figures of this repository are under the [Creative Commons Attribution 4.0 International license](https://creativecommons.org/licenses/by/4.0/) (CC BY 4.0), see the file `LICENSE`. Everybody may use, change and share them, on the condition that the author is named.

## Author

Abdoulaye Thiam, Department of Mathematics, Allen University, Columbia, South Carolina, USA. [ORCID 0009-0009-0731-0718](https://orcid.org/0009-0009-0731-0718)
