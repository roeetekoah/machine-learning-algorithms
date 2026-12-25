"""Compare fixed step sizes on two objectives from the same starting point."""

import numpy as np

from . import FixedLR, GradientDescent, L1, L2


def main():
    start = [np.sqrt(2), np.e / 3]
    print("Objective     Step     Updates     Final loss     Best loss")
    for objective in (L2, L1):
        for step in (1, 0.1, 0.01, 0.001):
            solver = GradientDescent(FixedLR(step))
            solver.fit(objective(start))
            print(f"{objective.__name__:<9} {step:>8g} {solver.t_:>11}"
                  f" {solver.vals_t_[-1]:>14.5g} {min(solver.vals_t_):>13.5g}")


if __name__ == "__main__":
    main()
