
from flask import Flask, render_template, request
import numpy as np
from scipy import stats
import re
import math

app = Flask(__name__)


def parse_values(data):
    """Convert comma or space separated values into numbers."""
    parts = re.split(r"[,;\s]+", data.strip())

    if not parts or any(part == "" for part in parts):
        raise ValueError("Please enter valid numbers.")

    try:
        values = np.array([float(part) for part in parts])
    except ValueError:
        raise ValueError("Only numerical values are allowed.")

    if not np.all(np.isfinite(values)):
        raise ValueError("Values must be finite numbers.")

    return values


def interpret_correlation(r):
    strength = abs(r)

    if strength < 0.20:
        level = "Very Weak"
    elif strength < 0.40:
        level = "Weak"
    elif strength < 0.60:
        level = "Moderate"
    elif strength < 0.80:
        level = "Strong"
    else:
        level = "Very Strong"

    if r > 0:
        direction = "Positive"
    elif r < 0:
        direction = "Negative"
    else:
        direction = "No"

    if r == 0:
        return "No Linear Correlation"

    return f"{level} {direction} Correlation"


@app.route("/", methods=["GET", "POST"])
def home():

    result = None
    error = None

    x_input = ""
    y_input = ""
    method = "pearson"

    if request.method == "POST":

        x_input = request.form.get("x_values", "")
        y_input = request.form.get("y_values", "")
        method = request.form.get("method", "pearson")

        try:

            x = parse_values(x_input)
            y = parse_values(y_input)

            if len(x) != len(y):
                raise ValueError(
                    "X and Y must contain equal numbers of values."
                )

            if len(x) < 2:
                raise ValueError(
                    "Please enter at least two pairs of values."
                )

            if np.ptp(x) == 0 or np.ptp(y) == 0:
                raise ValueError(
                    "Both datasets must contain varying values."
                )

            # Pearson correlation
            pearson = stats.pearsonr(x, y)

            # Spearman correlation
            spearman = stats.spearmanr(x, y)

            if method not in ["pearson", "spearman"]:
                raise ValueError("Invalid correlation method.")

            if method == "pearson":
                coefficient = float(pearson.statistic)
                p_value = float(pearson.pvalue)
            else:
                coefficient = float(spearman.statistic)
                p_value = float(spearman.pvalue)

            # Linear regression for graph
            regression = stats.linregress(x, y)

            trendline = (
                regression.slope * x + regression.intercept
            )

            result = {
                "coefficient": round(coefficient, 4),
                "p_value": round(p_value, 6),
                "interpretation": interpret_correlation(
                    coefficient
                ),
                "sample_size": len(x),
                "pearson": round(float(pearson.statistic), 4),
                "spearman": round(float(spearman.statistic), 4),
                "x": x.tolist(),
                "y": y.tolist(),
                "trendline": trendline.tolist()
            }

        except ValueError as e:
            error = str(e)

        except Exception:
            error = "Unable to calculate. Please check your data."

    return render_template(
        "index.html",
        result=result,
        error=error,
        x_input=x_input,
        y_input=y_input,
        method=method
    )


if __name__ == "__main__":
    app.run(debug=True)