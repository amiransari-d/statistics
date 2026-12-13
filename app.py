from flask import Flask, render_template, request
import numpy as np
from scipy import stats
import re

app = Flask(__name__)


def parse_values(data):
    """Convert comma, semicolon, or whitespace separated values into numbers."""
    cleaned = data.strip()
    if not cleaned:
        raise ValueError("Please enter valid numbers.")

    parts = re.split(r"[,;\s]+", cleaned)
    if any(part == "" for part in parts):
        raise ValueError("Please check for extra commas or separators.")

    try:
        values = np.array([float(part) for part in parts], dtype=float)
    except ValueError:
        raise ValueError("Only numerical values are allowed.")

    if not np.all(np.isfinite(values)):
        raise ValueError("Values must be finite numbers.")

    return values


def interpret_correlation(r, method="pearson"):
    if np.isnan(r):
        return "Undefined Correlation"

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

    if r == 0:
        return "No Linear Correlation" if method == "pearson" else "No Monotonic Correlation"

    direction = "Positive" if r > 0 else "Negative"
    rel_type = "Linear" if method == "pearson" else "Monotonic"
    return f"{level} {direction} {rel_type} Correlation"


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
            if method not in ["pearson", "spearman"]:
                raise ValueError("Invalid correlation method.")

            x = parse_values(x_input)
            y = parse_values(y_input)

            if len(x) != len(y):
                raise ValueError("X and Y must contain equal numbers of values.")

            min_len = 3 if method == "spearman" else 2
            if len(x) < min_len:
                raise ValueError(f"Please enter at least {min_len} pairs of values for {method}.")

            if np.ptp(x) == 0 or np.ptp(y) == 0:
                raise ValueError("Both datasets must contain varying values.")

            pearson = stats.pearsonr(x, y)
            spearman = stats.spearmanr(x, y)

            pearson_r = float(pearson.statistic)
            pearson_p = float(pearson.pvalue)
            spearman_r = float(spearman.statistic)
            spearman_p = float(spearman.pvalue)

            if method == "pearson":
                coefficient, p_value = pearson_r, pearson_p
            else:
                coefficient, p_value = spearman_r, spearman_p

            # Sorted x for clean trendline plotting
            sort_idx = np.argsort(x)
            x_sorted = x[sort_idx]
            regression = stats.linregress(x, y)
            trendline = regression.slope * x_sorted + regression.intercept

            result = {
                "coefficient": round(coefficient, 4),
                "p_value": round(p_value, 6),
                "interpretation": interpret_correlation(coefficient, method),
                "sample_size": len(x),
                "pearson": round(pearson_r, 4),
                "spearman": round(spearman_r, 4),
                "x": x.tolist(),
                "y": y.tolist(),
                "trendline_x": x_sorted.tolist(),
                "trendline": trendline.tolist(),
            }

        except ValueError as e:
            error = str(e)
        except Exception as e:
            app.logger.error(f"Calculation error: {e}")
            error = "Unable to calculate. Please check your data."

    return render_template(
        "index.html",
        result=result,
        error=error,
        x_input=x_input,
        y_input=y_input,
        method=method,
    )


if __name__ == "__main__":
    app.run(debug=False)