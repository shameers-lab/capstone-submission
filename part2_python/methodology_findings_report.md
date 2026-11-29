# Part 2 Methodology and Findings Report

## Overview

Part 2 turns the Metro Interstate Traffic Volume CSV into cleaned data, features, figures, and a small command-line application. The pipeline checks the schema, records its cleaning steps, and leaves the original CSV unchanged.

## Methodology

### Data validation and cleaning

The pipeline validates required columns before processing. It checks for the expected schema and raises a clear error if required attributes are missing. After loading the CSV, the pipeline removes duplicate rows and converts numeric fields to numeric data types. Invalid timestamps are detected and logged, while physically impossible values are treated as missing rather than silently dropped: temperature outside 150-400 K, negative traffic volume, rain or snow outside 0-500 mm/hour, and cloud cover outside 0-100 are logged with counts and reasons. The prior tracked input contained a 9,831.3 mm/hour rainfall value, far above the intentionally broad 500 mm/hour ceiling. The pipeline now flags it and median-imputes the field while retaining the traffic observation; the current Part 3 loader independently checks the same bounds.

Missing temperature and traffic-volume values are filled with the median for the same month. Rain, snow, and cloud-cover values use their respective dataset medians. The log records the number of values filled and the method used.

### Feature engineering

The feature engineering step creates time-based variables including hour, weekday, weekend flag, month, and cyclical encodings for time-of-day patterns. Weather features include category encoding for weather_main, clear/rain/snow flags, and a low-visibility indicator based on cloud cover. Continuous features such as temperature and traffic volume are also scaled so that downstream analysis can compare relative magnitudes more effectively.

Traffic-volume quartiles define four congestion categories: Low, Medium, High, and Severe.

The pipeline saves the cleaned source columns separately from the engineered
features under `data/processed/`. This keeps reproducible data stages distinct
from the chart outputs in `figures/`.

### Visualisation

The pipeline generates at least four figures using Matplotlib:

1. average traffic by hour
2. average traffic by weather condition
3. weekday versus weekend comparison
4. temperature versus traffic volume scatter plot

The figures are saved under `figures/`.

## Findings

Traffic varies considerably by hour, with higher averages during commute periods. The weekday/weekend comparison also shows a clear difference.

In the verified weekday/weekend output, average traffic was 3,533.60 vehicles/hour on weekdays and 2,570.51 vehicles/hour on weekends. These are historical averages, not forecasts.

Average traffic also varies across recorded weather categories. The temperature scatter plot shows a weak overall relationship, so temperature alone does not explain the variation. These comparisons do not establish that weather caused the differences.

The verified full-data run used the unchanged source CSV, loaded 48,204 rows, removed 17 exact duplicate rows, and produced 48,187 cleaned rows and 27 engineered columns. Both tracked processed CSVs are outputs of that pipeline run, not projections from one another. The raw CSV is at the repository root for reproducing the run. Its feature quartile thresholds were Q1=1,192.5, Q2=3,379, and Q3=4,933 vehicles: Low is at or below Q1, Medium is above Q1 and at or below Q2, High is above Q2 and at or below Q3, and Severe is above Q3.

## Operational meaning

The hourly and weekday/weekend patterns can help the mobility team choose periods for closer review and inform travel-timing advice. Weather comparisons can help identify conditions worth investigating, but they do not establish an effect on traffic.

## Limitations

This analysis is based on historical traffic and weather observations and is best interpreted as a descriptive, operational study rather than a causal model. The pipeline preserves valid extremes instead of deleting them indiscriminately, which is appropriate for a mobility dataset but also means that unusually high demand periods must be interpreted in context.

## Conclusion

The pipeline produces the cleaned data and features used in Part 3, along with figures and CLI queries for exploring the historical traffic patterns.
