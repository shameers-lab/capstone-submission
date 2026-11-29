# Power BI deliverable

`Traffic_Data_Analysis.pbix` is the native dashboard file. `traffic_dashboard_data.csv` is a prepared 48,204-row extract containing 17 exact duplicate rows. The PBIX removes those duplicates before reporting, leaving 48,187 observations in the final model. `Traffic_Power_Query.m` contains repeatable transformations for the original nine-column raw CSV; its source path is a placeholder and must be changed to the location of that raw CSV before refreshing. The dashboard specification and build steps define the required visuals, aggregations, filters, slicers, and units.

## Open and refresh the dashboard

1. Download `Traffic_Data_Analysis.pbix` from the repository and open it in Power BI Desktop.
2. Select **Home → Refresh**. The PBIX uses the [prepared CSV on GitHub](https://raw.githubusercontent.com/shameers-lab/capstone-submission/main/part1_data_analytics/powerbi/traffic_dashboard_data.csv), so refresh requires internet access.
3. If prompted for web credentials, select **Anonymous** and connect. No GitHub credentials are needed for the public CSV.
4. With slicers and filters cleared, confirm that the observation-hours card shows 48,187 and check that the visuals and slicers work.

The unchanged raw CSV is at the repository root. The separate `Traffic_Power_Query.m` query specifies the nine source-column data types, standardizes blank holiday entries to the explicit `None` no-holiday category, filters null timestamps and negative traffic, derives date/year/hour and Celsius temperature, and creates mutually exclusive traffic categories: `<4500` Low, `4500–5500` Medium (inclusive endpoints), and `>5500` High. It flags zero-K temperatures and extreme rainfall, retains their traffic observations, and removes exact duplicate rows across the transformed table. Follow `powerbi_build_steps.md` for the expected visuals, calculations, and raw-source query instructions.
