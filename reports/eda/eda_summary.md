# Car price dataset: exploratory analysis

- Source file: `car_prediction_data.csv` (loaded without modifying it)
- Dataset size: **301 rows x 9 columns**
- Target analyzed: **Selling_Price**
- Missing values: **0 cells across all columns**
- Exact duplicate rows: **2**

## Feature types

- Numeric: `Year`, `Selling_Price`, `Present_Price`, `Kms_Driven`, `Owner`
- Categorical: `Car_Name`, `Fuel_Type`, `Seller_Type`, `Transmission`

## Target summary

| Statistic | Value |
| --- | --- |
| count | 301.000 |
| mean | 4.661 |
| std | 5.083 |
| min | 0.100 |
| 25% | 0.900 |
| 50% | 3.600 |
| 75% | 6.000 |
| max | 35.000 |

Target skewness: **2.49**.

The target is strongly right-skewed: its mean (4.66) is above its median (3.60), and the maximum is 35. Most cars are concentrated at lower selling prices, with a thin high-price tail.

## Key findings

- `Present_Price` has a strong positive Pearson correlation with `Selling_Price` (**0.879**); this is an association, not evidence of causation.
- The linear correlations of `Selling_Price` with `Year` (**0.236**), `Kms_Driven` (**0.029**), and `Owner` (**-0.088**) are much weaker in this dataset.
- Categories are imbalanced: 239 records are Petrol, 261 are Manual, and only 2 are CNG. Treat estimates for rare categories cautiously.
- `Car_Name` has 98 distinct values in 301 rows, so it is high-cardinality and many individual models occur infrequently.

## IQR outlier screen

| Numeric feature | Outlier rows | Lower fence | Upper fence |
| --- | --- | --- | --- |
| `Year` | 7 | 2006.000 | 2022.000 |
| `Selling_Price` | 17 | -6.750 | 13.650 |
| `Present_Price` | 14 | -11.850 | 22.950 |
| `Kms_Driven` | 8 | -35650.500 | 99417.500 |
| `Owner` | 11 | 0.000 | 0.000 |

IQR flags are screening indicators, not proof of bad data. `Year` and `Owner` are discrete/code-like fields, so interpret their flags cautiously; `Owner` has an IQR range of zero because most records have value 0.

## Categorical counts

### `Car_Name` (98 distinct values)

Top 10 values only:
| Value | Count |
| --- | --- |
| city | 26 |
| corolla altis | 16 |
| verna | 14 |
| fortuner | 11 |
| brio | 10 |
| ciaz | 9 |
| i20 | 9 |
| innova | 9 |
| grand i10 | 8 |
| Royal Enfield Classic 350 | 7 |

### `Fuel_Type` (3 distinct values)

| Value | Count |
| --- | --- |
| Petrol | 239 |
| Diesel | 60 |
| CNG | 2 |

### `Seller_Type` (2 distinct values)

| Value | Count |
| --- | --- |
| Dealer | 195 |
| Individual | 106 |

### `Transmission` (2 distinct values)

| Value | Count |
| --- | --- |
| Manual | 261 |
| Automatic | 40 |

## Visualizations

- `target_distribution.png`: target histogram and KDE.
- `numeric_boxplots.png`: continuous numeric feature IQR views.
- `categorical_distributions.png`: category counts for low-cardinality categorical fields.
- `correlation_heatmap.png`: pairwise numeric correlations.
- `price_relationships.png`: selling price against current price and mileage.
