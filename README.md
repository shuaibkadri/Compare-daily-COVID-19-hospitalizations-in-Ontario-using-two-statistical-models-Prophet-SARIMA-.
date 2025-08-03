# Compare-daily-COVID-19-hospitalizations-in-Ontario-using-two-statistical-models-Prophet-SARIMA-.
Used COVID 19 hospitalization data to compare performance of Prophet and SARIMA

Objective: Compare daily COVID-19 hospitalizations in Ontario using two statistical models (Prophet, SARIMA).
Data Source: Ontario Government Open Data 
https://data.ontario.ca/dataset/8f3a449b-bde5-4631-ada68bd94dbc7d15/resource/e760480e-1f95-4634-a92398161cfb02fa/download/region_hospital_icu_covid_data.csv
Diagnostics:
ADF Test (Augmented Dickey-Fuller): 
ACF/PACF Plots: 
Model fitting & forecasting
Evaluation: Mean Absolute error, comparison between models
Process & Explanation 
Step 1: Importing and preparing data
import pandas as pd
url = "https://data.ontario.ca/dataset/8f3a449b-bde5-4631ada68bd94dbc7d15/resource/e760480e-1f95-4634a92398161cfb02fa/download/region_hospital_icu_covid_data.csv"
df = pd.read_csv(url, parse_dates=['date'])

data = df[["date", "hospitalizations"]].dropna().copy()
data = data.set_index("date")

•	Import Pandas to deal with the data frame
•	Download the data set from the Ontario Government Open Data Portal
•	Read the data (now named “url”) CSV file into a DataFrame (as df)
•	Parse the date column into datetime format for dealing with timeseries data
•	Clean the date i.e take only columns for date and hospitalizations, as we are not working with other data points for this project; drop any rows where hospitalization information is missing by using .dropna() 
•	Use .copy() to make a clean copy of the data set that will be used going forward, this variable will be called ‘data’ (which will be used later)
•	Convert the file ‘data’ so that the column ‘date’ is in the index, this gives a time indexed structure to work with time-series libraries.

The data (“data” and “df” files) now looks like the below
 
 
However, the data set contains region-wise breakdown which needs to be grouped together by collapsing rows with the same date and summing the hospitalization count. 
df['date'] = pd.to_datetime(df['date'])

ontario_df = df.groupby('date')[['hospitalizations']].sum().reset_index()


This now results in a smaller file, with date against hospitalization figures; .reset_index() is needed to ensure that the date column is returned as a normal column and not an index so that the file works with libraries. 

 
Now that we have a workable file i.e Ontario_df; we check the data quality and distribution, there are no null values, hence the file is good for further work. 
 






Step 2: Plotting the Time-Series Graph 
import matplotlib.pyplot as plt

plt.figure(figsize=(14, 5))
plt.plot(ontario_df['date'], ontario_df['hospitalizations'], label='Hospitalizations')
plt.title("Ontario COVID-19 Hospitalizations Over Time")
plt.xlabel("Date")
plt.ylabel("Hospitalized Patients")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

•	Import matplotlib, the standard python plotting library 
•	We use figure size of 14 inches vs 5 inches.
•	Plot ontario_df with date as the x-axis and hospitalization number as the y-axis
•	Add the titles and labels, add grid lines, legends and then show the plot; which is as below,
 
•	This gives us an overview of the trend, trends, seasonality, spikes and volatility. 
•	Spike is visible in early 2022 and interestingly hospitalization continues close to 2025.




Step 3: Using Prophet for time series forecasting 
!pip install prophet
from prophet import Prophet

prophet_df = ontario_df[['date', 'hospitalizations']]. rename(columns={
    'date': 'ds',
    'hospitalizations': 'y'
})
model = Prophet ()
model.fit(prophet_df)

future = model.make_future_dataframe(periods=60)
forecast = model.predict(future)
fig1 = model.plot(forecast)
fig2 = model.plot_components(forecast)

•	Install prophet, a time series forecasting tool from meta, can handle trends, seasonality, holiday effects, missing values and outliers. 
•	Format data for prophet ds=date (independent variable) and  y = value to predict (dependent variable)
•	Fit the model; prophet assumes an additive regression model i.e y(t)=g(t)+s(t)+h(t)+e(t) where by,
g(t) = trend
s(t) = seasonality 
h(t) = holiday effects if available
e(t) = error term
•	make future dates for a period of 60 days, and plot the figure

 
•	Prophet can also model the components of the regression it has obtained, which decomposes the core structural elements of the forecast and plots each separately. 

•	Proceed to evaluate the model.
merged = forecast[['ds', 'yhat']].merge(prophet_df, on='ds', how='left')

compare_df = merged.dropna().copy()

# Calculate error
compare_df['error'] = compare_df['y'] - compare_df['yhat']
compare_df['abs_error'] = compare_df['error'].abs()

# Basic error metrics
mae = compare_df['abs_error'].mean()
print(f"Mean Absolute Error (MAE): {mae:.2f}")

•	Merge prophets forecast with the actual values, we compare only dates werein both the forecast and actual values have a value (i.e drop NA) and proceed to calculate the error. ‘left join’ is important to ensure that the predictions stay intact while aligning them to known actual values from the original data. 
•	Compute Mean Absolute Error, this is MAE = (1/n) *Sum(Yi-Yhati) which tells on average how far the prediction is from the actual values. 
•	We get an MAE of 316.07 implying that on average the forecast is 316.07 patients off from the actual value. To judge this, we compare it to the data at hand, which is as below,
count    1700.000000
mean      821.678235
std       626.356101
min        33.000000
25%       331.500000
50%       698.000000
75%      1170.500000
max      4190.000000

•	The error of 316.07 is 38.5% of the mean and 45.3% of median, thus the forecast was weak and there is room for improvement. This is largely because the forecast has not properly mapped the peak. 


Step 4 : Using SARIMA for Time-Series Forecasting 
import pandas as pd

sarima_df = ontario_df[['date', 'hospitalizations']].copy()
sarima_df['date'] = pd.to_datetime(sarima_df['date'])
sarima_df.set_index('date', inplace=True)

sarima_df = sarima_df.sort_index()

from statsmodels.tsa.stattools import adfuller

result = adfuller(sarima_df['hospitalizations'])
print("ADF Statistic:", result[0])
print("p-value:", result[1])

•	Import pandas (again? Well…), extract the date and hospitalizations column and create a copy for further use in the model, so that the original variable is not affected. 
•	Convert date to datetime format, set the date column as the index then sort to ensure that the data is in chronological order for sake of sanity check.
•	Before we proceed, we check for stationarity, we import the Augmented Dickey Fuller (ADF) test and use it to test for stationarity; we get ADF of -4.3 and p-value of 0.0003 thus the data is stationary enough for SARIMA modelling. 
•	We proceed to plot ACF (auto-correlation function, which shows correlation between a value and its previous lags) and PCF (partial AFC, which shows correlation after removing influence from earlier lags)
 

•	ACF plot has high peaks and tappers off, a sign of non-stationarity or a strong auto-regressive structure; non-stationarity was ruled out so the data has a strong auto-regressive structure.
•	PCF shows AR(1) or AR(2) process; via spikes the first 2 spikes. 
•	We proceed with a (1,0,0) order, proceed to plot as below
from statsmodels.tsa.statespace.sarimax import SARIMAX

model = SARIMAX(sarima_df['hospitalizations'],
                order=(1, 0, 0),
                seasonal_order=(1, 0, 1, 7),
                enforce_stationarity=False,
                enforce_invertibility=False)

sarima_results = model.fit(maxiter=200)
print(sarima_results.summary())

Obtain results as below, 

 
•	Model fits the data but room for refinement, both recent and weekly lag matter, forecast may be inaccurate. 
•	MAE for SARIMA was 26.29


Step 5 : Comparison of the two models used
•	SARIMA gives a lower MAE by a margin, suggesting it is better at fitting the historical values.
•	However, this is in sample only and out-of sample test was not done, SARIMA has possible overfit the data. 
