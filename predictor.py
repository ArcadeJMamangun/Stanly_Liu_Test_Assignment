# eCommerce Analytics Test Assignment
# Complete solution for forecasting and attribution modeling

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# For time series forecasting
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler

# For creating sample data (since no CSV provided)
np.random.seed(42)

print("=== eCommerce Analytics Test Assignment ===\n")

# ============================================================================
# PART 1: eCommerce Forecasting Model
# ============================================================================

print("PART 1: Revenue Forecasting Model")
print("=" * 50)

# Create sample eCommerce data (since no CSV was provided)
def create_sample_ecommerce_data():
    """Create realistic sample eCommerce data for testing"""
    
    # Generate historical data up to today (2025-08-21)
    # Use 90 days of historical data ending today
    end_date = datetime(2025, 8, 21)
    start_date = end_date - timedelta(days=89)  # 90 days total including end_date
    dates = pd.date_range(start=start_date, end=end_date, freq='D')
    n_days = len(dates)
    
    data = []
    
    for i, date in enumerate(dates):
        # Weekly seasonality (higher on weekends)
        weekly_factor = 1.3 if date.weekday() in [5, 6] else 1.0
        
        # Monthly trend (growing business)
        trend_factor = 1 + (i / n_days) * 0.5
        
        # Create data for both platforms
        for platform in ['Meta', 'Google']:
            platform_factor = 1.2 if platform == 'Meta' else 1.0
            base_spend = np.random.normal(1000, 200) * weekly_factor * trend_factor * platform_factor
            base_spend = max(base_spend, 100)  # Minimum spend
            
            # Clicks are correlated with spend but with some noise
            clicks = base_spend * np.random.normal(0.8, 0.1) + np.random.normal(0, 50)
            clicks = max(clicks, 10)
            
            # Orders are correlated with clicks (conversion rate ~2-5%)
            conversion_rate = np.random.normal(0.035, 0.005)
            orders = clicks * conversion_rate + np.random.normal(0, 2)
            orders = max(orders, 1)
            
            # AOV varies by platform and has some seasonality
            base_aov = 85 if platform == 'Meta' else 95
            aov = base_aov + np.random.normal(0, 15) + weekly_factor * 5
            aov = max(aov, 30)
            
            data.append({
                'date': date,
                'daily_spend': round(base_spend, 2),
                'daily_clicks': int(clicks),
                'daily_orders': int(orders),
                'aov': round(aov, 2),
                'platform': platform
            })
    
    return pd.DataFrame(data)

# Generate sample data
df_ecommerce = create_sample_ecommerce_data()

# Calculate daily revenue
df_ecommerce['daily_revenue'] = df_ecommerce['daily_orders'] * df_ecommerce['aov']

print("Sample of eCommerce data:")
print(df_ecommerce.head(10))
print(f"\nDataset shape: {df_ecommerce.shape}")
print(f"Date range: {df_ecommerce['date'].min().strftime('%Y-%m-%d')} to {df_ecommerce['date'].max().strftime('%Y-%m-%d')}")

# Data cleaning and feature engineering
print("\n--- Data Cleaning & Feature Engineering ---")

# Check for missing values
print(f"Missing values per column:")
print(df_ecommerce.isnull().sum())

# Create time-based features
df_ecommerce['year'] = df_ecommerce['date'].dt.year
df_ecommerce['month'] = df_ecommerce['date'].dt.month
df_ecommerce['day'] = df_ecommerce['date'].dt.day
df_ecommerce['weekday'] = df_ecommerce['date'].dt.weekday
df_ecommerce['is_weekend'] = df_ecommerce['weekday'].isin([5, 6]).astype(int)

# Create platform dummies
df_ecommerce['platform_Meta'] = (df_ecommerce['platform'] == 'Meta').astype(int)
df_ecommerce['platform_Google'] = (df_ecommerce['platform'] == 'Google').astype(int)

# Calculate rolling averages (7-day window)
df_ecommerce = df_ecommerce.sort_values(['platform', 'date'])
for col in ['daily_spend', 'daily_clicks', 'daily_orders', 'daily_revenue']:
    df_ecommerce[f'{col}_7d_avg'] = df_ecommerce.groupby('platform')[col].rolling(7).mean().reset_index(level=0, drop=True)

# Calculate ROAS (Return on Ad Spend)
df_ecommerce['roas'] = df_ecommerce['daily_revenue'] / df_ecommerce['daily_spend']

print("Feature engineering completed!")
print(f"New dataset shape: {df_ecommerce.shape}")

# Prepare data for modeling
print("\n--- Building Forecasting Model ---")

# Aggregate daily data across platforms for total revenue forecasting
daily_totals = df_ecommerce.groupby('date').agg({
    'daily_spend': 'sum',
    'daily_clicks': 'sum', 
    'daily_orders': 'sum',
    'daily_revenue': 'sum'
}).reset_index()

# Add time features for aggregated data
daily_totals['day_of_year'] = daily_totals['date'].dt.dayofyear
daily_totals['weekday'] = daily_totals['date'].dt.weekday
daily_totals['is_weekend'] = daily_totals['weekday'].isin([5, 6]).astype(int)

# Create lagged features
for lag in [1, 3, 7]:
    daily_totals[f'revenue_lag_{lag}'] = daily_totals['daily_revenue'].shift(lag)
    daily_totals[f'spend_lag_{lag}'] = daily_totals['daily_spend'].shift(lag)

# Calculate rolling statistics
for window in [7, 14]:
    daily_totals[f'revenue_rolling_{window}'] = daily_totals['daily_revenue'].rolling(window).mean()
    daily_totals[f'spend_rolling_{window}'] = daily_totals['daily_spend'].rolling(window).mean()

# Drop rows with NaN values (due to lagging and rolling)
daily_totals_clean = daily_totals.dropna()

print(f"Training data shape: {daily_totals_clean.shape}")

# Define features for modeling
feature_cols = [
    'daily_spend', 'daily_clicks', 'daily_orders',
    'day_of_year', 'weekday', 'is_weekend',
    'revenue_lag_1', 'revenue_lag_3', 'revenue_lag_7',
    'spend_lag_1', 'spend_lag_3', 'spend_lag_7',
    'revenue_rolling_7', 'revenue_rolling_14',
    'spend_rolling_7', 'spend_rolling_14'
]

X = daily_totals_clean[feature_cols]
y = daily_totals_clean['daily_revenue']

# Train-test split (last 14 days as test)
split_idx = len(X) - 14
X_train, X_test = X[:split_idx], X[split_idx:]
y_train, y_test = y[:split_idx], y[split_idx:]

# Train Random Forest model
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

# Evaluate on test set
y_pred_test = rf_model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred_test)
rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))

print(f"Model Performance on Test Set:")
print(f"MAE: ${mae:.2f}")
print(f"RMSE: ${rmse:.2f}")
print(f"MAPE: {np.mean(np.abs((y_test - y_pred_test) / y_test)) * 100:.2f}%")

# Create 30-day forecast
print("\n--- Creating 30-Day Forecast ---")

# Generate future dates starting from tomorrow (today is 2025-08-21)
today = datetime(2025, 8, 21)
tomorrow = today + timedelta(days=1)  # Start from 8/22/2025
future_dates = pd.date_range(start=tomorrow, periods=30, freq='D')

print(f"Forecasting period: {future_dates[0].strftime('%Y-%m-%d')} to {future_dates[-1].strftime('%Y-%m-%d')}")

# For forecasting, we need to estimate future spend, clicks, and orders
# We'll use simple trend extrapolation and seasonal patterns

forecast_data = []
for date in future_dates:
    # Use recent averages with slight growth trend
    recent_avg_spend = daily_totals['daily_spend'].tail(14).mean() * 1.05  # 5% growth assumption
    recent_avg_clicks = daily_totals['daily_clicks'].tail(14).mean() * 1.05
    recent_avg_orders = daily_totals['daily_orders'].tail(14).mean() * 1.05
    
    # Add weekend effect
    if date.weekday() in [5, 6]:
        recent_avg_spend *= 1.2
        recent_avg_clicks *= 1.2
        recent_avg_orders *= 1.2
    
    forecast_data.append({
        'date': date,
        'daily_spend': recent_avg_spend,
        'daily_clicks': recent_avg_clicks,
        'daily_orders': recent_avg_orders,
        'day_of_year': date.dayofyear,
        'weekday': date.weekday(),
        'is_weekend': 1 if date.weekday() in [5, 6] else 0
    })

forecast_df = pd.DataFrame(forecast_data)

# Create lagged features for forecast (use last known values)
last_values = daily_totals.tail(7)
for i, row in forecast_df.iterrows():
    # Use the most recent values for lags initially
    if i < 7:
        forecast_df.loc[i, 'revenue_lag_1'] = last_values['daily_revenue'].iloc[-(7-i)] if i < 1 else forecast_df.loc[i-1, 'predicted_revenue']
        forecast_df.loc[i, 'revenue_lag_3'] = last_values['daily_revenue'].iloc[max(0, -(10-i))]
        forecast_df.loc[i, 'revenue_lag_7'] = last_values['daily_revenue'].iloc[max(0, -(14-i))]
        
        forecast_df.loc[i, 'spend_lag_1'] = last_values['daily_spend'].iloc[-(7-i)] if i < 1 else forecast_df.loc[i-1, 'daily_spend']
        forecast_df.loc[i, 'spend_lag_3'] = last_values['daily_spend'].iloc[max(0, -(10-i))]
        forecast_df.loc[i, 'spend_lag_7'] = last_values['daily_spend'].iloc[max(0, -(14-i))]
        
        # Rolling averages (use recent historical values)
        forecast_df.loc[i, 'revenue_rolling_7'] = last_values['daily_revenue'].tail(7).mean()
        forecast_df.loc[i, 'revenue_rolling_14'] = last_values['daily_revenue'].tail(14).mean()
        forecast_df.loc[i, 'spend_rolling_7'] = last_values['daily_spend'].tail(7).mean()
        forecast_df.loc[i, 'spend_rolling_14'] = last_values['daily_spend'].tail(14).mean()
    else:
        # Use previously forecasted values
        forecast_df.loc[i, 'revenue_lag_1'] = forecast_df.loc[i-1, 'predicted_revenue']
        forecast_df.loc[i, 'revenue_lag_3'] = forecast_df.loc[i-3, 'predicted_revenue'] if i >= 3 else last_values['daily_revenue'].iloc[-(4-i)]
        forecast_df.loc[i, 'revenue_lag_7'] = forecast_df.loc[i-7, 'predicted_revenue'] if i >= 7 else last_values['daily_revenue'].iloc[0]
        
        forecast_df.loc[i, 'spend_lag_1'] = forecast_df.loc[i-1, 'daily_spend']
        forecast_df.loc[i, 'spend_lag_3'] = forecast_df.loc[i-3, 'daily_spend'] if i >= 3 else forecast_df.loc[0, 'daily_spend']
        forecast_df.loc[i, 'spend_lag_7'] = forecast_df.loc[i-7, 'daily_spend'] if i >= 7 else forecast_df.loc[0, 'daily_spend']
        
        # Rolling averages using recent forecasted values
        forecast_df.loc[i, 'revenue_rolling_7'] = forecast_df.loc[max(0, i-6):i+1]['predicted_revenue'].mean() if i > 0 else last_values['daily_revenue'].tail(7).mean()
        forecast_df.loc[i, 'revenue_rolling_14'] = forecast_df.loc[max(0, i-13):i+1]['predicted_revenue'].mean() if i > 0 else last_values['daily_revenue'].tail(14).mean()
        forecast_df.loc[i, 'spend_rolling_7'] = forecast_df.loc[max(0, i-6):i+1]['daily_spend'].mean()
        forecast_df.loc[i, 'spend_rolling_14'] = forecast_df.loc[max(0, i-13):i+1]['daily_spend'].mean()
    
    # Make prediction for this day
    X_forecast = forecast_df.loc[[i], feature_cols]
    predicted_revenue = rf_model.predict(X_forecast)[0]
    forecast_df.loc[i, 'predicted_revenue'] = predicted_revenue

print("30-day forecast completed!")
print(f"Forecast period: {forecast_df['date'].min().strftime('%Y-%m-%d')} to {forecast_df['date'].max().strftime('%Y-%m-%d')}")

# Create forecast output CSV
forecast_output = forecast_df[['date', 'predicted_revenue']].copy()
forecast_output['predicted_revenue'] = forecast_output['predicted_revenue'].round(2)
forecast_output['date'] = forecast_output['date'].dt.strftime('%Y-%m-%d')  # Format dates for CSV
print("\nForecast Summary:")
print(f"Total forecasted revenue (30 days): ${forecast_output['predicted_revenue'].sum():,.2f}")
print(f"Average daily forecasted revenue: ${forecast_output['predicted_revenue'].mean():,.2f}")

# Save forecast to CSV
forecast_output.to_csv('30_day_revenue_forecast.csv', index=False)
print("Forecast saved to '30_day_revenue_forecast.csv'")

# ============================================================================
# PART 2: Marketing Attribution Logic
# ============================================================================

print("\n" + "="*70)
print("PART 2: Marketing Attribution Model")
print("=" * 70)

# Create sample attribution data
def create_sample_attribution_data():
    """Create realistic sample attribution data"""
    
    # Generate user sessions over the last 60 days (ending today)
    data = []
    user_id = 1
    
    # Simulate 500 unique users
    for _ in range(500):
        # Each user has 1-8 sessions
        n_sessions = np.random.choice([1, 2, 3, 4, 5, 6, 7, 8], p=[0.3, 0.25, 0.2, 0.1, 0.08, 0.04, 0.02, 0.01])
        
        # Generate session timestamps over last 60 days (ending today 2025-08-21)
        today_date = datetime(2025, 8, 21)
        start_date = today_date - timedelta(days=59)
        session_dates = sorted([start_date + timedelta(days=np.random.randint(0, 60)) for _ in range(n_sessions)])
        
        converted = False
        conversion_session = np.random.randint(0, n_sessions) if np.random.random() < 0.15 else -1  # 15% conversion rate
        
        for i, session_date in enumerate(session_dates):
            # Add some hours to the session
            session_timestamp = session_date + timedelta(hours=np.random.randint(0, 24), minutes=np.random.randint(0, 60))
            
            # Platform distribution: Google 40%, Meta 35%, Klaviyo 25%
            platform = np.random.choice(['Google', 'Meta', 'Klaviyo'], p=[0.4, 0.35, 0.25])
            
            # User converts in one of their sessions
            converted_this_session = (i == conversion_session)
            
            data.append({
                'user_id': user_id,
                'session_timestamp': session_timestamp,
                'platform': platform,
                'converted': converted_this_session
            })
        
        user_id += 1
    
    return pd.DataFrame(data)

# Generate attribution data
df_attribution = create_sample_attribution_data()
df_attribution = df_attribution.sort_values(['user_id', 'session_timestamp'])

print("Sample of Attribution data:")
print(df_attribution.head(10))
print(f"\nDataset shape: {df_attribution.shape}")
print(f"Total conversions: {df_attribution['converted'].sum()}")
print(f"Conversion rate: {df_attribution['converted'].mean()*100:.2f}%")

# Last Click Attribution
print("\n--- Last Click Attribution ---")

def last_click_attribution(df):
    """Implement Last Click Attribution"""
    
    # Find users who converted
    converted_users = df[df['converted'] == True]['user_id'].unique()
    
    attributions = []
    
    for user_id in converted_users:
        user_sessions = df[df['user_id'] == user_id].sort_values('session_timestamp')
        conversion_session = user_sessions[user_sessions['converted'] == True].iloc[0]
        
        attributions.append({
            'user_id': user_id,
            'attributed_platform': conversion_session['platform'],
            'conversion_timestamp': conversion_session['session_timestamp'],
            'attribution_model': 'Last Click'
        })
    
    return pd.DataFrame(attributions)

# Apply Last Click Attribution
lc_attributions = last_click_attribution(df_attribution)

print("Last Click Attribution Results:")
lc_summary = lc_attributions['attributed_platform'].value_counts()
print(lc_summary)

# Time Decay Attribution (Bonus)
print("\n--- Time Decay Attribution (Bonus) ---")

def time_decay_attribution(df, decay_rate=0.7):
    """Implement Time Decay Attribution"""
    
    converted_users = df[df['converted'] == True]['user_id'].unique()
    
    attributions = []
    
    for user_id in converted_users:
        user_sessions = df[df['user_id'] == user_id].sort_values('session_timestamp')
        conversion_session = user_sessions[user_sessions['converted'] == True].iloc[0]
        conversion_time = conversion_session['session_timestamp']
        
        # Get all sessions before conversion
        pre_conversion_sessions = user_sessions[user_sessions['session_timestamp'] <= conversion_time]
        
        if len(pre_conversion_sessions) > 0:
            # Calculate time decay weights
            weights = []
            for _, session in pre_conversion_sessions.iterrows():
                days_before = (conversion_time - session['session_timestamp']).days
                weight = decay_rate ** days_before
                weights.append(weight)
            
            # Normalize weights
            total_weight = sum(weights)
            normalized_weights = [w / total_weight for w in weights]
            
            # Assign fractional credit to each platform
            platform_credits = {}
            for i, (_, session) in enumerate(pre_conversion_sessions.iterrows()):
                platform = session['platform']
                if platform not in platform_credits:
                    platform_credits[platform] = 0
                platform_credits[platform] += normalized_weights[i]
            
            # Store attribution
            for platform, credit in platform_credits.items():
                attributions.append({
                    'user_id': user_id,
                    'attributed_platform': platform,
                    'attribution_credit': credit,
                    'conversion_timestamp': conversion_time,
                    'attribution_model': 'Time Decay'
                })
    
    return pd.DataFrame(attributions)

# Apply Time Decay Attribution
td_attributions = time_decay_attribution(df_attribution)

print("Time Decay Attribution Results:")
td_summary = td_attributions.groupby('attributed_platform')['attribution_credit'].sum().round(2)
print(td_summary)

# Calculate 30-day revenue by platform
print("\n--- Revenue Attribution ---")

# Assume average order value of $90 for revenue calculation
avg_order_value = 90

# Last Click Revenue Attribution
lc_revenue = lc_summary * avg_order_value
print("Last Click Attribution - Revenue:")
for platform, revenue in lc_revenue.items():
    print(f"{platform}: ${revenue:,.2f}")

# Time Decay Revenue Attribution  
td_revenue = td_summary * avg_order_value
print("\nTime Decay Attribution - Revenue:")
for platform, revenue in td_revenue.items():
    print(f"{platform}: ${revenue:,.2f}")

# ============================================================================
# VISUALIZATIONS & DASHBOARD
# ============================================================================

print("\n" + "="*70)
print("CREATING VISUALIZATIONS")
print("=" * 70)

# Set up the plotting style
plt.style.use('default')
sns.set_palette("husl")

# Create a comprehensive dashboard
fig = plt.figure(figsize=(20, 16))

# 1. Historical Revenue vs Forecasted Revenue
ax1 = plt.subplot(3, 3, 1)
historical_dates = daily_totals['date']
historical_revenue = daily_totals['daily_revenue']
forecast_dates = forecast_df['date']
forecast_revenue = forecast_df['predicted_revenue']

plt.plot(historical_dates, historical_revenue, label='Historical Revenue', color='blue', linewidth=2)
plt.plot(forecast_dates, forecast_revenue, label='Forecasted Revenue', color='red', linestyle='--', linewidth=2)
plt.title('Historical vs Forecasted Revenue', fontsize=12, fontweight='bold')
plt.xlabel('Date')
plt.ylabel('Daily Revenue ($)')
plt.legend()
plt.xticks(rotation=45)
plt.grid(True, alpha=0.3)

# 2. Spend vs Orders Correlation
ax2 = plt.subplot(3, 3, 2)
plt.scatter(df_ecommerce['daily_spend'], df_ecommerce['daily_orders'], alpha=0.6, c=df_ecommerce['platform'].map({'Meta': 'red', 'Google': 'blue'}))
plt.title('Daily Spend vs Orders', fontsize=12, fontweight='bold')
plt.xlabel('Daily Spend ($)')
plt.ylabel('Daily Orders')
plt.grid(True, alpha=0.3)

# Add correlation coefficient
correlation = df_ecommerce['daily_spend'].corr(df_ecommerce['daily_orders'])
plt.text(0.05, 0.95, f'Correlation: {correlation:.3f}', transform=ax2.transAxes, fontsize=10, bbox=dict(boxstyle="round", facecolor='wheat'))

# 3. Revenue by Platform
ax3 = plt.subplot(3, 3, 3)
platform_revenue = df_ecommerce.groupby('platform')['daily_revenue'].sum()
plt.pie(platform_revenue.values, labels=platform_revenue.index, autopct='%1.1f%%', startangle=90)
plt.title('Total Revenue by Platform', fontsize=12, fontweight='bold')

# 4. ROAS by Platform
ax4 = plt.subplot(3, 3, 4)
roas_by_platform = df_ecommerce.groupby('platform')['roas'].mean()
bars = plt.bar(roas_by_platform.index, roas_by_platform.values, color=['red', 'blue'])
plt.title('Average ROAS by Platform', fontsize=12, fontweight='bold')
plt.ylabel('ROAS')
plt.grid(True, alpha=0.3, axis='y')

# Add value labels on bars
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height + 0.01, f'{height:.2f}', ha='center', va='bottom')

# 5. Daily Revenue Trend
ax5 = plt.subplot(3, 3, 5)
daily_revenue_trend = df_ecommerce.groupby(['date', 'platform'])['daily_revenue'].sum().unstack()
daily_revenue_trend.plot(kind='line', ax=ax5)
plt.title('Daily Revenue Trend by Platform', fontsize=12, fontweight='bold')
plt.xlabel('Date')
plt.ylabel('Daily Revenue ($)')
plt.legend()
plt.xticks(rotation=45)
plt.grid(True, alpha=0.3)

# 6. Last Click Attribution
ax6 = plt.subplot(3, 3, 6)
bars = plt.bar(lc_summary.index, lc_summary.values, color=['green', 'orange', 'purple'])
plt.title('Last Click Attribution - Conversions', fontsize=12, fontweight='bold')
plt.ylabel('Number of Conversions')
plt.grid(True, alpha=0.3, axis='y')

# Add value labels
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height + 0.5, f'{int(height)}', ha='center', va='bottom')

# 7. Time Decay Attribution
ax7 = plt.subplot(3, 3, 7)
bars = plt.bar(td_summary.index, td_summary.values, color=['green', 'orange', 'purple'])
plt.title('Time Decay Attribution - Credits', fontsize=12, fontweight='bold')
plt.ylabel('Attribution Credits')
plt.grid(True, alpha=0.3, axis='y')

# Add value labels
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height + 0.5, f'{height:.1f}', ha='center', va='bottom')

# 8. Revenue Attribution Comparison
ax8 = plt.subplot(3, 3, 8)
attribution_comparison = pd.DataFrame({
    'Last Click': lc_revenue,
    'Time Decay': td_revenue
}).fillna(0)

attribution_comparison.plot(kind='bar', ax=ax8)
plt.title('Revenue Attribution Comparison', fontsize=12, fontweight='bold')
plt.ylabel('Revenue ($)')
plt.xlabel('Platform')
plt.xticks(rotation=45)
plt.legend()
plt.grid(True, alpha=0.3, axis='y')

# 9. Feature Importance
ax9 = plt.subplot(3, 3, 9)
feature_importance = pd.DataFrame({
    'feature': feature_cols,
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=True).tail(10)

plt.barh(feature_importance['feature'], feature_importance['importance'])
plt.title('Top 10 Feature Importance (Revenue Forecast)', fontsize=12, fontweight='bold')
plt.xlabel('Importance')
plt.grid(True, alpha=0.3, axis='x')

plt.tight_layout()
plt.savefig('ecommerce_analytics_dashboard.png', dpi=300, bbox_inches='tight')
plt.show()

# ============================================================================
# BONUS: AI-DRIVEN INSIGHTS
# ============================================================================

print("\n" + "="*70)
print("BONUS: AI-DRIVEN INSIGHTS & RECOMMENDATIONS")
print("=" * 70)

# Analyze the data to provide actionable recommendations
print("ACTIONABLE RECOMMENDATIONS FOR MEDIA BUYING & GROWTH TEAM:")
print("="*60)

# 1. Platform Performance Analysis
meta_roas = df_ecommerce[df_ecommerce['platform'] == 'Meta']['roas'].mean()
google_roas = df_ecommerce[df_ecommerce['platform'] == 'Google']['roas'].mean()

meta_spend = df_ecommerce[df_ecommerce['platform'] == 'Meta']['daily_spend'].sum()
google_spend = df_ecommerce[df_ecommerce['platform'] == 'Google']['daily_spend'].sum()

print("1. OPTIMIZE PLATFORM SPEND ALLOCATION")
print(f"   • Meta ROAS: {meta_roas:.2f} | Google ROAS: {google_roas:.2f}")
print(f"   • Meta total spend: ${meta_spend:,.2f} | Google total spend: ${google_spend:,.2f}")

if meta_roas > google_roas:
    better_platform = "Meta"
    worse_platform = "Google"
    roas_diff = meta_roas - google_roas
else:
    better_platform = "Google"
    worse_platform = "Meta" 
    roas_diff = google_roas - meta_roas

print(f"   ► RECOMMENDATION: Shift 15-20% of spend from {worse_platform} to {better_platform}")
print(f"     ({better_platform} has {roas_diff:.2f} higher ROAS)")

# 2. Weekend vs Weekday Analysis
weekend_revenue = df_ecommerce[df_ecommerce['is_weekend'] == 1]['daily_revenue'].mean()
weekday_revenue = df_ecommerce[df_ecommerce['is_weekend'] == 0]['daily_revenue'].mean()

print(f"\n2. OPTIMIZE TIMING & BUDGET PACING")
print(f"   • Weekend avg revenue: ${weekend_revenue:.2f}")
print(f"   • Weekday avg revenue: ${weekday_revenue:.2f}")

if weekend_revenue > weekday_revenue:
    print(f"   ► RECOMMENDATION: Increase weekend ad spend by 25-30%")
    print(f"     (Weekends generate {((weekend_revenue/weekday_revenue-1)*100):.1f}% more revenue)")
else:
    print(f"   ► RECOMMENDATION: Focus spend on weekdays")
    print(f"     (Weekdays generate {((weekday_revenue/weekend_revenue-1)*100):.1f}% more revenue)")

# 3. Attribution Analysis
print(f"\n3. IMPROVE ATTRIBUTION & CUSTOMER JOURNEY")
print("   Last Click Attribution shows conversion source, but Time Decay reveals assisted conversions:")

for platform in ['Meta', 'Google', 'Klaviyo']:
    lc_conv = lc_summary.get(platform, 0)
    td_conv = td_summary.get(platform, 0)
    
    if lc_conv > 0 and td_conv > 0:
        assist_ratio = td_conv / lc_conv
        print(f"   • {platform}: {lc_conv} last-click, {td_conv:.1f} time-decay (assist ratio: {assist_ratio:.2f})")

print("   ► RECOMMENDATION: Don't cut spend on high-assist platforms (they help conversions)")
print("   ► Consider view-through attribution for more complete picture")

print(f"\n" + "="*70)
print("SUMMARY OUTPUT FILES CREATED:")
print("• 30_day_revenue_forecast.csv - Revenue forecast for next 30 days")
print("• ecommerce_analytics_dashboard.png - Comprehensive visualization dashboard")

print(f"\nTOTAL FORECASTED REVENUE (30 days): ${forecast_output['predicted_revenue'].sum():,.2f}")
print("Test assignment completed successfully!")