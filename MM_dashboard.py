import streamlit as st
import datetime as dt
import scipy.stats as si
import scipy.interpolate
from scipy.stats import linregress
import pandas as pd
import requests
import numpy as np
import ccxt
import plotly.express as px
import plotly.graph_objects as go
from scipy.stats import norm
from scipy.interpolate import interp1d, CubicSpline
import logging
import time
from plotly.subplots import make_subplots
import math
import gc

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
st.set_page_config(layout="wide",page_icon="📊", page_title="MM Hedging Dashboard")

# --- Constants ---
BASE_URL = "https://thalex.com/api/v2/public"
INSTRUMENTS_ENDPOINT = "instruments"
URL_INSTRUMENTS = f"{BASE_URL}/{INSTRUMENTS_ENDPOINT}"
MARK_PRICE_ENDPOINT = "mark_price_historical_data"
URL_MARK_PRICE = f"{BASE_URL}/{MARK_PRICE_ENDPOINT}"
TICKER_ENDPOINT = "ticker"
URL_TICKER = f"{BASE_URL}/{TICKER_ENDPOINT}"
COLUMNS = ["ts", "mark_price_open", "mark_price_high", "mark_price_low","mark_price_close", "iv_open", "iv_high", "iv_low", "iv_close","mark_volume" ]
REQUEST_TIMEOUT = 15
TRANSACTION_COST_BPS = 2

# Initialize exchange1 to None before the try-except block
exchange1 = None
try:
    exchange1 = ccxt.bitget({'enableRateLimit': True})
    logging.info("Successfully initialized Bitget exchange (exchange1).")
except Exception as e:
    st.error(f"Failed to connect to Bitget: {e}")
    logging.error(f"Failed to initialize Bitget exchange (exchange1): {e}", exc_info=True)


## Fetch and Filter Functions
@st.cache_data(ttl=600)
def fetch_instruments():
    try:
        resp = requests.get(URL_INSTRUMENTS, timeout=REQUEST_TIMEOUT); resp.raise_for_status()
        return resp.json().get("result", [])
    except Exception as e: st.error(f"Error fetching instruments: {e}"); return []
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed
import streamlit as st
import logging

@st.cache_data(ttl=600, show_spinner=False)  # Cache for 10 minutes
def fetch_ticker_batch(instrument_names):
    """
    Fetch ticker data for multiple instruments in fewer API calls.
    Returns a dictionary mapping instrument_name to ticker data.
    """
    ticker_data = {}
    try:
        # Attempt batch request (assumes API supports comma-separated instrument names)
        params = {"instrument_name": ",".join(instrument_names)}
        response = requests.get(URL_TICKER, params=params, timeout=REQUEST_TIMEOUT)
        response.raise_for_status()
        results = response.json().get("result", {})
        
        # Handle API response format
        if isinstance(results, list):
            ticker_data = {instr: (data if data.get("instrument_name") == instr else {}) 
                          for data in results for instr in instrument_names}
        elif isinstance(results, dict):
            ticker_data = {instr: results.get(instr, {}) for instr in instrument_names}
        else:
            logging.warning("Unexpected ticker batch response format.")
            ticker_data = {instr: {} for instr in instrument_names}
    except Exception as e:
        logging.warning(f"Batch ticker fetch failed: {e}. Falling back to individual requests.")
        # Fallback to concurrent individual requests
        def fetch_single_ticker(instr):
            try:
                r = requests.get(URL_TICKER, params={"instrument_name": instr}, timeout=REQUEST_TIMEOUT)
                r.raise_for_status()
                return instr, r.json().get("result", {})
            except Exception as e_inner:
                logging.warning(f"Error fetching ticker for {instr}: {e_inner}")
                return instr, {}
        
        with ThreadPoolExecutor(max_workers=10) as executor:
            future_to_instr = {executor.submit(fetch_single_ticker, instr): instr for instr in instrument_names}
            for future in as_completed(future_to_instr):
                instr, data = future.result()
                ticker_data[instr] = data
    return ticker_data
@st.cache_data(ttl=600)  # Cache for 10 minutes
def fetch_ticker(instr_name):
    try:
        r = requests.get(URL_TICKER, params={"instrument_name": instr_name}, timeout=REQUEST_TIMEOUT)
        r.raise_for_status()
        return r.json().get("result", {})
    except Exception as e:
        logging.warning(f"Error fetching ticker {instr_name}: {e}")
        return None
def params_historical(instrument_name, days=7):
    now = dt.datetime.now(dt.timezone.utc); start_dt = now - dt.timedelta(days=days)
    return {"from": int(start_dt.timestamp()), "to": int(now.timestamp()), "resolution": "5m", "instrument_name": instrument_name}

@st.cache_data(ttl=60)
def fetch_data(instruments_tuple, historical_lookback_days=7):
    instr = list(instruments_tuple)
    if not instr:
        logging.warning("fetch_data: instruments_tuple is empty.")
        return pd.DataFrame()
    dfs = []
    logging.info(f"fetch_data: Attempting to fetch data for {len(instr)} instruments with a lookback of {historical_lookback_days} days.")

    for name_idx, name in enumerate(instr):
        try:
            current_params = params_historical(name, days=historical_lookback_days)
            if name_idx < 3 or "27JUN25-120000-C" in name: # Example condition
                 logging.info(f"fetch_data: Fetching {name} (Params: {current_params})")

            resp = requests.get(URL_MARK_PRICE, params=current_params, timeout=REQUEST_TIMEOUT)
            resp.raise_for_status()
            raw_json_response = resp.json()
            marks = safe_get_in(["result", "mark"], raw_json_response, default=[])

            if marks:
                df_temp = pd.DataFrame(marks, columns=COLUMNS)
                df_temp["instrument_name"] = name
                if not df_temp.empty and "ts" in df_temp.columns and df_temp["ts"].notna().any():
                    if name_idx < 3 or "27JUN25-120000-C" in name:
                        logging.info(f"fetch_data: Fetched {len(df_temp)} rows for {name}.")
                    dfs.append(df_temp)
                else:
                    logging.warning(f"fetch_data: No valid data rows in response for {name} (empty or no 'ts' column).")
            else:
                logging.warning(f"fetch_data: No 'mark' data array returned for {name}. Full response result keys: {raw_json_response.get('result', {}).keys() if isinstance(raw_json_response.get('result'), dict) else 'N/A'}")

        except requests.exceptions.HTTPError as http_err:
            if http_err.response.status_code == 400:
                logging.warning(f"fetch_data: HTTP 400 (Bad Request) for {name} with lookback {historical_lookback_days} days. Likely no data for this period/instrument. Params: {current_params}")
            else:
                logging.error(f"fetch_data: HTTP error for {name}: {http_err}. Response text: {http_err.response.text if http_err.response else 'N/A'}")
        except Exception as e:
            logging.error(f"fetch_data: General error fetching data for {name}: {e}", exc_info=True)
        time.sleep(0.05)

    if not dfs:
        logging.warning(f"fetch_data: No dataframes were populated after trying all {len(instr)} instruments.")
        return pd.DataFrame()

    try:
        dfc = pd.concat(dfs).reset_index(drop=True)
        logging.info(f"fetch_data: Combined raw data shape before any processing: {dfc.shape}")
        if dfc.empty: return pd.DataFrame()

        dfc['date_time'] = pd.to_datetime(dfc['ts'], unit='s', errors='coerce').dt.tz_localize('UTC')
        dfc = dfc.dropna(subset=['date_time'])
        logging.info(f"fetch_data: Shape after to_datetime and dropna on 'date_time': {dfc.shape}")

        dfc['k'] = dfc['instrument_name'].apply(lambda s: int(s.split('-')[2]) if isinstance(s, str) and len(s.split('-'))>2 and s.split('-')[2].isdigit() else np.nan)
        dfc['option_type'] = dfc['instrument_name'].apply(lambda s: s.split('-')[-1] if isinstance(s, str) and len(s.split('-'))>2 else None)
        dfc['expiry_datetime_col'] = dfc['instrument_name'].apply(lambda s: dt.datetime.strptime(s.split('-')[1], "%d%b%y").replace(tzinfo=dt.timezone.utc, hour=8) if isinstance(s, str) and len(s.split('-'))>1 else pd.NaT)
        logging.info(f"fetch_data: Shape after adding k, option_type, expiry_datetime_col: {dfc.shape}")

        required_cols_for_final_dropna = ['k', 'option_type', 'mark_price_close', 'iv_close', 'expiry_datetime_col']
        initial_row_count_before_final_drop = len(dfc)
        for col_to_check in required_cols_for_final_dropna:
            if col_to_check in dfc.columns:
                nan_count = dfc[col_to_check].isna().sum()
                if nan_count > 0:
                    logging.info(f"fetch_data: Before final dropna, '{col_to_check}' has {nan_count} NaNs (out of {initial_row_count_before_final_drop}).")
            else:
                logging.warning(f"fetch_data: Critical column '{col_to_check}' not found before final dropna!")

        dfc = dfc.dropna(subset=required_cols_for_final_dropna)
        logging.info(f"fetch_data: Final shape after dropna on {required_cols_for_final_dropna}: {dfc.shape}. ({initial_row_count_before_final_drop - len(dfc)} rows dropped)")

        return dfc.sort_values("date_time") if not dfc.empty else pd.DataFrame()
    except Exception as e:
        st.error(f"Error processing fetched data: {e}")
        logging.error(f"fetch_data: Error during final processing/concatenation: {e}", exc_info=True)
        return pd.DataFrame()
# This function MUST be defined before any plotting function that uses it.
def get_scaled_marker_sizes(sizes_raw, min_marker_size_px=5, max_marker_size_px=10):
    if not isinstance(sizes_raw, pd.Series) or sizes_raw.empty:
        return []
    if sizes_raw.isna().all():
        return [min_marker_size_px] * len(sizes_raw)
        
    valid_sizes = sizes_raw.dropna()
    if valid_sizes.empty:
        return [min_marker_size_px] * len(sizes_raw)

    abs_valid_sizes = valid_sizes.abs()

    if len(abs_valid_sizes) == 1 or abs_valid_sizes.max() == abs_valid_sizes.min():
        scaled_values = np.full(len(abs_valid_sizes), (min_marker_size_px + max_marker_size_px) / 2)
    else:
        # Avoid division by zero if all valid sizes are the same after abs()
        if abs_valid_sizes.max() - abs_valid_sizes.min() == 0:
             scaled_values = np.full(len(abs_valid_sizes), (min_marker_size_px + max_marker_size_px) / 2)
        else:
            normalized_sizes = (abs_valid_sizes - abs_valid_sizes.min()) / (abs_valid_sizes.max() - abs_valid_sizes.min())
            scaled_values = min_marker_size_px + normalized_sizes * (max_marker_size_px - min_marker_size_px)

    final_sizes = []
    valid_idx = 0
    for val in sizes_raw: # Iterate original to keep order and NaN positions
        if pd.isna(val):
            final_sizes.append(min_marker_size_px) # Default for NaN
        else:
            # Ensure valid_idx doesn't go out of bounds if scaled_values is shorter
            # (shouldn't happen if logic is correct but good safeguard)
            final_sizes.append(scaled_values.iloc[valid_idx] if valid_idx < len(scaled_values) else min_marker_size_px)
            valid_idx +=1
    return final_sizes
# --- END: Definition of get_scaled_marker_sizes ---
def fetch_funding_rates(exchange_instance, symbol='BTC/USDT', start_time=None, end_time=None):
    if exchange_instance is None:
        logging.warning("fetch_funding_rates: exchange_instance is None, cannot fetch funding rates.")
        return pd.DataFrame()
    try:
        markets = exchange_instance.load_markets()
        if symbol not in markets:
            logging.warning(f"fetch_funding_rates: Symbol {symbol} not found in markets for {exchange_instance.id}")
            return pd.DataFrame()
        since = int(start_time.timestamp() * 1000) if start_time else None
        hist = exchange_instance.fetch_funding_rate_history(symbol=symbol, since=since)
        if not hist:
            logging.info(f"fetch_funding_rates: No funding rate history returned for {symbol}.")
            return pd.DataFrame()
        data = [{'date_time': pd.to_datetime(e['timestamp'], unit='ms', utc=True),
                 'raw_funding_rate': e['fundingRate'],
                 'funding_rate': e['fundingRate'] * 365 * 3}
                for e in hist if not (end_time and pd.to_datetime(e['timestamp'], unit='ms', utc=True) > end_time)]
        return pd.DataFrame(data)
    except Exception as e: logging.error(f"Error fetching funding rates for {symbol}: {e}"); return pd.DataFrame()

def fetch_kraken_data(coin="BTC", days=7, timeframe="5m"):
    try:
        k = ccxt.kraken(); now = dt.datetime.now(dt.timezone.utc); start = now - dt.timedelta(days=days)
        ohlcv = k.fetch_ohlcv(f"{coin}/USD", timeframe=timeframe, since=int(start.timestamp()*1000))
        if not ohlcv: return pd.DataFrame()
        df = pd.DataFrame(ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"])
        df["date_time"] = pd.to_datetime(df["timestamp"], unit="ms", errors='coerce').dt.tz_localize("UTC")
        return df.dropna(subset=['date_time']).sort_values("date_time").reset_index(drop=True)
    except Exception as e: st.error(f"Error fetching Kraken {timeframe} data: {e}"); return pd.DataFrame()

# ===== THIS IS THE CRITICAL FIX =====
def get_valid_expiration_options(current_date_utc, instruments_list, coin):
    """
    Correctly filters expiration dates for the selected coin from the master instrument list.
    """
    if not instruments_list: return []
    exp_dates = set()
    for instr in instruments_list:
        try:
            instr_name = instr.get("instrument_name", "")
            # This 'if' statement is the crucial fix. It ensures we only look at BTC or ETH instruments.
            if instr_name.startswith(f"{coin}-"):
                parts = instr_name.split("-")
                if len(parts) >= 3 and parts[-1] in ['C', 'P']:
                    expiry_date = dt.datetime.strptime(parts[1], "%d%b%y").replace(tzinfo=dt.timezone.utc, hour=8)
                    if expiry_date > current_date_utc:
                        exp_dates.add(expiry_date)
        except Exception:
            continue
    return sorted(list(exp_dates))
# ==================================
def get_option_instruments(instruments, option_type, expiry_str, coin):
    return sorted([i["instrument_name"] for i in instruments if i.get("instrument_name","").startswith(f"{coin}-{expiry_str}") and i.get("instrument_name","").endswith(f"-{option_type}")])

# --- Greek Calculations ---
def compute_delta(row, S, snapshot_time_utc, r=0.0):
    try:
        k, sigma, option_type, expiry_date = row['k'], row['iv_close'], row['option_type'], row['expiry_datetime_col']
        if pd.isna(S) or S<=0 or pd.isna(k) or k<=0 or pd.isna(sigma) or sigma<=0 or pd.isna(option_type) or pd.isna(expiry_date): return np.nan
        if isinstance(expiry_date, pd.Timestamp): expiry_date = expiry_date.to_pydatetime()
        if expiry_date.tzinfo is None: expiry_date = expiry_date.replace(tzinfo=dt.timezone.utc)
        if not isinstance(snapshot_time_utc, dt.datetime): snapshot_time_utc = pd.to_datetime(snapshot_time_utc, utc=True).to_pydatetime()
        if snapshot_time_utc.tzinfo is None: snapshot_time_utc = snapshot_time_utc.replace(tzinfo=dt.timezone.utc)
        T = (expiry_date - snapshot_time_utc).total_seconds() / (365*24*3600)
        if T < 1e-9: return 1.0 if option_type == 'C' and S > k else (-1.0 if option_type == 'P' and S < k else 0.0)
        sigma_sqrt_T = sigma*np.sqrt(T)
        if abs(sigma_sqrt_T) < 1e-12: return 1.0 if option_type == 'C' and S > k else (-1.0 if option_type == 'P' and S < k else 0.0)
        d1 = (np.log(S/k) + (r + 0.5*sigma**2)*T) / sigma_sqrt_T
        if not np.isfinite(d1): return np.nan
        return norm.cdf(d1) if option_type == 'C' else norm.cdf(d1) - 1.0
    except Exception: return np.nan

def compute_gamma(row, S, snapshot_time_utc, r=0.0):
    try:
        k, sigma, expiry_date = row['k'], row['iv_close'], row['expiry_datetime_col']
        if pd.isna(S) or S<=0 or pd.isna(k) or k<=0 or pd.isna(sigma) or sigma<=0 or pd.isna(expiry_date): return np.nan
        if isinstance(expiry_date, pd.Timestamp): expiry_date = expiry_date.to_pydatetime()
        if expiry_date.tzinfo is None: expiry_date = expiry_date.replace(tzinfo=dt.timezone.utc)
        if not isinstance(snapshot_time_utc, dt.datetime): snapshot_time_utc = pd.to_datetime(snapshot_time_utc, utc=True).to_pydatetime()
        if snapshot_time_utc.tzinfo is None: snapshot_time_utc = snapshot_time_utc.replace(tzinfo=dt.timezone.utc)
        T = (expiry_date - snapshot_time_utc).total_seconds() / (365*24*3600)
        sigma_sqrt_T = sigma*np.sqrt(T)
        if T < 1e-9 or abs(sigma_sqrt_T) < 1e-12 or abs(S * sigma_sqrt_T) < 1e-12: return 0.0
        d1 = (np.log(S/k) + (r + 0.5*sigma**2)*T) / sigma_sqrt_T
        if not np.isfinite(d1): return 0.0
        return norm.pdf(d1) / (S*sigma_sqrt_T)
    except Exception: return np.nan

def compute_vega(row, S, snapshot_time_utc, r=0.0):
    try:
        k, sigma, expiry_date = row['k'], row['iv_close'], row['expiry_datetime_col']
        if pd.isna(S) or S<=0 or pd.isna(k) or k<=0 or pd.isna(sigma) or sigma<=0 or pd.isna(expiry_date): return np.nan
        if isinstance(expiry_date, pd.Timestamp): expiry_date = expiry_date.to_pydatetime()
        if expiry_date.tzinfo is None: expiry_date = expiry_date.replace(tzinfo=dt.timezone.utc)
        if not isinstance(snapshot_time_utc, dt.datetime): snapshot_time_utc = pd.to_datetime(snapshot_time_utc, utc=True).to_pydatetime()
        if snapshot_time_utc.tzinfo is None: snapshot_time_utc = snapshot_time_utc.replace(tzinfo=dt.timezone.utc)
        T = (expiry_date - snapshot_time_utc).total_seconds() / (365*24*3600)
        sigma_sqrt_T = sigma*np.sqrt(T)
        if T < 1e-9 or abs(sigma_sqrt_T) < 1e-12 : return 0.0
        d1 = (np.log(S/k) + (r + 0.5*sigma**2)*T) / sigma_sqrt_T
        if not np.isfinite(d1): return 0.0
        return S * norm.pdf(d1) * np.sqrt(T) * 0.01
    except Exception: return np.nan

def compute_charm(row, S, snapshot_time_utc, r=0.0):
    try:
        k, sigma, option_type, expiry_date = row['k'], row['iv_close'], row['option_type'], row['expiry_datetime_col']
        if pd.isna(S) or S<=0 or pd.isna(k) or k<=0 or pd.isna(sigma) or sigma<=0 or pd.isna(option_type) or pd.isna(expiry_date): return np.nan
        if isinstance(expiry_date, pd.Timestamp): expiry_date = expiry_date.to_pydatetime()
        if expiry_date.tzinfo is None: expiry_date = expiry_date.replace(tzinfo=dt.timezone.utc)
        if not isinstance(snapshot_time_utc, dt.datetime): snapshot_time_utc = pd.to_datetime(snapshot_time_utc, utc=True).to_pydatetime()
        if snapshot_time_utc.tzinfo is None: snapshot_time_utc = snapshot_time_utc.replace(tzinfo=dt.timezone.utc)
        T = (expiry_date - snapshot_time_utc).total_seconds() / (365*24*3600)
        sigma_sqrt_T = sigma*np.sqrt(T)
        if T < 1e-9 or abs(sigma_sqrt_T) < 1e-12 or abs(2*T) < 1e-12 : return 0.0
        d1 = (np.log(S/k) + (r + 0.5*sigma**2)*T) / sigma_sqrt_T
        d2 = d1 - sigma_sqrt_T
        if not (np.isfinite(d1) and np.isfinite(d2)): return 0.0
        charm_annual = norm.pdf(d1) * d2 / (2*T)
        return charm_annual / 365.0
    except Exception: return np.nan

def compute_vanna(row, S, snapshot_time_utc, r=0.0):
    try:
        k, sigma, expiry_date = row['k'], row['iv_close'], row['expiry_datetime_col']
        if pd.isna(S) or S<=0 or pd.isna(k) or k<=0 or pd.isna(sigma) or sigma<=0 or pd.isna(expiry_date): return np.nan
        if isinstance(expiry_date, pd.Timestamp): expiry_date = expiry_date.to_pydatetime()
        if expiry_date.tzinfo is None: expiry_date = expiry_date.replace(tzinfo=dt.timezone.utc)
        if not isinstance(snapshot_time_utc, dt.datetime): snapshot_time_utc = pd.to_datetime(snapshot_time_utc, utc=True).to_pydatetime()
        if snapshot_time_utc.tzinfo is None: snapshot_time_utc = snapshot_time_utc.replace(tzinfo=dt.timezone.utc)
        T = (expiry_date - snapshot_time_utc).total_seconds() / (365*24*3600)
        sigma_sqrt_T = sigma*np.sqrt(T)
        if T < 1e-9 or abs(sigma_sqrt_T) < 1e-12 or abs(sigma) < 1e-12: return 0.0
        d1 = (np.log(S/k) + (r + 0.5*sigma**2)*T) / sigma_sqrt_T
        d2 = d1 - sigma_sqrt_T
        if not (np.isfinite(d1) and np.isfinite(d2)): return 0.0
        vanna = -norm.pdf(d1) * d2 / sigma
        return vanna * 0.01
    except Exception: return np.nan

def compute_gex(row, S, oi):
    try:
        gamma_val, oi_val = row.get('gamma'), float(oi) if pd.notna(oi) else np.nan
        if pd.isna(gamma_val) or pd.isna(oi_val) or pd.isna(S) or S <= 0 or oi_val < 0: return np.nan
        return gamma_val * oi_val * (S ** 2) * 0.01
    except Exception: return np.nan

# --- Supporting View Plotting Functions ---
def build_ticker_list(dft_latest, ticker_data):
    if dft_latest.empty: return []
    required_cols = ['instrument_name', 'k', 'option_type', 'delta', 'gamma', 'open_interest']
    if not all(c in dft_latest.columns for c in required_cols):
        logging.warning(f"build_ticker_list: dft_latest missing one or more required columns: {required_cols}. Has: {dft_latest.columns.tolist()}")
        return []
    tl = []
    for _, row in dft_latest.iterrows():
        instr = row['instrument_name']; td = ticker_data.get(instr)
        if not td or td.get('iv') is None: continue
        if any(pd.isna(row[c]) for c in ['delta', 'gamma', 'k', 'open_interest']): continue
        try: tl.append({"instrument": instr, "strike": int(row['k']), "option_type": row['option_type'], "open_interest": float(row['open_interest']), "delta": float(row['delta']), "gamma": float(row['gamma']), "iv": float(td['iv'])})
        except (TypeError, ValueError) as e:
            logging.warning(f"build_ticker_list: Error converting data for {instr}: {e}. Row: {row.to_dict()}")
            continue
    return sorted(tl, key=lambda x: x['strike'])

def plot_delta_balance(ticker_list, spot_price):
    st.subheader("Put vs Call Delta Balance (OI Weighted)")
    if not ticker_list or pd.isna(spot_price): st.info("Data insufficient for Delta Balance plot."); return
    try:
        calls_delta = sum(i["delta"] * i["open_interest"] for i in ticker_list if i["option_type"] == "C" and pd.notna(i["delta"]) and pd.notna(i["open_interest"]))
        puts_delta = sum(i["delta"] * i["open_interest"] for i in ticker_list if i["option_type"] == "P" and pd.notna(i["delta"]) and pd.notna(i["open_interest"]))
        data = pd.DataFrame({'Option Type': ['Calls', 'Puts'], 'Total Weighted Delta': [calls_delta, abs(puts_delta)]})
        fig = px.bar(data, x='Option Type', y='Total Weighted Delta', color='Option Type', color_discrete_map={"Calls": "mediumseagreen", "Puts": "lightcoral"}, title='Put vs Call Delta Balance (OI Weighted)', labels={'Total Weighted Delta': 'Absolute Total Delta * OI'})
        net_delta = calls_delta + puts_delta
        fig.add_annotation(text=f"Net Delta Exposure (Market): {net_delta:,.2f}", align='center', showarrow=False, xref='paper', yref='paper', x=0.5, y=1.05, font=dict(size=14, color="blue" if net_delta > 0 else "red" if net_delta < 0 else "grey"))
        st.plotly_chart(fig, use_container_width=True)
    except Exception as e: st.error(f"Error plotting Delta Balance: {e}")

def plot_open_interest_delta(ticker_list, spot_price):
    st.subheader("Open Interest & Delta Bubble Chart")
    if not ticker_list or pd.isna(spot_price): st.info("Data insufficient for OI & Delta Bubble chart."); return
    try:
        df = pd.DataFrame(ticker_list).dropna(subset=['strike', 'open_interest', 'delta', 'iv'])
        if df.empty: st.info("No valid data for OI & Delta Bubble chart."); return
        df['moneyness'] = df['strike'] / spot_price
        fig = px.scatter(df, x="strike", y="delta", size="open_interest", color="moneyness", color_continuous_scale=px.colors.diverging.RdYlBu_r, range_color=[0.8, 1.2], hover_data=["instrument", "open_interest", "iv"], size_max=50, title=f"Open Interest & Delta by Strike (Size=OI, Color=Moneyness vs Spot={spot_price:.0f})")
        fig.add_vline(x=spot_price, line_dash="dot", line_color="black", annotation_text="Spot")
        fig.add_hline(y=0.5, line_dash="dot", line_color="grey"); fig.add_hline(y=-0.5, line_dash="dot", line_color="grey")
        st.plotly_chart(fig, use_container_width=True)
    except Exception as e: st.error(f"Error plotting OI & Delta Bubble chart: {e}")

def filter_df_by_strike_range(df, spot_price, t_years, multiplier):
    if df.empty or 'k' not in df.columns or 'iv_close' not in df.columns: return df
    if multiplier == float('inf') or pd.isna(spot_price) or pd.isna(t_years): return df
    avg_iv = df['iv_close'].mean(); avg_iv = 0.5 if pd.isna(avg_iv) or avg_iv <=0 else avg_iv
    try:
        exp_term = avg_iv * np.sqrt(max(1e-4, t_years)) * multiplier
        lo, hi = spot_price * np.exp(-exp_term), spot_price * np.exp(exp_term)
        return df[(df['k'] >= lo) & (df['k'] <= hi)].copy()
    except Exception: return df

def plot_intraday_premium_spikes(
    df_options_hist: pd.DataFrame,
    df_spot_hist: pd.DataFrame,
    coin_symbol: str,
    spot_price_latest: float, # Current spot for title
    selected_expiry_str: str
):
    st.subheader(f"Intraday Premium & Spot Price Spikes ({coin_symbol} Options - Expiry: {selected_expiry_str})")
    st.caption("Shows intraday percentage changes in option mark prices alongside spot price movements. Spikes in premiums are highlighted.")

    # Validate inputs
    if df_options_hist.empty: # df_spot_hist can be empty, we'll just not plot spot then
        st.info("Premium Spikes: Historical option data is empty.")
        logging.warning("plot_intraday_premium_spikes: df_options_hist is empty.")
        return
    
    required_option_cols = ['date_time', 'instrument_name', 'k', 'option_type', 'mark_price_close', 'spot_hist']
    if not all(col in df_options_hist.columns for col in required_option_cols):
        missing = [col for col in required_option_cols if col not in df_options_hist.columns]
        st.warning(f"Premium Spikes: Missing required columns in option data: {missing}")
        logging.warning(f"plot_intraday_premium_spikes: Missing columns in option data: {missing}")
        return
    
    if df_spot_hist.empty:
        logging.warning("plot_intraday_premium_spikes: df_spot_hist is empty. Spot price will not be plotted.")
    elif not all(col in df_spot_hist.columns for col in ['date_time', 'close']):
        logging.warning("plot_intraday_premium_spikes: df_spot_hist missing 'date_time' or 'close'. Spot price will not be plotted.")
        df_spot_hist = pd.DataFrame() # Treat as empty if malformed

    # Filter for options with strikes below the spot price at THAT time
    # This was your original logic, keeping it. If you want strikes below *current* spot, adjust.
    df_filtered_options = df_options_hist[df_options_hist['k'] < df_options_hist['spot_hist']].copy()
    if df_filtered_options.empty:
        st.info("Premium Spikes: No options with strikes below their concurrent spot price found in historical data.")
        logging.info("plot_intraday_premium_spikes: No options with K < spot_hist.")
        return

    df_filtered_options['trading_day'] = df_filtered_options['date_time'].dt.date
    df_calls = df_filtered_options[df_filtered_options['option_type'] == 'C'].copy()
    df_puts = df_filtered_options[df_filtered_options['option_type'] == 'P'].copy()

    max_overall_call_spike = 0
    max_overall_call_spike_ts = None
    max_overall_call_spike_strike_label = ""
    max_overall_put_spike = 0
    max_overall_put_spike_ts = None
    max_overall_put_spike_strike_label = ""

    def compute_intraday_changes_and_find_max_spike(df_opt, option_type_label):
        nonlocal max_overall_call_spike, max_overall_call_spike_ts, max_overall_call_spike_strike_label
        nonlocal max_overall_put_spike, max_overall_put_spike_ts, max_overall_put_spike_strike_label

        if df_opt.empty:
            logging.info(f"plot_intraday_premium_spikes: No {option_type_label} options for spike computation.")
            return None, 0, None, ""

        df_opt['pct_change'] = df_opt.groupby(['trading_day', 'instrument_name'])['mark_price_close'].pct_change().fillna(0) * 100
        
        if 'pct_change' not in df_opt.columns or df_opt['pct_change'].abs().max() == 0:
            logging.info(f"plot_intraday_premium_spikes: No valid % changes for {option_type_label}.")
            return df_opt.pivot_table(values='pct_change', index='date_time', columns='instrument_name', aggfunc='mean').fillna(0), 0, None, ""


        # Find the absolute max spike for this option type
        max_spike_value_for_type = 0
        max_spike_ts_for_type = None
        max_spike_instr_for_type = ""
        
        # Iterate through each instrument to find its max spike and the overall max
        df_opt_with_changes = df_opt[df_opt['pct_change'].notna() & (df_opt['pct_change'] != 0)].copy()
        if not df_opt_with_changes.empty:
            # Get the row with the max absolute pct_change
            max_spike_row = df_opt_with_changes.loc[df_opt_with_changes['pct_change'].abs().idxmax()]
            max_spike_value_for_type = max_spike_row['pct_change']
            max_spike_ts_for_type = max_spike_row['date_time']
            max_spike_instr_for_type = max_spike_row['instrument_name']
        
        # Update global max if this type's max is greater
        if option_type_label == "Call":
            if abs(max_spike_value_for_type) > abs(max_overall_call_spike):
                max_overall_call_spike = max_spike_value_for_type
                max_overall_call_spike_ts = max_spike_ts_for_type
                max_overall_call_spike_strike_label = f"{max_spike_instr_for_type} ({max_spike_row.get('k', 'N/A')})"
        elif option_type_label == "Put":
            if abs(max_spike_value_for_type) > abs(max_overall_put_spike):
                max_overall_put_spike = max_spike_value_for_type
                max_overall_put_spike_ts = max_spike_ts_for_type
                max_overall_put_spike_strike_label = f"{max_spike_instr_for_type} ({max_spike_row.get('k', 'N/A')})"


        df_opt['strike_label'] = df_opt['k'].apply(lambda x: f"K {int(x)}")
        df_pivot = df_opt.pivot_table(
            values='pct_change', index='date_time', columns='strike_label', aggfunc='mean'
        ).fillna(0)
        
        return df_pivot, max_spike_value_for_type, max_spike_ts_for_type, max_spike_instr_for_type


    df_calls_pivot, _, _, _ = compute_intraday_changes_and_find_max_spike(df_calls, "Call")
    df_puts_pivot, _, _, _ = compute_intraday_changes_and_find_max_spike(df_puts, "Put")

    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05, # Reduced spacing
        subplot_titles=(f"{coin_symbol} Call Option Premium % Change vs Spot", f"{coin_symbol} Put Option Premium % Change vs Spot"),
        specs=[[{"secondary_y": True}], [{"secondary_y": True}]]
    )
    
    # Determine plot range for options data
    min_ts_options = df_filtered_options['date_time'].min()
    max_ts_options = df_filtered_options['date_time'].max()

    # Filter spot data to match options data range for plotting
    df_spot_plot = pd.DataFrame()
    if not df_spot_hist.empty:
        df_spot_plot = df_spot_hist[
            (df_spot_hist['date_time'] >= min_ts_options) &
            (df_spot_hist['date_time'] <= max_ts_options)
        ].copy()

    # Plot Calls and their max spike
    if df_calls_pivot is not None and not df_calls_pivot.empty:
        for strike_col in df_calls_pivot.columns:
            fig.add_trace(
                go.Scatter(x=df_calls_pivot.index, y=df_calls_pivot[strike_col], name=strike_col, mode='lines', line=dict(width=1), opacity=0.7, legendgroup="calls"),
                row=1, col=1, secondary_y=False
            )
        if max_overall_call_spike_ts:
            fig.add_trace(
                go.Scatter(
                    x=[max_overall_call_spike_ts], y=[max_overall_call_spike],
                    mode='markers+text', name=f"Max Call Spike: {max_overall_call_spike:.2f}%",
                    marker=dict(size=12, color='red', symbol='star'),
                    text=[f"{max_overall_call_spike_strike_label}<br>{max_overall_call_spike:.2f}%"], textposition="top right",
                    legendgroup="calls_spike", showlegend=True
                ), row=1, col=1, secondary_y=False
            )
    else:
        fig.add_annotation(text="No Call Options Data Available", xref="paper", yref="paper", x=0.5, y=0.75, showarrow=False, font_size=12, row=1, col=1)

    if not df_spot_plot.empty:
        fig.add_trace(
            go.Scatter(x=df_spot_plot['date_time'], y=df_spot_plot['close'], name=f"{coin_symbol} Spot", line=dict(color='rgba(255,165,0,0.5)', width=1.5, dash='dash'), legendgroup="spot"), # Orange, semi-transparent
            row=1, col=1, secondary_y=True
        )

    # Plot Puts and their max spike
    if df_puts_pivot is not None and not df_puts_pivot.empty:
        for strike_col in df_puts_pivot.columns:
            fig.add_trace(
                go.Scatter(x=df_puts_pivot.index, y=df_puts_pivot[strike_col], name=strike_col, mode='lines', line=dict(width=1), opacity=0.7, legendgroup="puts"),
                row=2, col=1, secondary_y=False
            )
        if max_overall_put_spike_ts:
            fig.add_trace(
                go.Scatter(
                    x=[max_overall_put_spike_ts], y=[max_overall_put_spike],
                    mode='markers+text', name=f"Max Put Spike: {max_overall_put_spike:.2f}%",
                    marker=dict(size=12, color='blue', symbol='star'),
                    text=[f"{max_overall_put_spike_strike_label}<br>{max_overall_put_spike:.2f}%"], textposition="top right",
                    legendgroup="puts_spike", showlegend=True
                ), row=2, col=1, secondary_y=False
            )
    else:
        fig.add_annotation(text="No Put Options Data Available", xref="paper", yref="paper", x=0.5, y=0.25, showarrow=False, font_size=12, row=2, col=1)

    if not df_spot_plot.empty:
        fig.add_trace(
            go.Scatter(x=df_spot_plot['date_time'], y=df_spot_plot['close'], name=f"{coin_symbol} Spot (hist.)", line=dict(color='rgba(255,165,0,0.5)', width=1.5, dash='dash'), legendgroup="spot", showlegend=False), # Showlegend False to avoid duplicate legend
            row=2, col=1, secondary_y=True
        )

    # General Layout Updates
    fig.update_layout(
        title_text=f"Intraday Option Premium % Change vs Spot Price<br><sup>{coin_symbol} | Spot: ${spot_price_latest:,.2f} | Expiry: {selected_expiry_str}</sup>",
        height=900, # Increased height for better readability
        hovermode='x unified',
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        template="plotly_dark" if st.get_option("theme.base") == "dark" else "plotly_white" # Adapt to streamlit theme
    )
    fig.update_xaxes(showspikes=True, spikecolor="grey", spikethickness=1, spikedash="dot")


    # Y-axis for Premium % Change (Primary)
    fig.update_yaxes(title_text="Premium % Change", row=1, col=1, secondary_y=False, zeroline=True, zerolinewidth=1, zerolinecolor='grey')
    fig.update_yaxes(title_text="Premium % Change", row=2, col=1, secondary_y=False, zeroline=True, zerolinewidth=1, zerolinecolor='grey')

    # Y-axis for Spot Price (Secondary)
    fig.update_yaxes(title_text="Spot Price ($)", row=1, col=1, secondary_y=True, showgrid=False)
    fig.update_yaxes(title_text="Spot Price ($)", row=2, col=1, secondary_y=True, showgrid=False)

    fig.update_xaxes(title_text="Timestamp (UTC)", row=2, col=1)
    
    # Consolidate legends somewhat
    # Names for legend groups: "calls", "puts", "calls_spike", "puts_spike", "spot"
    
    st.plotly_chart(fig, use_container_width=True)


    # Store the PERCENTAGE and the DATE of the max spike in session_state
    if max_overall_call_spike_ts:
        st.session_state['max_spike_call_pct'] = max_overall_call_spike # This is the actual % value
        st.session_state['max_spike_call_date'] = max_overall_call_spike_ts.date() # Store as date object
    else:
        st.session_state['max_spike_call_pct'] = 0.0
        st.session_state['max_spike_call_date'] = None

    if max_overall_put_spike_ts:
        st.session_state['max_spike_put_pct'] = max_overall_put_spike
        st.session_state['max_spike_put_date'] = max_overall_put_spike_ts.date()
    else:
        st.session_state['max_spike_put_pct'] = 0.0
        st.session_state['max_spike_put_date'] = None
 
    col1, col2 = st.columns(2)
    if max_overall_call_spike_ts:
        col1.metric(
            "Max Call Premium Spike", 
            f"{max_overall_call_spike:.2f}%", 
            help=f"Occurred at {max_overall_call_spike_ts.strftime('%Y-%m-%d %H:%M')} for {max_overall_call_spike_strike_label}"
        )
    else:
        col1.metric("Max Call Premium Spike", "N/A")

    if max_overall_put_spike_ts:
        col2.metric(
            "Max Put Premium Spike", 
            f"{max_overall_put_spike:.2f}%",
            help=f"Occurred at {max_overall_put_spike_ts.strftime('%Y-%m-%d %H:%M')} for {max_overall_put_spike_strike_label}"
        )
    else:
        col2.metric("Max Put Premium Spike", "N/A")
# --- Fully Integrated ITM GEX Analysis Functions ---
def compute_and_plot_itm_gex_ratio(dft, df_krak_5m, spot_price_latest, selected_expiry_obj): # <--- ADD selected_expiry_obj
    """
    Computes and plots the In-The-Money (ITM) Put/Call Gamma Exposure (GEX) Ratio.
    GEX is calculated using the spot price at each specific timestamp.
    Also calls plot_gex_dashboard_image_style for an alternative visualization.

    Args:
        dft (pd.DataFrame): Historical options data for the selected expiry.
                            Must contain 'date_time', 'k', 'option_type', 'iv_close', 'open_interest', 'instrument_name'.
                            Must have UTC timezone-aware 'date_time'.
        df_krak_5m (pd.DataFrame): Historical 5-min spot data. Needs 'date_time', 'close'.
                                    Must have UTC timezone-aware 'date_time'.
        spot_price_latest (float): The most recent spot price for the chart title.
        selected_expiry_obj (datetime): The expiry datetime object SELECTED BY THE USER.
    """
    # --- Derive label and coin ---
    expiry_label = "N/A"
    if isinstance(selected_expiry_obj, dt.datetime):
         try:
             expiry_label = selected_expiry_obj.strftime('%d%b%y')
         except ValueError: # Catch potential errors if strftime fails
             logging.error(f"Invalid datetime format in selected_expiry_obj: {selected_expiry_obj}")
             pass # Keep "N/A" on error

    coin = "N/A"
    if not dft.empty and 'instrument_name' in dft.columns:
        try:
            # Still get coin from data - assumes all instruments in dft are for the same coin
            coin = dft['instrument_name'].iloc[0].split('-')[0]
        except IndexError: # Handle cases where split might fail
            logging.warning("Could not parse coin from instrument_name in dft.")
        except Exception as e: # Catch other potential errors
            logging.error(f"Error parsing coin from instrument_name: {e}")

    st.subheader(f"ITM Put/Call GEX Ratio (Expiry: {expiry_label})")
    logging.info(f"Starting ITM Put/Call GEX Ratio calculation for selected expiry: {expiry_label}")

    # --- Input Validation ---
    required_dft_cols = ['date_time', 'k', 'option_type', 'iv_close', 'open_interest', 'instrument_name']
    required_spot_cols = ['date_time', 'close']
    if dft.empty:
        st.warning(f"Cannot compute ITM GEX Ratio for {expiry_label}: Options data ('dft') is empty.")
        return
    if df_krak_5m.empty:
        st.warning(f"Cannot compute ITM GEX Ratio for {expiry_label}: Spot data ('df_krak_5m') is empty.")
        return
    if not all(c in dft.columns for c in required_dft_cols):
        missing = [c for c in required_dft_cols if c not in dft.columns]
        st.warning(f"Cannot compute ITM GEX Ratio for {expiry_label}: Options data missing columns: {', '.join(missing)}.")
        return
    if not all(c in df_krak_5m.columns for c in required_spot_cols):
        missing = [c for c in required_spot_cols if c not in df_krak_5m.columns]
        st.warning(f"Cannot compute ITM GEX Ratio for {expiry_label}: Spot data missing columns: {', '.join(missing)}.")
        return
    # Timezone checks (assuming upstream handles tz-awareness, but this is a good check)
    if not pd.api.types.is_datetime64_any_dtype(dft['date_time']) or dft['date_time'].dt.tz != dt.timezone.utc:
        st.error(f"ITM GEX Ratio Error ({expiry_label}): Options data 'date_time' must be timezone-aware UTC.")
        return
    if not pd.api.types.is_datetime64_any_dtype(df_krak_5m['date_time']) or df_krak_5m['date_time'].dt.tz != dt.timezone.utc:
        st.error(f"ITM GEX Ratio Error ({expiry_label}): Spot data 'date_time' must be timezone-aware UTC.")
        return
    # --- End Input Validation ---

    try:
        # --- Data Preparation: Merge spot price ---
        dft_local = dft.copy()
        spot_local = df_krak_5m.copy() # Use a copy for local operations

        # Ensure sorting for merge_asof
        dft_local = dft_local.sort_values('date_time')
        spot_local = spot_local.sort_values('date_time')

        # Merge spot price onto options data
        logging.info(f"ITM GEX Ratio ({expiry_label}): Merging spot price onto options data...")
        df_merged = pd.merge_asof(
            dft_local,
            spot_local[['date_time', 'close']].rename(columns={'close': 'spot_price'}),
            on='date_time',
            direction='nearest', # Use nearest available spot
            tolerance=pd.Timedelta('5min') # Allow 5 min difference
        )
        logging.info(f"ITM GEX Ratio ({expiry_label}): Merged data shape: {df_merged.shape}")

        # Drop rows where merge failed or essential data is missing BEFORE coercing types
        essential_cols = ['date_time', 'spot_price', 'k', 'option_type', 'iv_close', 'open_interest', 'instrument_name']
        rows_before_drop1 = len(df_merged)
        df_merged = df_merged.dropna(subset=essential_cols)
        rows_after_drop1 = len(df_merged)
        if rows_before_drop1 > rows_after_drop1:
            logging.warning(f"ITM GEX Ratio ({expiry_label}): Dropped {rows_before_drop1 - rows_after_drop1} rows due to NaNs in essential columns after merge.")

        if df_merged.empty:
            st.warning(f"ITM GEX Ratio ({expiry_label}): No valid data remaining after merging spot price and cleaning essential NaNs.")
            return

        # Ensure numeric types, coercing errors to NaN
        numeric_cols = ['spot_price', 'k', 'iv_close', 'open_interest']
        for col_to_convert in numeric_cols:
            df_merged[col_to_convert] = pd.to_numeric(df_merged[col_to_convert], errors='coerce')

        # Drop rows again if numeric coercion failed
        rows_before_drop2 = len(df_merged)
        df_merged = df_merged.dropna(subset=numeric_cols)
        rows_after_drop2 = len(df_merged)
        if rows_before_drop2 > rows_after_drop2:
             logging.warning(f"ITM GEX Ratio ({expiry_label}): Dropped {rows_before_drop2 - rows_after_drop2} rows due to failed numeric conversion.")

        if df_merged.empty:
            st.warning(f"ITM GEX Ratio ({expiry_label}): No valid data remaining after numeric conversion check.")
            return

        # --- Calculate Gamma and GEX per timestamp ---
        logging.info(f"ITM GEX Ratio ({expiry_label}): Calculating Gamma and GEX...")
        with st.spinner(f"Calculating timestamped Gamma & GEX (Expiry: {expiry_label})..."):
            df_merged['gamma'] = df_merged.apply(
                lambda row: compute_gamma(row, row['spot_price'], row['date_time']), axis=1
            )
            df_merged['gex'] = df_merged.apply(
                lambda row: compute_gex(row, row['spot_price'], row['open_interest']), axis=1
            )

        df_merged = df_merged.dropna(subset=['gex']) # Drop rows where GEX calculation failed
        if df_merged.empty:
            st.warning(f"ITM GEX Ratio ({expiry_label}): No valid GEX values after calculation.")
            return

        # --- Identify ITM options per timestamp ---
        df_merged['is_itm_call'] = (df_merged['option_type'] == 'C') & (df_merged['k'] < df_merged['spot_price'])
        df_merged['is_itm_put'] = (df_merged['option_type'] == 'P') & (df_merged['k'] > df_merged['spot_price'])

        # --- Group by timestamp and Aggregate ITM GEX ---
        logging.info(f"ITM GEX Ratio ({expiry_label}): Aggregating GEX per timestamp...")
        grouped = df_merged.groupby('date_time')

        def aggregate_gex(group):
            itm_call_gex = group.loc[group['is_itm_call'], 'gex'].sum(skipna=True)
            itm_put_gex = group.loc[group['is_itm_put'], 'gex'].sum(skipna=True)
            return pd.Series({'total_itm_call_gex': itm_call_gex, 'total_itm_put_gex': itm_put_gex})

        df_agg = grouped.apply(aggregate_gex, include_groups=False).reset_index()

        # --- Calculate Ratio ---
        # Use a small epsilon to avoid division by zero if total_itm_call_gex is 0
        epsilon = 1e-9
        df_agg['itm_gex_ratio'] = df_agg['total_itm_put_gex'] / (df_agg['total_itm_call_gex'] + epsilon)
        # If total_itm_call_gex was actually zero, the ratio would be huge.
        # Replace these extreme values with NaN if desired for cleaner plotting,
        # or cap them if a large ratio is meaningful. For now, keep potentially large ratios.
        df_agg['itm_gex_ratio'].replace([np.inf, -np.inf], np.nan, inplace=True) # Handle true infinities
        df_plot = df_agg.dropna(subset=['itm_gex_ratio']) # Drop rows where ratio is NaN

        min_timestamps_for_plot = 10 # Minimum number of points needed for a meaningful plot
        if df_plot.empty or len(df_plot) < min_timestamps_for_plot:
            st.warning(f"ITM GEX Ratio ({expiry_label}): Insufficient valid ratio data points ({len(df_plot)}) for plot.")
            # Return early if no data for plot, or let it proceed to display latest if one point exists
            return

        # --- Plotting ---
        logging.info(f"ITM GEX Ratio ({expiry_label}): Plotting {len(df_plot)} points...")
        # Merge spot price again onto df_plot for the exact plotting timestamps
        # This ensures the 'close' column for spot price aligns with the 'itm_gex_ratio'
        df_plot = pd.merge_asof(
            df_plot.sort_values('date_time'),
            spot_local[['date_time', 'close']].sort_values('date_time'),
            on='date_time',
            direction='nearest',
            tolerance=pd.Timedelta('5min')
        )
        df_plot = df_plot.dropna(subset=['close']) # Ensure we have spot price for every plotted point
        if df_plot.empty:
            st.warning(f"ITM GEX Ratio ({expiry_label}): Data empty after merge for plot (no spot alignment).")
            return

        fig = make_subplots(specs=[[{"secondary_y": True}]]) # Setup for dual y-axis

        # Plot ITM Put/Call GEX Ratio on the left y-axis
        fig.add_trace(
            go.Scatter(
                x=df_plot['date_time'],
                y=df_plot['itm_gex_ratio'],
                name='ITM Put/Call GEX Ratio',
                mode='lines',
                line=dict(color='mediumseagreen', width=1.5),
                fill='tozeroy', # Fill area from y=0
                fillcolor='rgba(60, 179, 113, 0.3)' # Semi-transparent green
            ),
            secondary_y=False
        )

        # Plot Spot Price on the right y-axis
        fig.add_trace(
            go.Scatter(
                x=df_plot['date_time'],
                y=df_plot['close'], # This is spot_price from the merge
                name=f'{coin} Spot Price',
                mode='lines',
                line=dict(color='cornflowerblue', width=2)
            ),
            secondary_y=True
        )

        title_coin = coin if coin != "N/A" else "Crypto"
        title_text = f"{title_coin} Intraday - ${spot_price_latest:,.2f}, ITM PUT/CALL GEX Ratio"
        fig.update_layout(
            title=title_text,
            height=500,
            xaxis_title="Date (UTC)",
            yaxis_title="Ratio",
            yaxis2_title="Price",
            legend=dict(orientation="h", yanchor="bottom", y=-0.2, xanchor="center", x=0.5),
            hovermode='x unified',
            plot_bgcolor='rgba(17, 17, 17, 1)', # Dark background
            paper_bgcolor='rgba(17, 17, 17, 1)',
            font=dict(color='lightgrey'),
            xaxis=dict(gridcolor='rgba(68, 68, 68, 0.5)'), # Darker grid lines
            yaxis=dict(gridcolor='rgba(68, 68, 68, 0.5)'),
            yaxis2=dict(showgrid=False) # No grid for secondary axis
        )
        fig.update_xaxes(tickformat="%m/%d\n%H:%M", nticks=10) # Match image x-axis
        fig.update_yaxes(rangemode='tozero', secondary_y=False, zeroline=True, zerolinewidth=1, zerolinecolor='grey')

        # Set y-axis range for spot price dynamically
        if not df_plot.empty and 'close' in df_plot.columns:
            min_price_plot = df_plot['close'].min()
            max_price_plot = df_plot['close'].max()
            if pd.notna(min_price_plot) and pd.notna(max_price_plot): # Check if min/max are valid
                fig.update_yaxes(range=[min_price_plot * 0.99, max_price_plot * 1.01], secondary_y=True)

        st.plotly_chart(fig, use_container_width=True)
        logging.info(f"Successfully plotted ITM Put/Call GEX Ratio for {expiry_label}.")

        # --- Display latest ratio value ---
        if not df_plot.empty:
            latest_ratio = df_plot['itm_gex_ratio'].iloc[-1]
            st.metric("Latest ITM Put/Call GEX Ratio", f"{latest_ratio:.2f}" if pd.notna(latest_ratio) else "N/A")
            if pd.notna(latest_ratio):
                st.caption("Interpretation: Ratio > 1 may accelerate drops. Ratio < 1 may accelerate rallies due to ITM option gamma.")
        else:
            st.warning("Could not display latest ITM Put/Call GEX Ratio value.")

        # +++ CALL THE NEW STYLED PLOT FUNCTION HERE +++
        #if not df_plot.empty:
            # df_plot should now contain 'date_time', 'itm_gex_ratio', and 'close' (spot price)
            #plot_gex_dashboard_image_style(df_plot_data=df_plot,
                                           #spot_price_latest=spot_price_latest,
                                           #coin_symbol=coin,
                                           #expiry_label_for_title=expiry_label)
        #else:
            #logging.warning(f"Skipping styled GEX plot for {expiry_label} as df_plot is empty.")
        # +++++++++++++++++++++++++++++++++++++++++++++++

    except Exception as e:
        st.error(f"Error computing or plotting ITM Put/Call GEX Ratio for {expiry_label}: {e}")
        logging.error(f"Error in compute_and_plot_itm_gex_ratio ({expiry_label}): {e}", exc_info=True)
#+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
def plot_gex_dashboard_image_style(df_plot_data, spot_price_latest, coin_symbol, expiry_label_for_title):
    st.subheader(f"Alternative GEX Dashboard View (Expiry: {expiry_label_for_title})")
    if df_plot_data.empty or not all(col in df_plot_data.columns for col in ['date_time', 'itm_gex_ratio', 'close']):
        st.info("Alternative GEX: Data insufficient."); return
    df_plot = df_plot_data.copy().dropna(subset=['itm_gex_ratio', 'close'])
    if df_plot.empty or len(df_plot) < 2: st.info("Alternative GEX: Not enough data."); return
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=df_plot['date_time'], y=df_plot['itm_gex_ratio'], name='ITM P/C GEX Ratio', line=dict(color='dodgerblue', width=2)), secondary_y=False)
    fig.add_trace(go.Scatter(x=df_plot['date_time'], y=df_plot['close'], name=f'{coin_symbol} Price', line=dict(color='mediumseagreen', width=1.5), fill='tozeroy', fillcolor='rgba(60,179,113,0.2)'), secondary_y=True)
    title = f"{coin_symbol} Intraday - ${spot_price_latest:,.2f}, ITM P/C GEX Ratio (Exp: {expiry_label_for_title})"
    fig.update_layout(title=title, height=600, plot_bgcolor='rgba(17,17,17,1)', paper_bgcolor='rgba(17,17,17,1)', font_color='lightgrey', legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1), xaxis_title="Date (UTC)", yaxis_title="Ratio", yaxis2_title="Price ($)", hovermode='x unified')
    st.plotly_chart(fig, use_container_width=True)
# Example structure for compute_theta (you'll need to fill in the BS formula)
def compute_theta(row, S, snapshot_time_utc, r=0.0):
    try:
        k, sigma, option_type, expiry_date = row['k'], row['iv_close'], row['option_type'], row['expiry_datetime_col']
        # ... (same initial checks and T calculation as in compute_delta/gamma/vega) ...
        if T < 1e-9: return 0.0 # No time decay at expiry
        if pd.isna(sigma) or sigma <=0: return np.nan

        # Black-Scholes d1 and d2
        sigma_sqrt_T = sigma * np.sqrt(T)
        if abs(sigma_sqrt_T) < 1e-12: return 0.0 
        d1 = (np.log(S / k) + (r + 0.5 * sigma**2) * T) / sigma_sqrt_T
        d2 = d1 - sigma_sqrt_T

        if not (np.isfinite(d1) and np.isfinite(d2)): return np.nan

        N_prime_d1 = norm.pdf(d1) # N'(d1)

        if option_type == 'C':
            theta_yearly = - (S * N_prime_d1 * sigma) / (2 * np.sqrt(T)) - r * k * np.exp(-r * T) * norm.cdf(d2)
        elif option_type == 'P':
            theta_yearly = - (S * N_prime_d1 * sigma) / (2 * np.sqrt(T)) + r * k * np.exp(-r * T) * norm.cdf(-d2)
        else:
            return np.nan
        
        return theta_yearly / 365.0 # Theta per day
    except Exception:
        return np.nan

def compute_delta1(row, S, snapshot_time_utc, funding_rate=0.0, is_perpetual=False):
    instr_name = row.get('instrument_name', 'N/A')
    option_type = row.get('option_type')
    k = row.get('k')
    sigma = row.get('iv_close')
    expiry_date = row.get('expiry_datetime_col')

    if pd.isna(S) or S <= 1e-9 or pd.isna(k) or k <= 1e-9 or pd.isna(option_type) or option_type not in ['C', 'P'] or pd.isna(funding_rate) or pd.isna(sigma) :
        return np.nan
    if not is_perpetual and pd.isna(expiry_date):
        return np.nan

    if sigma < 1e-7:
        if option_type == 'C': return 1.0 if S > k else 0.0
        return -1.0 if S < k else 0.0

    T_eff = 0.0
    if is_perpetual:
        T_eff = 7.0 / 365.0
    else:
        if isinstance(expiry_date, pd.Timestamp): expiry_date_dt = expiry_date.to_pydatetime()
        elif isinstance(expiry_date, dt.datetime): expiry_date_dt = expiry_date
        else:
            logging.error(f"compute_delta1: Invalid expiry_date type for {instr_name}: {type(expiry_date)}")
            return np.nan

        if expiry_date_dt.tzinfo is None: expiry_date_dt = expiry_date_dt.replace(tzinfo=dt.timezone.utc)

        if not isinstance(snapshot_time_utc, dt.datetime):
            try:
                snapshot_time_utc_dt = pd.to_datetime(snapshot_time_utc, utc=True).to_pydatetime()
            except Exception as e_ts:
                logging.error(f"compute_delta1: Could not convert snapshot_time_utc to datetime for {instr_name}: {snapshot_time_utc}, Error: {e_ts}")
                return np.nan
        else:
            snapshot_time_utc_dt = snapshot_time_utc

        if snapshot_time_utc_dt.tzinfo is None: snapshot_time_utc_dt = snapshot_time_utc_dt.replace(tzinfo=dt.timezone.utc)

        T_eff = (expiry_date_dt - snapshot_time_utc_dt).total_seconds() / (365.0 * 24.0 * 3600.0)

    if T_eff < 1e-9:
        if option_type == 'C': return 1.0 if S > k else 0.0
        return -1.0 if S < k else 0.0

    try:
        sigma_sqrt_T = sigma * math.sqrt(T_eff)
        if abs(sigma_sqrt_T) < 1e-12:
            if option_type == 'C': return 1.0 if S > k else 0.0
            return -1.0 if S < k else 0.0

        if S <= 0 or k <=0: return np.nan
        log_S_K = np.log(S / k)
        if not np.isfinite(log_S_K):
            logging.warning(f"compute_delta1: log(S/K) is not finite for {instr_name}. S={S}, K={k}")
            return np.nan

        r_eff = funding_rate

        d1_numerator = log_S_K + (r_eff + 0.5 * sigma**2) * T_eff
        d1 = d1_numerator / sigma_sqrt_T
        if not np.isfinite(d1):
            logging.warning(f"compute_delta1: d1 is not finite for {instr_name}. d1_num={d1_numerator}, sigma_sqrt_T={sigma_sqrt_T}")
            return np.nan

        delta_val = si.norm.cdf(d1) if option_type == 'C' else si.norm.cdf(d1) - 1.0
        if not np.isfinite(delta_val):
            logging.warning(f"compute_delta1: delta_val is not finite for {instr_name}. d1={d1}")
            return np.nan
        return delta_val
    except OverflowError:
        logging.error(f"OverflowError in compute_delta1 for {instr_name} S={S} K={k} T_eff={T_eff} IV={sigma} FR={funding_rate}. Potentially very large S/K or T_eff.")
        if option_type == 'C': return 1.0 if S > k else 0.0
        return -1.0 if S < k else 0.0
    except Exception as e:
        logging.error(f"Error in compute_delta1 for {instr_name} S={S} K={k} T_eff={T_eff} IV={sigma} FR={funding_rate}: {e}", exc_info=True)
        return np.nan


# --- Delta Hedging Classes (Full Definitions from Original Script) ---
class HedgeThalex:
    def __init__(self, df_historical, spot_df, symbol="BTC", base_threshold=0.20, use_dynamic_threshold=False, iv_threshold_sensitivity=0.1, iv_low_ref=0.40, min_threshold=0.05, max_threshold=0.50, use_dynamic_hedge_size=False, min_hedge_ratio=0.50, max_hedge_ratio=1.0, iv_hedge_size_sensitivity=0.5, iv_high_ref=0.80, transaction_cost_bps=2):
        self.df_historical = df_historical.copy(); self.spot_df = spot_df.copy(); self.symbol = symbol.upper()
        self.base_threshold = abs(float(base_threshold)); self.use_dynamic_threshold = use_dynamic_threshold; self.iv_threshold_sensitivity = iv_threshold_sensitivity; self.iv_low_ref = iv_low_ref; self.min_threshold = abs(float(min_threshold)); self.max_threshold = abs(float(max_threshold)); self.use_dynamic_hedge_size = use_dynamic_hedge_size; self.min_hedge_ratio = max(0.0, min(1.0, float(min_hedge_ratio))); self.max_hedge_ratio = max(0.0, min(1.0, float(max_hedge_ratio))); self.iv_hedge_size_sensitivity = iv_hedge_size_sensitivity; self.iv_high_ref = iv_high_ref
        self.delta_history = []; self.hedge_actions = []; self.cumulative_hedge_delta = 0.0
        self.transaction_cost_bps = transaction_cost_bps
        self.cumulative_pnl = 0.0; self.cumulative_trading_costs = 0.0

        if self.symbol not in ["BTC", "ETH"]: raise ValueError("Incorrect symbol")
        req_hist_cols = ['date_time', 'instrument_name', 'k', 'option_type', 'iv_close', 'open_interest', 'expiry_datetime_col', 'mark_price_close']
        if self.df_historical.empty or not all(c in self.df_historical.columns for c in req_hist_cols):
            missing_cols = [c for c in req_hist_cols if c not in self.df_historical.columns]
            raise ValueError(f"HedgeThalex: df_historical missing columns: {missing_cols}")
        if self.spot_df.empty or 'close' not in self.spot_df.columns or 'date_time' not in self.spot_df.columns: raise ValueError("HedgeThalex: spot_df must contain 'close' and 'date_time'")

    def _calculate_option_delta_at_ts(self, option_row, spot_price_at_ts, timestamp_at_ts, risk_free_rate):
        return compute_delta(option_row, spot_price_at_ts, timestamp_at_ts, risk_free_rate)

    def _get_current_mm_book_state(self, timestamp, spot_price):
        log_trigger_date = pd.to_datetime("2025-06-10 00:00:00+00:00") 
        should_log_details = timestamp == log_trigger_date or \
                             timestamp == (log_trigger_date - pd.Timedelta(minutes=5)) or \
                             timestamp == (log_trigger_date + pd.Timedelta(minutes=5))

        try:
            df_at_ts_initial = self.df_historical[self.df_historical['date_time'] == timestamp]
            if should_log_details:
                logging.info(f"HedgeThalex._get_current_mm_book_state ({timestamp}): Initial options at ts: {len(df_at_ts_initial)}")

            df_at_ts = df_at_ts_initial[df_at_ts_initial['expiry_datetime_col'] > timestamp].copy()
            if should_log_details:
                logging.info(f"HedgeThalex._get_current_mm_book_state ({timestamp}): Active options (expiry > ts): {len(df_at_ts)}")

            if df_at_ts.empty: return 0.0, 0.0, 0.0, np.nan
            risk_free_rate = st.session_state.get('risk_free_rate_input', 0.0)
            df_at_ts['delta_calc'] = df_at_ts.apply(lambda row: self._calculate_option_delta_at_ts(row, spot_price, timestamp, risk_free_rate), axis=1)
            df_at_ts['gamma_calc'] = df_at_ts.apply(lambda row: compute_gamma(row, spot_price, timestamp, risk_free_rate), axis=1)
            valid_ivs = df_at_ts['iv_close'].dropna(); avg_iv = valid_ivs.mean() if not valid_ivs.empty else np.nan

            if should_log_details:
                for col_check in ['delta_calc', 'gamma_calc', 'open_interest', 'mark_price_close']:
                    if col_check in df_at_ts.columns:
                        logging.info(f"HedgeThalex._get_current_mm_book_state ({timestamp}): NaNs in '{col_check}': {df_at_ts[col_check].isna().sum()}")
                    else:
                        logging.warning(f"HedgeThalex._get_current_mm_book_state ({timestamp}): Column '{col_check}' not found before dropna.")

            df_at_ts_cleaned = df_at_ts.dropna(subset=['delta_calc', 'gamma_calc', 'open_interest', 'mark_price_close'])
            if should_log_details:
                logging.info(f"HedgeThalex._get_current_mm_book_state ({timestamp}): Options after dropna on greeks/oi/price: {len(df_at_ts_cleaned)}")
                if df_at_ts_cleaned.empty and not df_at_ts.empty:
                     logging.warning(f"HedgeThalex._get_current_mm_book_state ({timestamp}): All options dropped after greeks/oi/price NaN check.")

            if df_at_ts_cleaned.empty: return 0.0, 0.0, 0.0, avg_iv

            mm_book_value = -(df_at_ts_cleaned['mark_price_close'] * df_at_ts_cleaned['open_interest']).sum(skipna=True)
            mm_book_delta = -(df_at_ts_cleaned['delta_calc'] * df_at_ts_cleaned['open_interest']).sum(skipna=True)
            mm_book_gamma = -(df_at_ts_cleaned['gamma_calc'] * df_at_ts_cleaned['open_interest']).sum(skipna=True)
            total_oi_in_book = df_at_ts_cleaned['open_interest'].sum(skipna=True)

            if should_log_details:
                logging.info(f"HedgeThalex._get_current_mm_book_state ({timestamp}): Value={mm_book_value:.2f}, Delta={mm_book_delta:.4f}, Gamma={mm_book_gamma:.4f}, AvgIV={avg_iv:.4f}, TotalOI={total_oi_in_book:.2f}, NumOptions={len(df_at_ts_cleaned)}")

            return mm_book_value, mm_book_delta, mm_book_gamma, avg_iv
        except Exception as e:
            logging.error(f"Error in _get_current_mm_book_state (HedgeThalex) at {timestamp}: {e}", exc_info=True)
            return np.nan, np.nan, np.nan, np.nan

    def _delta_hedge_step(self, timestamp, spot_price, current_mm_book_delta, avg_iv):
        if pd.isna(current_mm_book_delta): return 0.0
        current_net_delta_exposure = current_mm_book_delta + self.cumulative_hedge_delta
        current_threshold = self.base_threshold
        if self.use_dynamic_threshold and not pd.isna(avg_iv):
            dynamic_part = self.iv_threshold_sensitivity * (avg_iv - self.iv_low_ref)
            current_threshold = max(self.min_threshold, min(self.max_threshold, self.base_threshold + dynamic_part))
        trade_cost_this_step = 0.0; hedge_amount_delta_units = 0.0; sign = None
        if current_net_delta_exposure > current_threshold:
            excess_delta = current_net_delta_exposure - current_threshold
            hedge_amount_delta_units = -excess_delta; sign = 'sell'
        elif current_net_delta_exposure < -current_threshold:
            shortfall_delta = current_net_delta_exposure - (-current_threshold)
            hedge_amount_delta_units = -shortfall_delta; sign = 'buy'
        else: return 0.0
        actual_trade_size_underlying = hedge_amount_delta_units; current_hedge_ratio = 1.0
        if self.use_dynamic_hedge_size and not pd.isna(avg_iv):
            iv_range_for_ratio = max(1e-6, self.iv_high_ref - self.iv_low_ref)
            iv_pos_in_range = max(0, min(1, (avg_iv - self.iv_low_ref) / iv_range_for_ratio))
            target_ratio = self.min_hedge_ratio + (self.max_hedge_ratio - self.min_hedge_ratio) * iv_pos_in_range
            current_hedge_ratio = max(self.min_hedge_ratio, min(self.max_hedge_ratio, target_ratio))
            actual_trade_size_underlying *= current_hedge_ratio
        if abs(actual_trade_size_underlying) > 1e-9:
            self.cumulative_hedge_delta += actual_trade_size_underlying
            trade_notional = abs(actual_trade_size_underlying * spot_price)
            trade_cost_this_step = trade_notional * (self.transaction_cost_bps / 10000.0)
            self.cumulative_trading_costs += trade_cost_this_step
            delta_after_hedge = current_mm_book_delta + self.cumulative_hedge_delta
            action = {'timestamp': timestamp, 'action': sign, 'size_underlying': abs(actual_trade_size_underlying), 'spot_price_at_trade': spot_price, 'delta_before_trade_in_step': current_net_delta_exposure, 'delta_after_trade_in_step': delta_after_hedge, 'threshold_used': current_threshold, 'hedge_ratio_used': current_hedge_ratio, 'avg_iv_at_ts': avg_iv, 'trade_cost': trade_cost_this_step}
            self.hedge_actions.append(action)
        return trade_cost_this_step

    def run_loop(self, days=5):
        self.delta_history = []; self.hedge_actions = []; self.cumulative_hedge_delta = 0.0
        self.cumulative_pnl = 0.0; self.cumulative_trading_costs = 0.0
        
        if self.df_historical.empty or self.spot_df.empty:
            logging.info(f"{self.__class__.__name__}.run_loop: df_historical or spot_df is empty at start. Exiting.")
            return pd.DataFrame(), pd.DataFrame()

        latest_hist_ts = self.df_historical['date_time'].max()
        latest_spot_ts = self.spot_df['date_time'].max()
        if pd.isna(latest_hist_ts) or pd.isna(latest_spot_ts):
            logging.info(f"{self.__class__.__name__}.run_loop: latest_hist_ts ({latest_hist_ts}) or latest_spot_ts ({latest_spot_ts}) is NaN. Exiting.")
            return pd.DataFrame(), pd.DataFrame()
        
        settling_period = pd.Timedelta(minutes=15) 
        effective_latest_hist_ts = latest_hist_ts - settling_period
        effective_latest_spot_ts = latest_spot_ts - settling_period
        latest_timestamp = min(effective_latest_hist_ts, effective_latest_spot_ts)

        min_portfolio_ts = self.df_historical['date_time'].min()
        min_spot_ts = self.spot_df['date_time'].min()
        if pd.isna(min_portfolio_ts) or pd.isna(min_spot_ts):
            logging.info(f"{self.__class__.__name__}.run_loop: min_portfolio_ts ({min_portfolio_ts}) or min_spot_ts ({min_spot_ts}) is NaN. Exiting.")
            return pd.DataFrame(), pd.DataFrame()
        min_data_ts = max(min_portfolio_ts, min_spot_ts)

        potential_start_timestamp = latest_timestamp - pd.Timedelta(days=days)
        start_timestamp = max(potential_start_timestamp, min_data_ts)

        if start_timestamp >= latest_timestamp:
            logging.info(f"{self.__class__.__name__}.run_loop: start_timestamp ({start_timestamp}) >= latest_timestamp ({latest_timestamp}). No sim range. Exiting.")
            return pd.DataFrame(), pd.DataFrame()
        logging.info(f"{self.__class__.__name__}.run_loop: Simulation period from {start_timestamp} to {latest_timestamp}.")

        sim_options_df = self.df_historical[
            (self.df_historical['date_time'] >= start_timestamp) &
            (self.df_historical['date_time'] <= latest_timestamp)
        ].copy()
        sim_spot_df = self.spot_df[
            (self.spot_df['date_time'] >= start_timestamp) &
            (self.spot_df['date_time'] <= latest_timestamp) 
        ].copy()

        if sim_options_df.empty or sim_spot_df.empty:
            logging.info(f"{self.__class__.__name__}.run_loop: sim_options_df (empty: {sim_options_df.empty}) or sim_spot_df (empty: {sim_spot_df.empty}) is empty for range. Exiting.")
            return pd.DataFrame(), pd.DataFrame()

        loop_driving_timestamps = sorted(sim_options_df['date_time'].unique())
        if not loop_driving_timestamps:
            logging.info(f"{self.__class__.__name__}.run_loop: No unique timestamps in sim_options_df. Exiting.")
            return pd.DataFrame(), pd.DataFrame()

        spot_for_sim_loop = pd.merge_asof(
            pd.DataFrame({'date_time': loop_driving_timestamps}),
            sim_spot_df[['date_time', 'close']].sort_values('date_time'),
            on='date_time', direction='nearest', tolerance=pd.Timedelta('15min')
        )
        spot_for_sim_loop['close'] = spot_for_sim_loop['close'].ffill().bfill()
        spot_for_sim_loop = spot_for_sim_loop.dropna(subset=['close'])

        if spot_for_sim_loop.empty:
            logging.info(f"{self.__class__.__name__}.run_loop: spot_for_sim_loop is empty. Exiting.")
            return pd.DataFrame(), pd.DataFrame()

        final_sim_timestamps = sorted(spot_for_sim_loop['date_time'].unique())
        if not final_sim_timestamps:
            logging.info(f"{self.__class__.__name__}.run_loop: No final_sim_timestamps. Exiting.")
            return pd.DataFrame(), pd.DataFrame()

        if len(final_sim_timestamps) > 1:
            num_points_to_trim = 1 
            if len(final_sim_timestamps) > num_points_to_trim : 
                logging.info(f"{self.__class__.__name__}.run_loop: Original num timestamps: {len(final_sim_timestamps)}. Trimming last {num_points_to_trim} point(s).")
                final_sim_timestamps = final_sim_timestamps[:-num_points_to_trim]
                if not final_sim_timestamps: 
                    logging.info(f"{self.__class__.__name__}.run_loop: Timestamps empty after trimming. Exiting.")
                    return pd.DataFrame(), pd.DataFrame()
            else:
                logging.info(f"{self.__class__.__name__}.run_loop: Not enough timestamps ({len(final_sim_timestamps)}) to trim {num_points_to_trim} point(s). Proceeding with all.")
        
        portfolio_m2m_start_of_prev_step = np.nan
        
        for i, ts in enumerate(final_sim_timestamps):
            try:
                spot_price_series = spot_for_sim_loop.loc[spot_for_sim_loop['date_time'] == ts, 'close']
                if spot_price_series.empty:
                    logging.warning(f"{self.__class__.__name__} ({ts}): Spot price not found. Skipping step.")
                    portfolio_m2m_start_of_prev_step = np.nan 
                    continue
                spot_price_at_ts = spot_price_series.iloc[0]
                
                if pd.isna(spot_price_at_ts) or spot_price_at_ts <= 0:
                    logging.warning(f"{self.__class__.__name__} ({ts}): Invalid spot price ({spot_price_at_ts}). Skipping.")
                    portfolio_m2m_start_of_prev_step = np.nan
                    continue

                mm_book_val_at_ts, mm_book_delta_at_ts, _, avg_iv_at_ts = self._get_current_mm_book_state(ts, spot_price_at_ts)

                if pd.isna(mm_book_delta_at_ts) or pd.isna(mm_book_val_at_ts):
                    logging.warning(f"{self.__class__.__name__} ({ts}): MM book delta or value is NaN. Skipping step.")
                    self.delta_history.append({ 'timestamp': ts, 'spot_price': spot_price_at_ts, 
                                               'mm_option_book_value': np.nan, 
                                               'pnl_step': 0, 'cumulative_pnl': self.cumulative_pnl, 'cumulative_trading_costs': self.cumulative_trading_costs, 
                                               'mm_option_book_delta': np.nan, 'cumulative_hedge_delta': self.cumulative_hedge_delta, 'net_portfolio_delta': np.nan, 'avg_iv': avg_iv_at_ts, 'threshold_used': np.nan, 
                                               'hedge_ratio_used': np.nan, 'net_portfolio_delta_after_step': np.nan})
                    portfolio_m2m_start_of_prev_step = np.nan 
                    continue
                
                m2m_options_and_old_hedge = mm_book_val_at_ts + (self.cumulative_hedge_delta * spot_price_at_ts)
                
                pnl_from_m2m_change = 0.0
                if not pd.isna(portfolio_m2m_start_of_prev_step):
                    pnl_from_m2m_change = m2m_options_and_old_hedge - portfolio_m2m_start_of_prev_step
                    if abs(pnl_from_m2m_change) > 500000 and i < 5: # Arbitrary large PNL check for early steps
                        logging.warning(f"{self.__class__.__name__} ({ts}): Large PNL M2M change: {pnl_from_m2m_change:.2f}. Current M2M_Opt+OldHedge: {m2m_options_and_old_hedge:.2f}, Prev M2M_Opt+NewHedge-Cost: {portfolio_m2m_start_of_prev_step:.2f}")

                hedge_delta_before_this_step_trade = self.cumulative_hedge_delta 
                trade_cost_for_step = self._delta_hedge_step(ts, spot_price_at_ts, mm_book_delta_at_ts, avg_iv_at_ts)
                
                pnl_this_step_net = pnl_from_m2m_change - trade_cost_for_step
                self.cumulative_pnl += pnl_this_step_net

                portfolio_m2m_start_of_prev_step = mm_book_val_at_ts + (self.cumulative_hedge_delta * spot_price_at_ts) - trade_cost_for_step
                                
                net_delta_before_hedge_this_step = mm_book_delta_at_ts + hedge_delta_before_this_step_trade
                net_delta_after_hedge_this_step = mm_book_delta_at_ts + self.cumulative_hedge_delta
                
                threshold_used_for_log = np.nan; hedge_ratio_used_for_log = np.nan
                if self.hedge_actions and self.hedge_actions[-1]['timestamp'] == ts:
                    threshold_used_for_log = self.hedge_actions[-1]['threshold_used']
                    hedge_ratio_used_for_log = self.hedge_actions[-1]['hedge_ratio_used']
                elif self.use_dynamic_threshold and not pd.isna(avg_iv_at_ts):
                    dynamic_part_log = self.iv_threshold_sensitivity * (avg_iv_at_ts - self.iv_low_ref)
                    threshold_used_for_log = max(self.min_threshold, min(self.max_threshold, self.base_threshold + dynamic_part_log))
                else: threshold_used_for_log = self.base_threshold
                if pd.isna(hedge_ratio_used_for_log) : hedge_ratio_used_for_log = 1.0 if not self.use_dynamic_hedge_size else np.nan


                self.delta_history.append({
                    'timestamp': ts, 'spot_price': spot_price_at_ts, 
                    'mm_option_book_delta': mm_book_delta_at_ts,
                    'mm_option_book_value': mm_book_val_at_ts, 
                    'cumulative_hedge_delta': self.cumulative_hedge_delta, 
                    'net_portfolio_delta': net_delta_before_hedge_this_step, 
                    'avg_iv': avg_iv_at_ts, 'threshold_used': threshold_used_for_log,
                    'hedge_ratio_used': hedge_ratio_used_for_log,
                    'pnl_step': pnl_this_step_net, 
                    'cumulative_pnl': self.cumulative_pnl,
                    'cumulative_trading_costs': self.cumulative_trading_costs, 
                    'net_portfolio_delta_after_step': net_delta_after_hedge_this_step,
                })

            except Exception as e_loop_iter:
                logging.error(f"Error in {self.__class__.__name__} simulation loop iteration at timestamp {ts}: {e_loop_iter}", exc_info=True)
                self.delta_history.append({'timestamp': ts, 'spot_price': np.nan, 
                                           'mm_option_book_value': np.nan, 
                                           'mm_option_book_delta': np.nan, 'cumulative_hedge_delta': self.cumulative_hedge_delta, 'net_portfolio_delta': np.nan, 'avg_iv': np.nan, 'threshold_used': np.nan, 'hedge_ratio_used': np.nan, 'pnl_step': 0, 'cumulative_pnl': self.cumulative_pnl, 'cumulative_trading_costs': self.cumulative_trading_costs, 'net_portfolio_delta_after_step': np.nan})
                portfolio_m2m_start_of_prev_step = np.nan 

        return pd.DataFrame(self.delta_history), pd.DataFrame(self.hedge_actions)

class MatrixHedgeThalex:
    def __init__(self, df_historical, spot_df, symbol="BTC", transaction_cost_bps=2):
        self.df_historical = df_historical.copy(); self.spot_df = spot_df.copy(); self.symbol = symbol.upper()
        self.portfolio_state = []; self.hedge_actions = []; self.current_hedge_n1 = 0.0; self.current_B = 0.0
        self.transaction_cost_bps = transaction_cost_bps
        self.cumulative_pnl = 0.0; self.cumulative_trading_costs = 0.0
        req_hist_cols = ['date_time', 'instrument_name', 'k', 'option_type', 'iv_close', 'open_interest', 'mark_price_close', 'expiry_datetime_col']
        if self.df_historical.empty or not all(c in self.df_historical.columns for c in req_hist_cols):
            missing_cols = [c for c in req_hist_cols if c not in self.df_historical.columns]
            raise ValueError(f"MatrixHedgeThalex: df_historical missing columns: {missing_cols}")
        if self.spot_df.empty or 'close' not in self.spot_df.columns or 'date_time' not in self.spot_df.columns: raise ValueError("MatrixHedgeThalex: spot_df must contain 'close' and 'date_time'")

    def _get_mm_portfolio_value_delta(self, timestamp, spot_price):
        log_trigger_date = pd.to_datetime("2025-06-10 00:00:00+00:00") 
        should_log_details = timestamp == log_trigger_date or \
                             timestamp == (log_trigger_date - pd.Timedelta(minutes=5)) or \
                             timestamp == (log_trigger_date + pd.Timedelta(minutes=5))
        try:
            df_at_ts_initial = self.df_historical[self.df_historical['date_time'] == timestamp]
            if should_log_details:
                logging.info(f"MatrixHedgeThalex._get_mm_portfolio_value_delta ({timestamp}): Initial options at ts: {len(df_at_ts_initial)}")

            df_at_ts = df_at_ts_initial[df_at_ts_initial['expiry_datetime_col'] > timestamp].copy()
            if should_log_details:
                logging.info(f"MatrixHedgeThalex._get_mm_portfolio_value_delta ({timestamp}): Active options (expiry > ts): {len(df_at_ts)}")

            if df_at_ts.empty: return 0.0, 0.0

            risk_free_rate = st.session_state.get('risk_free_rate_input', 0.0)
            if not {'mark_price_close', 'open_interest', 'k', 'iv_close', 'option_type', 'expiry_datetime_col'} <= set(df_at_ts.columns):
                logging.error(f"MatrixHedgeThalex._get_mm_portfolio_value_delta ({timestamp}): df_at_ts missing required columns for greeks. Has: {df_at_ts.columns.tolist()}")
                return np.nan, np.nan 

            df_at_ts['option_value_abs'] = df_at_ts['mark_price_close'] * df_at_ts['open_interest']
            df_at_ts['option_delta_calc'] = df_at_ts.apply(lambda row: compute_delta(row, spot_price, timestamp, risk_free_rate), axis=1)
            df_at_ts['option_delta_abs'] = df_at_ts['option_delta_calc'] * df_at_ts['open_interest']

            df_at_ts_cleaned = df_at_ts.dropna(subset=['option_value_abs', 'option_delta_abs'])
            if should_log_details:
                 logging.info(f"MatrixHedgeThalex._get_mm_portfolio_value_delta ({timestamp}): Options after dropna on value/delta_abs: {len(df_at_ts_cleaned)}")
                 if df_at_ts_cleaned.empty and not df_at_ts.empty:
                      logging.warning(f"MatrixHedgeThalex._get_mm_portfolio_value_delta ({timestamp}): All options dropped after NaN check on value/delta_abs.")

            if df_at_ts_cleaned.empty: return 0.0, 0.0

            mm_option_book_value = -df_at_ts_cleaned['option_value_abs'].sum(skipna=True)
            mm_option_book_delta = -df_at_ts_cleaned['option_delta_abs'].sum(skipna=True)
            total_oi_in_book = df_at_ts_cleaned['open_interest'].sum(skipna=True)

            if should_log_details:
                logging.info(f"MatrixHedgeThalex._get_mm_portfolio_value_delta ({timestamp}): Value={mm_option_book_value:.2f}, Delta={mm_option_book_delta:.4f}, TotalOI={total_oi_in_book:.2f}, NumOptions={len(df_at_ts_cleaned)}")

            return mm_option_book_value, mm_option_book_delta
        except Exception as e:
            logging.error(f"Error in _get_mm_portfolio_value_delta (MatrixHedgeThalex) at {timestamp}: {e}", exc_info=True)
            return np.nan, np.nan

    def _solve_hedge_system(self, spot_price, mm_book_value, mm_book_delta):
        if pd.isna(spot_price) or pd.isna(mm_book_value) or pd.isna(mm_book_delta): return np.nan, np.nan
        try:
            target_n1 = -mm_book_delta
            target_B = -mm_book_value - (target_n1 * spot_price)
            return target_B, target_n1
        except Exception as e: logging.error(f"Error solving matrix hedge system (MatrixHedgeThalex): {e}"); return np.nan, np.nan

    def run_loop(self, days=5):
        if self.df_historical.empty or self.spot_df.empty:
            logging.info(f"{self.__class__.__name__}.run_loop: df_historical or spot_df is empty. Exiting.")
            return pd.DataFrame(), pd.DataFrame()

        latest_hist_ts = self.df_historical['date_time'].max()
        latest_spot_ts = self.spot_df['date_time'].max()
        if pd.isna(latest_hist_ts) or pd.isna(latest_spot_ts):
            logging.info(f"{self.__class__.__name__}.run_loop: latest_hist_ts or latest_spot_ts is NaN. Exiting.")
            return pd.DataFrame(), pd.DataFrame()

        settling_period = pd.Timedelta(minutes=15)
        effective_latest_hist_ts = latest_hist_ts - settling_period
        effective_latest_spot_ts = latest_spot_ts - settling_period
        latest_timestamp = min(effective_latest_hist_ts, effective_latest_spot_ts)

        min_portfolio_ts = self.df_historical['date_time'].min()
        min_spot_ts = self.spot_df['date_time'].min()
        if pd.isna(min_portfolio_ts) or pd.isna(min_spot_ts):
            logging.info(f"{self.__class__.__name__}.run_loop: min_portfolio_ts or min_spot_ts is NaN. Exiting.")
            return pd.DataFrame(), pd.DataFrame()
        min_data_ts = max(min_portfolio_ts, min_spot_ts)

        potential_start_timestamp = latest_timestamp - pd.Timedelta(days=days)
        start_timestamp = max(potential_start_timestamp, min_data_ts)

        if start_timestamp >= latest_timestamp:
            logging.info(f"{self.__class__.__name__}.run_loop: start_timestamp >= latest_timestamp. No sim range. Exiting.")
            return pd.DataFrame(), pd.DataFrame()
        logging.info(f"{self.__class__.__name__}.run_loop: Simulation period from {start_timestamp} to {latest_timestamp}.")

        sim_options_df = self.df_historical[
            (self.df_historical['date_time'] >= start_timestamp) &
            (self.df_historical['date_time'] <= latest_timestamp)
        ].copy()
        sim_spot_df = self.spot_df[
            (self.spot_df['date_time'] >= start_timestamp) &
            (self.spot_df['date_time'] <= latest_timestamp)
        ].copy()

        if sim_options_df.empty or sim_spot_df.empty:
            logging.info(f"{self.__class__.__name__}.run_loop: sim_options_df or sim_spot_df is empty for range. Exiting.")
            return pd.DataFrame(), pd.DataFrame()

        loop_driving_timestamps = sorted(sim_options_df['date_time'].unique())
        if not loop_driving_timestamps:
            logging.info(f"{self.__class__.__name__}.run_loop: No unique timestamps in sim_options_df. Exiting.")
            return pd.DataFrame(), pd.DataFrame()

        spot_for_sim = pd.merge_asof(
            pd.DataFrame({'date_time': loop_driving_timestamps}),
            sim_spot_df[['date_time', 'close']].sort_values('date_time'),
            on='date_time', direction='nearest', tolerance=pd.Timedelta('10min')
        )
        spot_for_sim['close'] = spot_for_sim['close'].ffill().bfill()
        spot_for_sim = spot_for_sim.dropna(subset=['date_time', 'close'])
        if spot_for_sim.empty:
            logging.info(f"{self.__class__.__name__}.run_loop: spot_for_sim is empty. Exiting.")
            return pd.DataFrame(), pd.DataFrame()

        final_timestamps = sorted(spot_for_sim['date_time'].unique())
        if not final_timestamps:
            logging.info(f"{self.__class__.__name__}.run_loop: No final_timestamps. Exiting.")
            return pd.DataFrame(), pd.DataFrame()

        if len(final_timestamps) > 1:
            num_points_to_trim = 1
            if len(final_timestamps) > num_points_to_trim:
                logging.info(f"{self.__class__.__name__}.run_loop: Original num timestamps: {len(final_timestamps)}. Trimming last {num_points_to_trim} point(s).")
                final_timestamps = final_timestamps[:-num_points_to_trim]
                if not final_timestamps:
                    logging.info(f"{self.__class__.__name__}.run_loop: Timestamps empty after trimming. Exiting.")
                    return pd.DataFrame(), pd.DataFrame()
            else:
                logging.info(f"{self.__class__.__name__}.run_loop: Not enough timestamps to trim. Proceeding with all.")

        self.portfolio_state = []; self.hedge_actions = []
        self.current_hedge_n1 = 0.0; self.current_B = 0.0
        self.cumulative_pnl = 0.0; self.cumulative_trading_costs = 0.0
        trade_tolerance_n1 = 1e-3
        prev_portfolio_total_value_m2m = np.nan
        is_first_valid_step_matrix = True

        for ts_idx, ts in enumerate(final_timestamps):
            try:
                spot_price_series = spot_for_sim.loc[spot_for_sim['date_time'] == ts, 'close']
                if spot_price_series.empty:
                    logging.warning(f"{self.__class__.__name__} ({ts}): Spot price not found. Skipping.")
                    continue
                spot_price_at_ts = spot_price_series.iloc[0]

                if pd.isna(spot_price_at_ts) or spot_price_at_ts <= 0:
                    logging.warning(f"{self.__class__.__name__} ({ts}): Invalid spot price ({spot_price_at_ts}). Skipping.")
                    continue
                
                mm_book_value_at_ts, mm_book_delta_at_ts = self._get_mm_portfolio_value_delta(timestamp=ts, spot_price=spot_price_at_ts)
                if pd.isna(mm_book_value_at_ts) or pd.isna(mm_book_delta_at_ts):
                    logging.warning(f"{self.__class__.__name__} ({ts}): MM book value or delta is NaN. Skipping.")
                    prev_portfolio_total_value_m2m = np.nan 
                    continue

                current_portfolio_total_value_m2m = mm_book_value_at_ts + self.current_hedge_n1 * spot_price_at_ts + self.current_B
                
                pnl_this_step = 0.0
                if is_first_valid_step_matrix:
                    logging.info(f"{self.__class__.__name__} ({ts}): First valid step. P&L baseline. Initial M2M: {current_portfolio_total_value_m2m:.2f} (Book: {mm_book_value_at_ts:.2f}, HedgeN1_Val: {self.current_hedge_n1 * spot_price_at_ts:.2f}, CashB: {self.current_B:.2f})")
                    is_first_valid_step_matrix = False
                elif not pd.isna(prev_portfolio_total_value_m2m):
                    pnl_this_step = current_portfolio_total_value_m2m - prev_portfolio_total_value_m2m
                    if abs(pnl_this_step) > 500000 and ts_idx < 10: 
                         logging.warning(f"{self.__class__.__name__} ({ts}): Large PNL_step: {pnl_this_step:.2f}. Current M2M: {current_portfolio_total_value_m2m:.2f}, Prev M2M: {prev_portfolio_total_value_m2m:.2f}")
                else: 
                    logging.warning(f"{self.__class__.__name__} ({ts}): prev_portfolio_total_value_m2m was NaN. Re-baselining P&L.")
                    is_first_valid_step_matrix = False 

                target_B_val, target_n1_val = self._solve_hedge_system(spot_price_at_ts, mm_book_value_at_ts, mm_book_delta_at_ts)
                trade_cost_this_step = 0.0
                
                cash_B_before_this_step_trades = self.current_B
                n1_before_this_step_trades = self.current_hedge_n1

                if pd.notna(target_n1_val):
                    trade_size_n1 = target_n1_val - n1_before_this_step_trades 
                    if abs(trade_size_n1) > trade_tolerance_n1:
                        action_n1 = 'buy' if trade_size_n1 > 0 else 'sell'
                        trade_notional = abs(trade_size_n1 * spot_price_at_ts)
                        trade_cost_this_step = trade_notional * (self.transaction_cost_bps / 10000.0)
                        self.cumulative_trading_costs += trade_cost_this_step
                        self.hedge_actions.append({'timestamp': ts, 'action': action_n1, 'instrument_type': 'underlying', 'size': abs(trade_size_n1), 'target_qty': target_n1_val, 'qty_before': n1_before_this_step_trades, 'spot_price': spot_price_at_ts, 'trade_cost': trade_cost_this_step})
                        
                        self.current_B -= (trade_size_n1 * spot_price_at_ts) 
                        self.current_B -= trade_cost_this_step               
                        self.current_hedge_n1 = target_n1_val                 
                else:
                    logging.warning(f"{self.__class__.__name__} ({ts}): Target N1 is NaN. No spot hedge adjustment based on system solve.")
                
                if pd.notna(target_B_val):
                    self.current_B = target_B_val 
                else: 
                    logging.warning(f"{self.__class__.__name__} ({ts}): Target B from system solve is NaN. self.current_B ({self.current_B:.2f}) only reflects cash flows from trades this step.")
                
                self.cumulative_pnl += pnl_this_step 
                                                    
                net_value_final_this_step = mm_book_value_at_ts + self.current_hedge_n1 * spot_price_at_ts + self.current_B
                prev_portfolio_total_value_m2m = net_value_final_this_step
                
                net_delta_final = mm_book_delta_at_ts + self.current_hedge_n1
                
                self.portfolio_state.append({
                    'timestamp': ts, 'spot_price': spot_price_at_ts, 
                    'mm_book_value': mm_book_value_at_ts, 'mm_book_delta': mm_book_delta_at_ts, 
                    'target_n1': target_n1_val, 'target_B': target_B_val, 
                    'current_n1': self.current_hedge_n1, 'current_B': self.current_B, 
                    'net_delta_final': net_delta_final, 'net_value_final': net_value_final_this_step, 
                    'pnl_step': pnl_this_step, 
                    'cumulative_pnl': self.cumulative_pnl, 
                    'cumulative_trading_costs': self.cumulative_trading_costs,
                    'debug_prev_m2m': prev_portfolio_total_value_m2m
                })
            except Exception as e:
                logging.error(f"Error in {self.__class__.__name__} run_loop at {ts}: {e}", exc_info=True)
                prev_portfolio_total_value_m2m = np.nan
        return pd.DataFrame(self.portfolio_state), pd.DataFrame(self.hedge_actions)

class MatrixDeltaGammaHedgeSimple:
    def __init__(self, df_portfolio_options, spot_df, symbol="BTC", risk_free_rate=0.0, gamma_hedge_instrument_details=None, transaction_cost_bps_spot=2, transaction_cost_bps_option=5):
        self.df_portfolio_options = df_portfolio_options.copy(); self.spot_df = spot_df.copy(); self.symbol = symbol.upper(); self.risk_free_rate = risk_free_rate; self.gamma_hedge_instrument_details = gamma_hedge_instrument_details
        self.portfolio_state_log = []; self.hedge_actions_log = []
        self.current_underlying_hedge_qty = 0.0; self.current_gamma_option_hedge_qty = 0.0; self.current_B_cash = 0.0
        self.transaction_cost_bps_spot = transaction_cost_bps_spot; self.transaction_cost_bps_option = transaction_cost_bps_option
        self.cumulative_pnl = 0.0; self.cumulative_trading_costs = 0.0
        self._validate_inputs()

    def _validate_inputs(self):
        if self.symbol not in ["BTC", "ETH"]: raise ValueError(f"Incorrect symbol: {self.symbol}")
        req_cols = ['date_time', 'instrument_name', 'k', 'option_type', 'iv_close', 'open_interest', 'mark_price_close', 'expiry_datetime_col']
        if self.df_portfolio_options.empty or not all(c in self.df_portfolio_options.columns for c in req_cols):
            missing = [c for c in req_cols if c not in self.df_portfolio_options.columns]; raise ValueError(f"MatrixDeltaGammaHedge: df_portfolio_options missing columns: {missing}")
        for df_check in [self.df_portfolio_options, self.spot_df]: 
            if not pd.api.types.is_datetime64_any_dtype(df_check['date_time']): df_check['date_time'] = pd.to_datetime(df_check['date_time'], utc=True)
            elif df_check['date_time'].dt.tz is None: df_check['date_time'] = df_check['date_time'].dt.tz_localize('UTC')
            elif df_check['date_time'].dt.tz != dt.timezone.utc: df_check['date_time'] = df_check['date_time'].dt.tz_convert('UTC')
        exp_col = self.df_portfolio_options['expiry_datetime_col'] 
        if not pd.api.types.is_datetime64_any_dtype(exp_col): self.df_portfolio_options['expiry_datetime_col'] = pd.to_datetime(exp_col, utc=True)
        elif exp_col.dt.tz is None: self.df_portfolio_options['expiry_datetime_col'] = exp_col.dt.tz_localize('UTC')
        elif exp_col.dt.tz != dt.timezone.utc: self.df_portfolio_options['expiry_datetime_col'] = exp_col.dt.tz_convert('UTC')
        if self.gamma_hedge_instrument_details: 
            hedger_exp = self.gamma_hedge_instrument_details.get('expiry_datetime_col')
            if hedger_exp and not isinstance(hedger_exp, dt.datetime):
                try: self.gamma_hedge_instrument_details['expiry_datetime_col'] = pd.to_datetime(hedger_exp, utc=True).to_pydatetime()
                except Exception as e: raise ValueError(f"Gamma hedger expiry_datetime_col invalid: {hedger_exp} - Error: {e}")

    def _get_mm_portfolio_greeks(self, timestamp, spot_price):
        if self.df_portfolio_options.empty: return 0.0, 0.0, 0.0
        options_at_ts = self.df_portfolio_options[self.df_portfolio_options['date_time'] == timestamp].copy()
        options_at_ts = options_at_ts[options_at_ts['expiry_datetime_col'] > timestamp]
        if options_at_ts.empty: return 0.0, 0.0, 0.0
        options_at_ts['value_abs'] = options_at_ts['mark_price_close'] * options_at_ts['open_interest']
        options_at_ts['delta_abs'] = options_at_ts.apply(lambda r: compute_delta(r, spot_price, timestamp, self.risk_free_rate), axis=1) * options_at_ts['open_interest']
        options_at_ts['gamma_abs'] = options_at_ts.apply(lambda r: compute_gamma(r, spot_price, timestamp, self.risk_free_rate), axis=1) * options_at_ts['open_interest']

        options_at_ts_cleaned = options_at_ts.dropna(subset=['value_abs', 'delta_abs', 'gamma_abs'])
        if options_at_ts_cleaned.empty : return 0.0, 0.0, 0.0

        mm_value = -options_at_ts_cleaned['value_abs'].sum(skipna=True)
        mm_delta = -options_at_ts_cleaned['delta_abs'].sum(skipna=True)
        mm_gamma = -options_at_ts_cleaned['gamma_abs'].sum(skipna=True)
        return mm_value, mm_delta, mm_gamma

    def _get_gamma_hedger_greeks_and_price(self, timestamp, spot_price):
        if not self.gamma_hedge_instrument_details:
            return np.nan, np.nan, np.nan

        details = self.gamma_hedge_instrument_details
        hedger_name = details['name']

        hedger_data_at_ts = self.df_portfolio_options[
            (self.df_portfolio_options['instrument_name'] == hedger_name) &
            (self.df_portfolio_options['date_time'] == timestamp)
        ]

        if hedger_data_at_ts.empty:
            logging.warning(f"Hedger {hedger_name} data not found at timestamp {timestamp}")
            return np.nan, np.nan, np.nan

        hedger_row_series = hedger_data_at_ts.iloc[0].copy()

        current_hedger_iv = hedger_row_series.get('iv_close', np.nan)
        current_hedger_mark_price = hedger_row_series.get('mark_price_close', np.nan)

        if pd.isna(current_hedger_iv) or current_hedger_iv <= 0:
            logging.warning(f"Hedger {hedger_name} IV invalid at {timestamp}: {current_hedger_iv}")
            return np.nan, np.nan, current_hedger_mark_price

        hedger_delta = compute_delta(hedger_row_series, spot_price, timestamp, self.risk_free_rate)
        hedger_gamma = compute_gamma(hedger_row_series, spot_price, timestamp, self.risk_free_rate)

        MIN_GAMMA_FOR_GREEK_VALIDITY = 1e-7
        if pd.isna(hedger_delta) or pd.isna(hedger_gamma) or abs(hedger_gamma) < MIN_GAMMA_FOR_GREEK_VALIDITY:
            logging.warning(f"Hedger {hedger_name} greeks invalid or gamma too small at {timestamp}. D={hedger_delta}, G={hedger_gamma}")
            return np.nan, np.nan, current_hedger_mark_price

        return hedger_delta, hedger_gamma, current_hedger_mark_price

    def _solve_delta_gamma_hedge_system(self, mm_portfolio_value, mm_portfolio_delta, mm_portfolio_gamma, spot_price, hedger_delta, hedger_gamma, hedger_price):
        if pd.isna(mm_portfolio_delta) or pd.isna(mm_portfolio_gamma) or pd.isna(spot_price): return np.nan, np.nan, np.nan
        n_g_val = 0.0
        if pd.notna(hedger_gamma) and abs(hedger_gamma) > 1e-9: n_g_val = -mm_portfolio_gamma / hedger_gamma
        else: 
            logging.warning(f"MatrixDGHedge: Hedger gamma is {hedger_gamma}, cannot solve for n_g_val. Setting n_g_val to 0.")
            n_g_val = 0.0 

        n_u_val = -(mm_portfolio_delta + n_g_val * (hedger_delta if pd.notna(hedger_delta) else 0.0))
        target_B_val = -(mm_portfolio_value + n_u_val * spot_price + n_g_val * (hedger_price if pd.notna(hedger_price) else 0.0))
        return target_B_val, n_u_val, n_g_val

    def run_loop(self, days=5):
        latest_hist_ts = self.df_portfolio_options['date_time'].max(); latest_spot_ts = self.spot_df['date_time'].max()
        if pd.isna(latest_hist_ts) or pd.isna(latest_spot_ts): return pd.DataFrame(), pd.DataFrame()
        
        settling_period = pd.Timedelta(minutes=15)
        effective_latest_hist_ts = latest_hist_ts - settling_period
        effective_latest_spot_ts = latest_spot_ts - settling_period
        latest_timestamp = min(effective_latest_hist_ts, effective_latest_spot_ts)
        
        min_data_ts = max(self.df_portfolio_options['date_time'].min(), self.spot_df['date_time'].min())
        if pd.isna(min_data_ts): return pd.DataFrame(), pd.DataFrame()
        potential_start_timestamp = latest_timestamp - pd.Timedelta(days=days); start_timestamp = max(potential_start_timestamp, min_data_ts)
        if start_timestamp >= latest_timestamp : return pd.DataFrame(), pd.DataFrame()
        
        sim_options_df = self.df_portfolio_options[(self.df_portfolio_options['date_time'] >= start_timestamp) & (self.df_portfolio_options['date_time'] <= latest_timestamp)].copy()
        sim_spot_df = self.spot_df[(self.spot_df['date_time'] >= start_timestamp) & (self.spot_df['date_time'] <= latest_timestamp)].copy()
        if sim_options_df.empty or sim_spot_df.empty: return pd.DataFrame(), pd.DataFrame()
        
        loop_driving_timestamps = sorted(sim_options_df['date_time'].unique())
        if not loop_driving_timestamps: return pd.DataFrame(), pd.DataFrame()
        loop_timestamps_df = pd.DataFrame({'date_time': loop_driving_timestamps})
        spot_for_sim = pd.merge_asof(left=loop_timestamps_df.sort_values('date_time'), right=sim_spot_df[['date_time', 'close']].sort_values('date_time'), on='date_time', direction='nearest', tolerance=pd.Timedelta('10min'))
        spot_for_sim['close'] = spot_for_sim['close'].ffill().bfill(); spot_for_sim = spot_for_sim.dropna(subset=['date_time', 'close'])
        if spot_for_sim.empty: return pd.DataFrame(), pd.DataFrame()
        
        final_sim_timestamps = sorted(spot_for_sim['date_time'].unique())
        if not final_sim_timestamps: 
            logging.info(f"{self.__class__.__name__}.run_loop: No final_sim_timestamps. Exiting.")
            return pd.DataFrame(), pd.DataFrame()

        if len(final_sim_timestamps) > 1:
            num_points_to_trim = 1
            if len(final_sim_timestamps) > num_points_to_trim:
                logging.info(f"{self.__class__.__name__}.run_loop: Original num timestamps: {len(final_sim_timestamps)}. Trimming last {num_points_to_trim} point(s).")
                final_sim_timestamps = final_sim_timestamps[:-num_points_to_trim]
                if not final_sim_timestamps:
                    logging.info(f"{self.__class__.__name__}.run_loop: Timestamps empty after trimming. Exiting.")
                    return pd.DataFrame(), pd.DataFrame()
            else:
                logging.info(f"{self.__class__.__name__}.run_loop: Not enough timestamps to trim. Proceeding with all.")

        self.portfolio_state_log = []; self.hedge_actions_log = []
        self.current_underlying_hedge_qty = 0.0; self.current_gamma_option_hedge_qty = 0.0; self.current_B_cash = 0.0
        self.cumulative_pnl = 0.0; self.cumulative_trading_costs = 0.0
        trade_tolerance_underlying = 1e-3; trade_tolerance_option = 1e-2 
        prev_portfolio_total_value_m2m = np.nan
        is_first_valid_step_dg = True 

        for ts_idx, ts in enumerate(final_sim_timestamps):
            try:
                spot_price_series = spot_for_sim.loc[spot_for_sim['date_time'] == ts, 'close']
                if spot_price_series.empty:
                    logging.warning(f"{self.__class__.__name__} ({ts}): Spot price not found. Skipping.")
                    continue
                spot_price_at_ts = spot_price_series.iloc[0]

                if pd.isna(spot_price_at_ts) or spot_price_at_ts <= 0: 
                    logging.warning(f"{self.__class__.__name__} ({ts}): Invalid spot {spot_price_at_ts}. Skipping.")
                    continue
                
                mm_val, mm_delta, mm_gamma = self._get_mm_portfolio_greeks(ts, spot_price_at_ts)
                if pd.isna(mm_delta) or pd.isna(mm_gamma) or pd.isna(mm_val): 
                    logging.warning(f"{self.__class__.__name__} ({ts}): MM greeks/value NaN. Skipping.")
                    prev_portfolio_total_value_m2m = np.nan
                    continue
                
                hedger_D, hedger_G, hedger_P_trade = np.nan, np.nan, np.nan
                hedger_P_for_m2m = 0.0 
                if self.gamma_hedge_instrument_details:
                    hedger_D, hedger_G, hedger_P_trade = self._get_gamma_hedger_greeks_and_price(ts, spot_price_at_ts) 
                    hedger_P_for_m2m = hedger_P_trade if pd.notna(hedger_P_trade) else 0.0 

                current_portfolio_total_value_m2m = mm_val + \
                                                  self.current_underlying_hedge_qty * spot_price_at_ts + \
                                                  self.current_gamma_option_hedge_qty * hedger_P_for_m2m + \
                                                  self.current_B_cash
                
                pnl_this_step = 0.0
                if is_first_valid_step_dg:
                    logging.info(f"{self.__class__.__name__} ({ts}): First valid step. P&L baseline. Initial M2M: {current_portfolio_total_value_m2m:.2f}")
                    is_first_valid_step_dg = False
                elif not pd.isna(prev_portfolio_total_value_m2m):
                    pnl_this_step = current_portfolio_total_value_m2m - prev_portfolio_total_value_m2m
                    if abs(pnl_this_step) > 500000 and ts_idx < 10:
                        logging.warning(f"{self.__class__.__name__} ({ts}): Large PNL_step: {pnl_this_step:.2f}. Current M2M: {current_portfolio_total_value_m2m:.2f}, Prev M2M: {prev_portfolio_total_value_m2m:.2f}")
                else:
                    logging.warning(f"{self.__class__.__name__} ({ts}): prev_portfolio_total_value_m2m was NaN. Re-baselining P&L.")
                    is_first_valid_step_dg = False

                target_B, target_n_u, target_n_g = self._solve_delta_gamma_hedge_system(mm_val, mm_delta, mm_gamma, spot_price_at_ts, hedger_D, hedger_G, hedger_P_trade) 
                trade_cost_this_step = 0.0
                
                n_u_before_trade = self.current_underlying_hedge_qty
                n_g_before_trade = self.current_gamma_option_hedge_qty

                if pd.notna(target_n_u):
                    trade_size_u = target_n_u - n_u_before_trade
                    if abs(trade_size_u) > trade_tolerance_underlying:
                        action_u = 'buy' if trade_size_u > 0 else 'sell'; cost_u_trade = trade_size_u * spot_price_at_ts 
                        cost_u_tc = abs(cost_u_trade) * (self.transaction_cost_bps_spot / 10000.0); trade_cost_this_step += cost_u_tc
                        self.current_B_cash -= (cost_u_trade + cost_u_tc) 
                        self.hedge_actions_log.append({'timestamp': ts, 'instrument': self.symbol + '-SPOT', 'action': action_u, 'size': abs(trade_size_u), 'price': spot_price_at_ts, 'type': 'delta_underlying', 'cost': cost_u_tc})
                        self.current_underlying_hedge_qty = target_n_u
                else:
                    logging.warning(f"{self.__class__.__name__} ({ts}): Target N_Underlying is NaN.")

                if self.gamma_hedge_instrument_details and pd.notna(target_n_g) and pd.notna(hedger_P_trade): 
                    trade_size_g = target_n_g - n_g_before_trade
                    if abs(trade_size_g) > trade_tolerance_option:
                        action_g = 'buy' if trade_size_g > 0 else 'sell'; cost_g_trade = trade_size_g * hedger_P_trade
                        cost_g_tc = abs(cost_g_trade) * (self.transaction_cost_bps_option / 10000.0); trade_cost_this_step += cost_g_tc
                        self.current_B_cash -= (cost_g_trade + cost_g_tc)
                        self.hedge_actions_log.append({'timestamp': ts, 'instrument': self.gamma_hedge_instrument_details['name'], 'action': action_g, 'size': abs(trade_size_g), 'price': hedger_P_trade, 'type': 'gamma_option', 'cost': cost_g_tc})
                        self.current_gamma_option_hedge_qty = target_n_g
                elif self.gamma_hedge_instrument_details and pd.notna(target_n_g) and pd.isna(hedger_P_trade):
                     logging.warning(f"{self.__class__.__name__} ({ts}): Target N_Gamma_Opt is {target_n_g}, but hedger trade price is NaN. Cannot trade gamma option.")
                elif self.gamma_hedge_instrument_details and pd.isna(target_n_g):
                     logging.warning(f"{self.__class__.__name__} ({ts}): Target N_Gamma_Opt is NaN.")
                
                self.cumulative_pnl += pnl_this_step 
                self.cumulative_trading_costs += trade_cost_this_step 

                if pd.notna(target_B) : self.current_B_cash = target_B
                else:
                    logging.warning(f"{self.__class__.__name__} ({ts}): Target B from system solve is NaN. self.current_B_cash ({self.current_B_cash:.2f}) reflects only trade cash flows.")

                final_hedger_P_for_value = hedger_P_trade if pd.notna(hedger_P_trade) else hedger_P_for_m2m
                final_net_value_this_step = mm_val + \
                                          self.current_underlying_hedge_qty * spot_price_at_ts + \
                                          self.current_gamma_option_hedge_qty * final_hedger_P_for_value + \
                                          self.current_B_cash
                prev_portfolio_total_value_m2m = final_net_value_this_step
                
                final_net_delta = mm_delta + self.current_underlying_hedge_qty + self.current_gamma_option_hedge_qty * (hedger_D if pd.notna(hedger_D) else 0.0)
                final_net_gamma = mm_gamma + self.current_gamma_option_hedge_qty * (hedger_G if pd.notna(hedger_G) else 0.0)
                
                self.portfolio_state_log.append({
                    'timestamp': ts, 'spot_price': spot_price_at_ts, 
                    'mm_portfolio_value': mm_val, 'mm_portfolio_delta': mm_delta, 'mm_portfolio_gamma': mm_gamma, 
                    'target_B': target_B, 'target_n_underlying': target_n_u, 'target_n_gamma_opt': target_n_g, 
                    'current_n_underlying': self.current_underlying_hedge_qty, 'current_n_gamma_opt': self.current_gamma_option_hedge_qty, 
                    'current_B_cash': self.current_B_cash, 
                    'hedger_delta_at_ts': hedger_D, 'hedger_gamma_at_ts': hedger_G, 'hedger_price_at_ts': hedger_P_trade, 
                    'net_delta_final': final_net_delta, 'net_gamma_final': final_net_gamma, 'net_value_final': final_net_value_this_step, 
                    'pnl_step': pnl_this_step, 
                    'cumulative_pnl': self.cumulative_pnl, 
                    'cumulative_trading_costs': self.cumulative_trading_costs
                })
            except Exception as e: 
                logging.error(f"Error in {self.__class__.__name__} run_loop at {ts}: {e}", exc_info=True)
                prev_portfolio_total_value_m2m = np.nan
        return pd.DataFrame(self.portfolio_state_log), pd.DataFrame(self.hedge_actions_log)

# --- Plotting Functions ---
def plot_delta_hedging_thalex(delta_df, hedge_df, base_threshold, use_dynamic_threshold, symbol, spot_price_latest, spot_df_hist):
    st.subheader(f"Standard Delta Hedging Simulation ({symbol})") # Title changed slightly to differentiate
    dynamic_info = "Dynamic Threshold" if use_dynamic_threshold else f"Fixed Threshold ({base_threshold:.2f})"
    st.caption(f"Strategy: Neutralize delta of a hypothetical *short* option book. Plot shows MM's Net Delta. Threshold: {dynamic_info}")
    if delta_df.empty: st.info("No data for Standard Delta Hedging plot."); return
    
    try:
        delta_df_local = delta_df.copy(); hedge_df_local = hedge_df.copy() if not hedge_df.empty else pd.DataFrame(); spot_df_local = spot_df_hist.copy()
        for df_to_conv in [delta_df_local, hedge_df_local, spot_df_local]:
            if 'timestamp' in df_to_conv.columns: df_to_conv['timestamp'] = pd.to_datetime(df_to_conv['timestamp'])
            if 'date_time' in df_to_conv.columns: df_to_conv['date_time'] = pd.to_datetime(df_to_conv['date_time'])
        delta_df_local = delta_df_local.sort_values('timestamp')
        if not hedge_df_local.empty: hedge_df_local = hedge_df_local.sort_values('timestamp')
        spot_df_local = spot_df_local.sort_values('date_time')
    except Exception as e: st.error(f"Error preparing data for delta hedge plot: {e}"); return

    # Use 'net_portfolio_delta' which is delta BEFORE hedge action of this step for plotting markers
    # And 'net_portfolio_delta_after_step' for the main delta line if needed, or stick to one.
    # The image implies the blue line is the resulting delta AFTER hedges.
    # HedgeThalex's `delta_history` stores `net_portfolio_delta` (before current step's hedge)
    # and `net_portfolio_delta_after_step` (after current step's hedge).
    # For plotting the line, `net_portfolio_delta_after_step` is usually what's desired.
    # For markers, `net_portfolio_delta` (which is `delta_before_trade_in_step` in `hedge_actions`) is used.
    
    delta_col_to_plot_line = 'net_portfolio_delta_after_step'
    if delta_col_to_plot_line not in delta_df_local.columns:
        if 'net_portfolio_delta' in delta_df_local.columns:
            delta_col_to_plot_line = 'net_portfolio_delta' # Fallback
            logging.warning(f"plot_delta_hedging_thalex: Using '{delta_col_to_plot_line}' for line as 'net_portfolio_delta_after_step' not found.")
        else:
            st.error(f"Required delta column ('{delta_col_to_plot_line}' or fallback) not found in delta_df for plotting."); return

    valid_delta_df_plot = delta_df_local.dropna(subset=[delta_col_to_plot_line]).copy()
    if valid_delta_df_plot.empty: st.info("No valid delta data to plot."); return

    latest_delta_val = valid_delta_df_plot[delta_col_to_plot_line].iloc[-1]; latest_ts_val = valid_delta_df_plot['timestamp'].iloc[-1]
    plot_start_time = valid_delta_df_plot['timestamp'].min(); plot_end_time = valid_delta_df_plot['timestamp'].max()
    spot_df_filtered = spot_df_local[(spot_df_local['date_time'] >= plot_start_time - pd.Timedelta(minutes=30)) & (spot_df_local['date_time'] <= plot_end_time + pd.Timedelta(minutes=30))].copy()
    hedge_df_plot = hedge_df_local[(hedge_df_local['timestamp'] >= plot_start_time) & (hedge_df_local['timestamp'] <= plot_end_time)].copy() if not hedge_df_local.empty else pd.DataFrame()

    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.05,
                        subplot_titles=("Net Portfolio Delta & Spot Price", "Cumulative P&L and Trading Costs", "Portfolio M2M Components"), 
                        specs=[[{"secondary_y": True}], [{"secondary_y": True}], [{"secondary_y": True}]])
    
    fig.add_trace(go.Scatter(x=valid_delta_df_plot['timestamp'], y=valid_delta_df_plot[delta_col_to_plot_line], name='Net Portfolio Delta', line=dict(color='blue')), row=1, col=1, secondary_y=False)
    if not spot_df_filtered.empty and 'close' in spot_df_filtered.columns:
         fig.add_trace(go.Scatter(x=spot_df_filtered['date_time'], y=spot_df_filtered['close'], name='Spot Price', line=dict(color='orange')), row=1, col=1, secondary_y=True)

    if not hedge_df_plot.empty and 'delta_before_trade_in_step' in hedge_df_plot.columns and 'size_underlying' in hedge_df_plot.columns:
        triggers = hedge_df_plot.dropna(subset=['delta_before_trade_in_step', 'size_underlying', 'spot_price_at_trade'])
        triggers = triggers[triggers['size_underlying'] > 1e-6]
        buys = triggers[triggers['action'] == 'buy']; sells = triggers[triggers['action'] == 'sell']
        if not buys.empty:
            buy_marker_pixel_sizes = get_scaled_marker_sizes(buys['size_underlying'])
            fig.add_trace(go.Scatter(x=buys['timestamp'], y=buys['delta_before_trade_in_step'], mode='markers', name='Buy Hedge Triggered', marker=dict(symbol='triangle-up', size=buy_marker_pixel_sizes, color='green', line=dict(width=1, color='DarkGreen')), hoverinfo='text', text=[f"Buy {s:.3f} @{p:,.2f}" for s, p in zip(buys['size_underlying'], buys['spot_price_at_trade'])]), row=1, col=1, secondary_y=False)
        if not sells.empty:
            sell_marker_pixel_sizes = get_scaled_marker_sizes(sells['size_underlying'])
            fig.add_trace(go.Scatter(x=sells['timestamp'], y=sells['delta_before_trade_in_step'], mode='markers', name='Sell Hedge Triggered', marker=dict(symbol='triangle-down', size=sell_marker_pixel_sizes, color='red', line=dict(width=1, color='DarkRed')), hoverinfo='text', text=[f"Sell {s:.3f} @{p:,.2f}" for s, p in zip(sells['size_underlying'], sells['spot_price_at_trade'])]), row=1, col=1, secondary_y=False)

    current_max_abs_threshold_value_for_scaling = base_threshold
    if use_dynamic_threshold and 'threshold_used' in valid_delta_df_plot.columns and valid_delta_df_plot['threshold_used'].notna().any():
        thresh_df_for_calc = valid_delta_df_plot.dropna(subset=['threshold_used'])
        if not thresh_df_for_calc.empty:
            current_max_abs_threshold_value_for_scaling = thresh_df_for_calc['threshold_used'].abs().max()
            fig.add_trace(go.Scatter(x=thresh_df_for_calc['timestamp'], y=thresh_df_for_calc['threshold_used'], mode='lines', name='Upper Threshold', line=dict(color='red', width=1, dash='dash'), connectgaps=False), row=1, col=1, secondary_y=False)
            fig.add_trace(go.Scatter(x=thresh_df_for_calc['timestamp'], y=-thresh_df_for_calc['threshold_used'], mode='lines', name='Lower Threshold', line=dict(color='red', width=1, dash='dash'), connectgaps=False), row=1, col=1, secondary_y=False)
    else:
        fig.add_hline(y=base_threshold, line_dash="dash", line_color="red", name='Upper Threshold', row=1, col=1, secondary_y=False)
        fig.add_hline(y=-base_threshold, line_dash="dash", line_color="red", name='Lower Threshold', row=1, col=1, secondary_y=False)
    fig.add_hline(y=0, line_dash="dot", line_color="grey", row=1, col=1, secondary_y=False, annotation_text="Neutral")
    
    # Y-axis scaling for Net Delta in original plot (can be less strict than dark plot)
    delta_y_axis_limit_abs = current_max_abs_threshold_value_for_scaling * 2.0
    min_visual_delta_span_half = 0.4 # Original had 0.25, image suggests wider for default plot
    delta_y_min_focused = -max(delta_y_axis_limit_abs, min_visual_delta_span_half, valid_delta_df_plot[delta_col_to_plot_line].abs().max() * 1.1 if not valid_delta_df_plot.empty else min_visual_delta_span_half)
    delta_y_max_focused = max(delta_y_axis_limit_abs, min_visual_delta_span_half, valid_delta_df_plot[delta_col_to_plot_line].abs().max() * 1.1 if not valid_delta_df_plot.empty else min_visual_delta_span_half)


    if 'cumulative_pnl' in valid_delta_df_plot.columns: fig.add_trace(go.Scatter(x=valid_delta_df_plot['timestamp'], y=valid_delta_df_plot['cumulative_pnl'], name='Cumulative P&L (Net)', line=dict(color='green')), row=2, col=1, secondary_y=False)
    if 'cumulative_trading_costs' in valid_delta_df_plot.columns: fig.add_trace(go.Scatter(x=valid_delta_df_plot['timestamp'], y=valid_delta_df_plot['cumulative_trading_costs'], name='Cumulative Trading Costs', line=dict(color='red', dash='dot')), row=2, col=1, secondary_y=True)

    m2m_cols_present = ['mm_option_book_value', 'cumulative_hedge_delta', 'spot_price', 'cumulative_trading_costs']
    if all(col in valid_delta_df_plot.columns for col in m2m_cols_present):
        valid_delta_df_plot_m2m = valid_delta_df_plot.copy()
        valid_delta_df_plot_m2m['hedge_position_value'] = valid_delta_df_plot_m2m['cumulative_hedge_delta'] * valid_delta_df_plot_m2m['spot_price']
        valid_delta_df_plot_m2m['total_portfolio_value_gross'] = valid_delta_df_plot_m2m['mm_option_book_value'] + valid_delta_df_plot_m2m['hedge_position_value']
        valid_delta_df_plot_m2m['total_portfolio_value_net_cost'] = valid_delta_df_plot_m2m['total_portfolio_value_gross'] - valid_delta_df_plot_m2m['cumulative_trading_costs']
        fig.add_trace(go.Scatter(x=valid_delta_df_plot_m2m['timestamp'], y=valid_delta_df_plot_m2m['mm_option_book_value'], name='MM Option Book Value', mode='lines', line=dict(color='purple')), row=3, col=1, secondary_y=False)
        fig.add_trace(go.Scatter(x=valid_delta_df_plot_m2m['timestamp'], y=valid_delta_df_plot_m2m['hedge_position_value'], name='Hedge Position Value', mode='lines', line=dict(color='teal')), row=3, col=1, secondary_y=False)
        fig.add_trace(go.Scatter(x=valid_delta_df_plot_m2m['timestamp'], y=valid_delta_df_plot_m2m['total_portfolio_value_net_cost'], name='Total Portfolio Value (Net Cost)', mode='lines', line=dict(color='darkorange', width=2)), row=3, col=1, secondary_y=True)
    else:
        missing_m2m_cols = [col for col in m2m_cols_present if col not in valid_delta_df_plot.columns]
        logging.warning(f"plot_delta_hedging_thalex: Cannot plot M2M components for row 3. Missing columns: {missing_m2m_cols}")
        if missing_m2m_cols: fig.add_annotation(text="M2M Component Data Missing", xref="paper", yref="paper", x=0.5, y=fig.layout.yaxis5.domain[0] + (fig.layout.yaxis5.domain[1] - fig.layout.yaxis5.domain[0])/2, showarrow=False, font=dict(size=12, color="grey"), row=3, col=1)

    min_spot_r, max_spot_r = (spot_price_latest or 0) * 0.95, (spot_price_latest or 1) * 1.05
    if not spot_df_filtered.empty and 'close' in spot_df_filtered.columns and spot_df_filtered['close'].notna().any():
        min_s, max_s = spot_df_filtered['close'].min(), spot_df_filtered['close'].max()
        if pd.notna(min_s) and pd.notna(max_s) and max_s > min_s: min_spot_r, max_spot_r = min_s * 0.99, max_s * 1.01

    fig.update_layout(title=f"MM Net Portfolio Delta & M2M ({symbol}) | Spot: ${spot_price_latest:,.2f}" if pd.notna(spot_price_latest) else f"MM Net Portfolio Delta & M2M ({symbol})", height=900, legend_title_text='Metrics', hovermode='x unified')
    fig.update_yaxes(title_text="Net Delta", range=[delta_y_min_focused, delta_y_max_focused], row=1, col=1, secondary_y=False) # Updated range
    fig.update_yaxes(title_text="Spot Price (USD)", range=[min_spot_r, max_spot_r] if pd.notna(min_spot_r) and pd.notna(max_spot_r) and max_spot_r > min_spot_r else None, showgrid=False, row=1, col=1, secondary_y=True)
    fig.update_yaxes(title_text="P&L ($)", row=2, col=1, secondary_y=False); fig.update_yaxes(title_text="Costs ($)", row=2, col=1, secondary_y=True, showgrid=False)
    fig.update_yaxes(title_text="Component Value ($)", row=3, col=1, secondary_y=False); fig.update_yaxes(title_text="Total Portfolio Value ($)", row=3, col=1, secondary_y=True, showgrid=False)
    fig.update_xaxes(title_text="Timestamp (UTC)", range=[plot_start_time, plot_end_time], tickformat="%Y-%m-%d\n%H:%M", row=3, col=1)
    st.plotly_chart(fig, use_container_width=True)
    st.write(f"Latest Sim Net Delta (at {latest_ts_val.strftime('%Y-%m-%d %H:%M')}): {latest_delta_val:.4f}")
    if 'cumulative_pnl' in valid_delta_df_plot: st.write(f"Final Cumulative P&L: ${valid_delta_df_plot['cumulative_pnl'].iloc[-1]:,.2f}")
    if 'cumulative_trading_costs' in valid_delta_df_plot: st.write(f"Total Trading Costs: ${valid_delta_df_plot['cumulative_trading_costs'].iloc[-1]:,.2f}")
def plot_aggregated_intraday_premium_activity(
    df_options_hist: pd.DataFrame,
    df_spot_hist: pd.DataFrame,
    coin_symbol: str,
    selected_expiry_str: str, # For title
    rolling_window_for_norm: int = 20, # e.g., 20 periods (5-min * 20 = 100 mins) for std dev calc
    std_dev_threshold: float = 2.0,    # Number of standard deviations for a "spike"
    aggregation_method: str = 'mean'   # 'mean' or 'sum' of pct_changes for the aggregate line
):
    """
    Plots aggregated intraday premium percentage changes for calls and puts.
    Highlights significant spikes (e.g., > 2 std dev from a rolling norm).
    Includes spot price for context.
    """
    st.subheader(f"Aggregated Intraday Option Premium Activity & Spikes ({coin_symbol} - {selected_expiry_str})")
    st.caption(f"Highlights aggregated premium changes exceeding {std_dev_threshold} rolling standard deviations. Aggregation: {aggregation_method}.")

    if df_options_hist.empty:
        st.info("Aggregated Premium Activity: Options data is empty.")
        return

    required_cols = ['date_time', 'instrument_name', 'option_type', 'mark_price_close']
    if not all(col in df_options_hist.columns for col in required_cols):
        missing = [col for col in required_cols if col not in df_options_hist.columns]
        st.warning(f"Aggregated Premium Activity: Input missing required columns: {missing}")
        return

    df_calc = df_options_hist[required_cols].copy()
    df_calc['date_time'] = pd.to_datetime(df_calc['date_time'])
    df_calc = df_calc.sort_values(['instrument_name', 'date_time'])

    # 1. Calculate intraday (e.g., 5-minute) percentage change for each instrument
    df_calc['premium_pct_change'] = df_calc.groupby('instrument_name')['mark_price_close'].pct_change().fillna(0) * 100
    
    # Filter out extreme pct changes that might be due to very low priced options or data errors
    # (e.g., if price goes from 0.01 to 0.02, it's 100% change but low notional)
    # This threshold needs tuning based on your asset. For now, let's cap it.
    max_abs_pct_change_filter = 200 # Filter out changes > 200% or < -200%
    df_calc['premium_pct_change'] = np.clip(df_calc['premium_pct_change'], -max_abs_pct_change_filter, max_abs_pct_change_filter)


    # 2. Aggregate these percentage changes per timestamp for calls and puts
    if aggregation_method == 'mean':
        df_agg_calls = df_calc[df_calc['option_type'] == 'C'].groupby('date_time')['premium_pct_change'].mean().reset_index()
        df_agg_puts = df_calc[df_calc['option_type'] == 'P'].groupby('date_time')['premium_pct_change'].mean().reset_index()
        agg_label = "Mean"
    elif aggregation_method == 'sum':
        df_agg_calls = df_calc[df_calc['option_type'] == 'C'].groupby('date_time')['premium_pct_change'].sum().reset_index()
        df_agg_puts = df_calc[df_calc['option_type'] == 'P'].groupby('date_time')['premium_pct_change'].sum().reset_index()
        agg_label = "Sum"
    else: # Default to mean
        df_agg_calls = df_calc[df_calc['option_type'] == 'C'].groupby('date_time')['premium_pct_change'].mean().reset_index()
        df_agg_puts = df_calc[df_calc['option_type'] == 'P'].groupby('date_time')['premium_pct_change'].mean().reset_index()
        agg_label = "Mean"

    df_agg_calls.rename(columns={'premium_pct_change': 'agg_prem_pct_change'}, inplace=True)
    df_agg_puts.rename(columns={'premium_pct_change': 'agg_prem_pct_change'}, inplace=True)

    # 3. Calculate rolling mean and standard deviation for the aggregated changes
    # And identify spikes
    for df_agg_type in [df_agg_calls, df_agg_puts]:
        if not df_agg_type.empty and 'agg_prem_pct_change' in df_agg_type.columns:
            df_agg_type['rolling_mean'] = df_agg_type['agg_prem_pct_change'].rolling(window=rolling_window_for_norm, min_periods=5).mean()
            df_agg_type['rolling_std'] = df_agg_type['agg_prem_pct_change'].rolling(window=rolling_window_for_norm, min_periods=5).std()
            
            df_agg_type['upper_band'] = df_agg_type['rolling_mean'] + (std_dev_threshold * df_agg_type['rolling_std'])
            df_agg_type['lower_band'] = df_agg_type['rolling_mean'] - (std_dev_threshold * df_agg_type['rolling_std'])
            
            df_agg_type['is_spike_up'] = df_agg_type['agg_prem_pct_change'] > df_agg_type['upper_band']
            df_agg_type['is_spike_down'] = df_agg_type['agg_prem_pct_change'] < df_agg_type['lower_band']
            df_agg_type['spike_value'] = np.where(df_agg_type['is_spike_up'] | df_agg_type['is_spike_down'], df_agg_type['agg_prem_pct_change'], np.nan)


    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.05,
        subplot_titles=(f"{agg_label} Intraday Call Premium % Change", f"{agg_label} Intraday Put Premium % Change"),
        specs=[[{"secondary_y": True}], [{"secondary_y": True}]]
    )

    # Theming
    is_dark_theme = st.get_option("theme.base") == "dark"
    template = "plotly_dark" if is_dark_theme else "plotly_white"
    line_color_call = 'rgba(0, 150, 255, 0.8)' # Light Blue
    line_color_put = 'rgba(220, 0, 220, 0.8)'  # Magenta
    spike_marker_up_color = 'lime'
    spike_marker_down_color = 'red'
    band_color = 'rgba(150,150,150,0.3)' if is_dark_theme else 'rgba(200,200,200,0.4)'
    spot_line_color = 'orange'


    # Plot for Calls
    if not df_agg_calls.empty and 'agg_prem_pct_change' in df_agg_calls.columns:
        fig.add_trace(go.Scatter(x=df_agg_calls['date_time'], y=df_agg_calls['agg_prem_pct_change'], mode='lines', name=f'{agg_label} Call Prem %Δ', line=dict(color=line_color_call, width=1.5)), row=1, col=1, secondary_y=False)
        if 'upper_band' in df_agg_calls.columns:
            fig.add_trace(go.Scatter(x=df_agg_calls['date_time'], y=df_agg_calls['upper_band'], mode='lines', name=f'+{std_dev_threshold}σ Band', line=dict(color=band_color, dash='dash', width=1), hoverinfo='skip'), row=1, col=1, secondary_y=False)
            fig.add_trace(go.Scatter(x=df_agg_calls['date_time'], y=df_agg_calls['lower_band'], mode='lines', name=f'-{std_dev_threshold}σ Band', line=dict(color=band_color, dash='dash', width=1), fill='tonexty', fillcolor='rgba(150,150,150,0.05)', hoverinfo='skip'), row=1, col=1, secondary_y=False) # Fill between bands
        if 'spike_value' in df_agg_calls.columns and df_agg_calls['spike_value'].notna().any():
            df_call_spikes_up = df_agg_calls[df_agg_calls['is_spike_up'] == True]
            df_call_spikes_down = df_agg_calls[df_agg_calls['is_spike_down'] == True]
            if not df_call_spikes_up.empty:
                fig.add_trace(go.Scatter(x=df_call_spikes_up['date_time'], y=df_call_spikes_up['spike_value'], mode='markers', name='Call Spike Up', marker=dict(color=spike_marker_up_color, size=7, symbol='triangle-up')), row=1, col=1, secondary_y=False)
            if not df_call_spikes_down.empty:
                fig.add_trace(go.Scatter(x=df_call_spikes_down['date_time'], y=df_call_spikes_down['spike_value'], mode='markers', name='Call Spike Down', marker=dict(color=spike_marker_down_color, size=7, symbol='triangle-down')), row=1, col=1, secondary_y=False)

    # Plot for Puts
    if not df_agg_puts.empty and 'agg_prem_pct_change' in df_agg_puts.columns:
        fig.add_trace(go.Scatter(x=df_agg_puts['date_time'], y=df_agg_puts['agg_prem_pct_change'], mode='lines', name=f'{agg_label} Put Prem %Δ', line=dict(color=line_color_put, width=1.5)), row=2, col=1, secondary_y=False)
        if 'upper_band' in df_agg_puts.columns:
            fig.add_trace(go.Scatter(x=df_agg_puts['date_time'], y=df_agg_puts['upper_band'], mode='lines', name=f'+{std_dev_threshold}σ Band (Put)', line=dict(color=band_color, dash='dash', width=1), showlegend=False, hoverinfo='skip'), row=2, col=1, secondary_y=False)
            fig.add_trace(go.Scatter(x=df_agg_puts['date_time'], y=df_agg_puts['lower_band'], mode='lines', name=f'-{std_dev_threshold}σ Band (Put)', line=dict(color=band_color, dash='dash', width=1), fill='tonexty', fillcolor='rgba(150,150,150,0.05)', showlegend=False, hoverinfo='skip'), row=2, col=1, secondary_y=False)
        if 'spike_value' in df_agg_puts.columns and df_agg_puts['spike_value'].notna().any():
            df_put_spikes_up = df_agg_puts[df_agg_puts['is_spike_up'] == True]
            df_put_spikes_down = df_agg_puts[df_agg_puts['is_spike_down'] == True]
            if not df_put_spikes_up.empty:
                fig.add_trace(go.Scatter(x=df_put_spikes_up['date_time'], y=df_put_spikes_up['spike_value'], mode='markers', name='Put Spike Up', marker=dict(color=spike_marker_up_color, size=7, symbol='triangle-up')), row=2, col=1, secondary_y=False)
            if not df_put_spikes_down.empty:
                fig.add_trace(go.Scatter(x=df_put_spikes_down['date_time'], y=df_put_spikes_down['spike_value'], mode='markers', name='Put Spike Down', marker=dict(color=spike_marker_down_color, size=7, symbol='triangle-down')), row=2, col=1, secondary_y=False)

    # Add Spot Price to both subplots
    if not df_spot_hist.empty and 'date_time' in df_spot_hist.columns and 'close' in df_spot_hist.columns:
        min_ts_options = df_calc['date_time'].min()
        max_ts_options = df_calc['date_time'].max()
        df_spot_plot = df_spot_hist[
            (df_spot_hist['date_time'] >= min_ts_options) & (df_spot_hist['date_time'] <= max_ts_options)
        ].copy()
        if not df_spot_plot.empty:
            fig.add_trace(go.Scatter(x=df_spot_plot['date_time'], y=df_spot_plot['close'], name=f"{coin_symbol} Spot", line=dict(color=spot_line_color, dash='solid', width=1), legendgroup="spot"), row=1, col=1, secondary_y=True)
            fig.add_trace(go.Scatter(x=df_spot_plot['date_time'], y=df_spot_plot['close'], name=f"{coin_symbol} Spot", line=dict(color=spot_line_color, dash='solid', width=1), legendgroup="spot", showlegend=False), row=2, col=1, secondary_y=True)


    fig.update_layout(
        height=800,
        hovermode='x unified',
        template=template,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        title={
            'text': f"Aggregated Intraday Premium Activity ({coin_symbol} - {selected_expiry_str})",
            'y':0.98, 'x':0.5, 'xanchor': 'center', 'yanchor': 'top'
        }
    )
    fig.update_yaxes(title_text=f"{agg_label} Premium % Change", zeroline=True, zerolinewidth=1, row=1, col=1, secondary_y=False)
    fig.update_yaxes(title_text="Spot Price ($)", showgrid=False, row=1, col=1, secondary_y=True)
    fig.update_yaxes(title_text=f"{agg_label} Premium % Change", zeroline=True, zerolinewidth=1, row=2, col=1, secondary_y=False)
    fig.update_yaxes(title_text="Spot Price ($)", showgrid=False, row=2, col=1, secondary_y=True)
    fig.update_xaxes(title_text="Timestamp (UTC)", row=2, col=1)

    st.plotly_chart(fig, use_container_width=True)        
def plot_mm_delta_gamma_hedge(portfolio_state_df, hedge_actions_df, symbol, net_gamma_sma_window=10):
    st.subheader(f"MM Delta-Gamma Hedging Simulation Visuals ({symbol})")
    if portfolio_state_df.empty:
        st.info("No portfolio state data to plot for MM Delta-Gamma Hedging Simulation.")
        logging.warning("plot_mm_delta_gamma_hedge: portfolio_state_df is empty.")
        return

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        subplot_titles=(
            "Net Portfolio Greeks (Delta & Gamma)",
            f"Underlying Hedge Position ({symbol}) & Spot Price",
            "Gamma Option Hedge Position",
        ),
        specs=[[{"secondary_y": True}], [{"secondary_y": True}], [{"secondary_y": False}]],
    )

    # Plot Net Delta
    if 'net_delta_final' in portfolio_state_df.columns and portfolio_state_df['net_delta_final'].notna().any():
        fig.add_trace(
            go.Scatter(
                x=portfolio_state_df['timestamp'],
                y=portfolio_state_df['net_delta_final'],
                mode='lines',
                name='Net Delta',
                line=dict(color='cyan'),
            ),
            secondary_y=False,
            row=1,
            col=1,
        )

    # Plot Net Gamma and SMA
    if 'net_gamma_final' in portfolio_state_df.columns and portfolio_state_df['net_gamma_final'].notna().any():
        fig.add_trace(
            go.Scatter(
                x=portfolio_state_df['timestamp'],
                y=portfolio_state_df['net_gamma_final'],
                mode='lines',
                name='Net Gamma (Raw)',
                line=dict(color='rgba(255,0,255,0.6)', width=1, dash='dot'),
            ),
            secondary_y=True,
            row=1,
            col=1,
        )
        num_valid_gamma_points = portfolio_state_df['net_gamma_final'].notna().sum()
        if net_gamma_sma_window >= 2 and num_valid_gamma_points >= net_gamma_sma_window:
            net_gamma_sma = portfolio_state_df['net_gamma_final'].rolling(
                window=net_gamma_sma_window, min_periods=1
            ).mean()
            fig.add_trace(
                go.Scatter(
                    x=portfolio_state_df['timestamp'],
                    y=net_gamma_sma,
                    mode='lines',
                    name=f'Net Gamma SMA ({net_gamma_sma_window})',
                    line=dict(color='gold', width=2, dash='solid'),
                ),
                secondary_y=True,
                row=1,
                col=1,
            )

    fig.add_hline(y=0, line_dash="dot", line_color="grey", row=1, col=1)

    # Plot Underlying Hedge Quantity
    if 'current_n_underlying' in portfolio_state_df.columns and portfolio_state_df['current_n_underlying'].notna().any():
        fig.add_trace(
            go.Scatter(
                x=portfolio_state_df['timestamp'],
                y=portfolio_state_df['current_n_underlying'],
                mode='lines',
                name=f'Underlying Hedge ({symbol})',
                line=dict(color='lightgreen'),
            ),
            secondary_y=False,
            row=2,
            col=1,
        )

    # Plot Spot Price
    if 'spot_price' in portfolio_state_df.columns and portfolio_state_df['spot_price'].notna().any():
        fig.add_trace(
            go.Scatter(
                x=portfolio_state_df['timestamp'],
                y=portfolio_state_df['spot_price'],
                mode='lines',
                name='Spot Price',
                line=dict(color='grey', dash='dash'),
            ),
            secondary_y=True,
            row=2,
            col=1,
        )

    # Plot Gamma Option Hedge Quantity
    if 'current_n_gamma_opt' in portfolio_state_df.columns and portfolio_state_df['current_n_gamma_opt'].notna().any():
        fig.add_trace(
            go.Scatter(
                x=portfolio_state_df['timestamp'],
                y=portfolio_state_df['current_n_gamma_opt'],
                mode='lines',
                name='Gamma Option Hedge Qty',
                line=dict(color='orange'),
            ),
            row=3,
            col=1,
        )

    # Plot Hedge Actions
    if not hedge_actions_df.empty and 'type' in hedge_actions_df.columns:
        underlying_trades = hedge_actions_df[hedge_actions_df['type'] == 'delta_underlying']
        gamma_option_trades = hedge_actions_df[hedge_actions_df['type'] == 'gamma_option']

        # Underlying Trades Markers
        for _, trade in underlying_trades.iterrows():
            state_at_trade_time = portfolio_state_df[portfolio_state_df['timestamp'] == trade['timestamp']]
            y_val = state_at_trade_time['current_n_underlying'].iloc[0] if not state_at_trade_time.empty else np.nan
            if pd.notna(y_val):
                # >>>>>>>>>> FIX WAS HERE <<<<<<<<<<
                fig.add_trace(
                    go.Scatter(
                        x=[trade['timestamp']],
                        y=[y_val],
                        mode='markers',
                        marker=dict(symbol='circle', size=4, color='red' if trade['action'] == 'sell' else 'lime'),
                        name=f"{trade['action']} Underlying",
                        showlegend=False,
                        hoverinfo='skip',
                    ),
                    row=2,  # Moved out of Scatter
                    col=1,  # Moved out of Scatter
                    secondary_y=False, # Moved out of Scatter
                )

        # Gamma Option Trades Markers
        for _, trade in gamma_option_trades.iterrows():
            state_at_trade_time = portfolio_state_df[portfolio_state_df['timestamp'] == trade['timestamp']]
            y_val_gamma = state_at_trade_time['current_n_gamma_opt'].iloc[0] if not state_at_trade_time.empty else np.nan
            if pd.notna(y_val_gamma):
                # >>>>>>>>>> FIX WAS HERE <<<<<<<<<<
                fig.add_trace(
                    go.Scatter(
                        x=[trade['timestamp']],
                        y=[y_val_gamma],
                        mode='markers',
                        marker=dict(symbol='circle', size=7, color='yellow' if trade['action'] == 'buy' else 'purple'),
                        name=f"{trade['action']} Gamma Option",
                        showlegend=False,
                        hoverinfo='skip',
                    ),
                    row=3, # Moved out of Scatter
                    col=1, # Moved out of Scatter
                )

    # Layout Configuration
    fig.update_layout(
        height=900,
        hovermode='x unified',
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        template="plotly_dark" if st.get_option("theme.base") == "dark" else "plotly_white",
    )
    fig.update_yaxes(title_text="Net Delta", secondary_y=False, row=1, col=1)
    fig.update_yaxes(title_text="Net Gamma", secondary_y=True, row=1, col=1, tickformat=".2e")
    fig.update_yaxes(title_text="Underlying Qty", secondary_y=False, row=2, col=1)
    fig.update_yaxes(title_text="Spot Price", secondary_y=True, row=2, col=1, showgrid=False)
    fig.update_yaxes(title_text="Gamma Option Qty", row=3, col=1)
    fig.update_xaxes(title_text="Timestamp", row=3, col=1)

    st.plotly_chart(fig, use_container_width=True)

def plot_daily_oi_and_premium_spike_summary( # New, clearer name
    df_options_activity: pd.DataFrame, # DataFrame with historical activity & LATEST OI per instrument
    coin_symbol: str,
    spot_price_latest: float,      # For the main title
    selected_expiry_str: str,
    premium_spike_info: dict,      # Expected: {'call_pct': float, 'call_date': date, 'put_pct': float, 'put_date': date}
    enable_debug_prints: bool = False
):
    """
    Plots:
    1. Daily bars representing the sum of LATEST Open Interest for all unique call/put 
       instruments that had activity on that historical day.
    2. Markers for the day with the highest aggregated "current OI of active instruments" for calls/puts.
    3. Annotations on the respective daily bars indicating the day the overall LARGEST INTRADAY 
       PREMIUM SPIKE occurred for any call/put option.
    """
    title_main = (
        f"Daily Sum of Current OI for Active Instruments & Max Intraday Premium Spike Days\n"
        f"{coin_symbol} (Spot: ${spot_price_latest:,.2f}, Expiry: {selected_expiry_str})"
    )

    if df_options_activity.empty:
        st.info("Daily OI/Premium Plot: Historical option activity data is empty.")
        return

    required_cols = ['date_time', 'open_interest', 'option_type', 'instrument_name']
    if not all(col in df_options_activity.columns for col in required_cols):
        missing = [col for col in required_cols if col not in df_options_activity.columns]
        st.warning(f"Daily OI/Premium Plot: Input DataFrame missing: {missing}")
        return

    df_calc = df_options_activity[required_cols].copy()
    df_calc['date_time'] = pd.to_datetime(df_calc['date_time'])
    df_calc['trading_day'] = df_calc['date_time'].dt.date # Ensure this is a date object for grouping
    df_calc['open_interest'] = pd.to_numeric(df_calc['open_interest'], errors='coerce').fillna(0)

    if enable_debug_prints:
        st.write("--- DEBUG (plot_daily_oi_and_premium_spike_summary): Input df_calc sample (first 10 distinct instruments) ---")
        st.dataframe(df_calc.drop_duplicates(subset=['instrument_name'])[['instrument_name', 'option_type', 'open_interest']].head(10))
        st.write(f"Total unique instruments in input: {df_calc['instrument_name'].nunique()}")
        st.write(f"Sum of 'open_interest' (latest) across all unique instruments: {df_calc.drop_duplicates(subset=['instrument_name'])['open_interest'].sum()}")

    # Step 1: Identify unique instruments active on each day, and their LATEST OI.
    # The 'open_interest' for an instrument is constant across all its rows (it's the latest).
    # So, grouping by 'trading_day', 'option_type', 'instrument_name' and taking 'first()' OI is fine.
    unique_active_instruments_with_latest_oi = df_calc.groupby(
        ['trading_day', 'option_type', 'instrument_name']
    )['open_interest'].first().reset_index()

    if enable_debug_prints:
        st.write("--- DEBUG: Unique Active Instruments with their Latest OI (sample) ---")
        st.dataframe(unique_active_instruments_with_latest_oi.head(10))

    # Step 2: Sum the LATEST OI of these unique active instruments per day and option type.
    daily_sum_of_latest_oi = unique_active_instruments_with_latest_oi.groupby(
        ['trading_day', 'option_type']
    )['open_interest'].sum().reset_index()
    
    if enable_debug_prints:
        st.write("--- DEBUG: Final Daily Sum of Latest OI (sample) ---")
        st.dataframe(daily_sum_of_latest_oi.head(10))

    df_calls_daily_oi = daily_sum_of_latest_oi[daily_sum_of_latest_oi['option_type'] == 'C'].copy()
    df_puts_daily_oi = daily_sum_of_latest_oi[daily_sum_of_latest_oi['option_type'] == 'P'].copy()

    if enable_debug_prints:
        if not df_calls_daily_oi.empty:
            st.write("--- DEBUG: Aggregated Calls Daily (Sum of Current OI) ---")
            st.dataframe(df_calls_daily_oi.head())
        if not df_puts_daily_oi.empty:
            st.write("--- DEBUG: Aggregated Puts Daily (Sum of Current OI) ---")
            st.dataframe(df_puts_daily_oi.head())
        if not df_calls_daily_oi.empty and not df_puts_daily_oi.empty:
            merged_debug = pd.merge(df_calls_daily_oi[['trading_day', 'open_interest']], 
                                    df_puts_daily_oi[['trading_day', 'open_interest']], 
                                    on='trading_day', suffixes=('_call', '_put'), how='outer')
            st.write("--- DEBUG: Calls vs Puts Daily Summed Current OI (Comparison) ---")
            st.dataframe(merged_debug.sort_values('trading_day').head(10))


    # Prepare for plotting
    if not df_calls_daily_oi.empty:
        df_calls_daily_oi['trading_day_dt'] = pd.to_datetime(df_calls_daily_oi['trading_day'])
        df_calls_daily_oi = df_calls_daily_oi.sort_values('trading_day_dt')
        df_calls_daily_oi['oi_thousands'] = df_calls_daily_oi['open_interest'] / 1000
    if not df_puts_daily_oi.empty:
        df_puts_daily_oi['trading_day_dt'] = pd.to_datetime(df_puts_daily_oi['trading_day'])
        df_puts_daily_oi = df_puts_daily_oi.sort_values('trading_day_dt')
        df_puts_daily_oi['oi_thousands'] = df_puts_daily_oi['open_interest'] / 1000
    
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.12, # Adjusted spacing
        subplot_titles=(f"{coin_symbol} Call Options OI", f"{coin_symbol} Put Options OI")
    )

    # Theme settings from image
    is_dark_theme = st.get_option("theme.base") == "dark" # Check Streamlit theme
    template = "plotly_dark" if is_dark_theme else "plotly_white"
    annotation_font_color = 'rgb(200,200,200)' if is_dark_theme else 'rgb(50,50,50)'
    subplot_title_color = 'rgb(220,220,220)' if is_dark_theme else 'rgb(30,30,30)'
    gridcolor = 'rgba(80,80,80,0.5)' if is_dark_theme else 'rgba(200,200,200,0.5)'
    bar_color_call = 'mediumblue'
    bar_color_put = 'purple'
    oi_marker_color_call = '#2ca02c' # Plotly green
    oi_marker_color_put = '#d62728'  # Plotly red

    # Plot Calls OI Bars
    if not df_calls_daily_oi.empty and 'oi_thousands' in df_calls_daily_oi.columns:
        fig.add_trace(
            go.Bar(x=df_calls_daily_oi['trading_day_dt'], y=df_calls_daily_oi['oi_thousands'], 
                   name="BTC Calls OI", marker_color=bar_color_call, legendgroup="calls"), # Name as in image
            row=1, col=1
        )
        # Max "Current OI Sum" Marker for Calls
        valid_call_oi = df_calls_daily_oi[df_calls_daily_oi['oi_thousands'] > 0]
        if not valid_call_oi.empty:
            max_oi_call_val = valid_call_oi['oi_thousands'].max()
            max_oi_call_date = valid_call_oi.loc[valid_call_oi['oi_thousands'].idxmax(), 'trading_day_dt']
            fig.add_trace(
                go.Scatter(x=[max_oi_call_date], y=[max_oi_call_val], mode='markers', 
                           name=f"Max Call OI ({max_oi_call_val:.1f}K)", 
                           marker=dict(size=10, color=oi_marker_color_call, symbol='triangle-up'), 
                           legendgroup="calls_max_oi", showlegend=True),
                row=1, col=1
            )
    else:
        fig.add_annotation(text="No Call OI Data", xref="paper", yref="paper", x=0.5, y=0.875, showarrow=False, font_color=annotation_font_color, row=1, col=1)

    # Plot Puts OI Bars
    if not df_puts_daily_oi.empty and 'oi_thousands' in df_puts_daily_oi.columns:
        fig.add_trace(
            go.Bar(x=df_puts_daily_oi['trading_day_dt'], y=df_puts_daily_oi['oi_thousands'], 
                   name="BTC Puts OI", marker_color=bar_color_put, legendgroup="puts"), # Name as in image
            row=2, col=1
        )
        # Max "Current OI Sum" Marker for Puts
        valid_put_oi = df_puts_daily_oi[df_puts_daily_oi['oi_thousands'] > 0]
        if not valid_put_oi.empty:
            max_oi_put_val = valid_put_oi['oi_thousands'].max()
            max_oi_put_date = valid_put_oi.loc[valid_put_oi['oi_thousands'].idxmax(), 'trading_day_dt']
            fig.add_trace(
                go.Scatter(x=[max_oi_put_date], y=[max_oi_put_val], mode='markers', 
                           name=f"Max Put OI ({max_oi_put_val:.1f}K)", 
                           marker=dict(size=10, color=oi_marker_color_put, symbol='triangle-up'), 
                           legendgroup="puts_max_oi", showlegend=True),
                row=2, col=1
            )
    else:
        fig.add_annotation(text="No Put OI Data", xref="paper", yref="paper", x=0.5, y=0.375, showarrow=False, font_color=annotation_font_color, row=2, col=1)

    # Annotations for Max Intraday Premium Spikes
    call_prem_spike_date = premium_spike_info.get('call_date')
    call_prem_spike_pct = premium_spike_info.get('call_pct')
    if call_prem_spike_date and call_prem_spike_pct is not None and not df_calls_daily_oi.empty:
        call_prem_spike_date_dt = pd.to_datetime(call_prem_spike_date) # Ensure it's datetime
        oi_series = df_calls_daily_oi[df_calls_daily_oi['trading_day_dt'] == call_prem_spike_date_dt]['oi_thousands']
        if not oi_series.empty:
            oi_val = oi_series.iloc[0]
            fig.add_annotation(
                x=call_prem_spike_date_dt, y=oi_val,
                text=f"Max Prem Spike: {call_prem_spike_pct:.1f}%",
                showarrow=True, arrowhead=2, arrowcolor="grey", ax=0, ay=-35,
                font=dict(color=annotation_font_color, size=9), bgcolor="rgba(50,50,50,0.7)" if is_dark_theme else "rgba(230,230,230,0.7)", 
                borderpad=2, bordercolor="grey", row=1, col=1
            )

    put_prem_spike_date = premium_spike_info.get('put_date')
    put_prem_spike_pct = premium_spike_info.get('put_pct')
    if put_prem_spike_date and put_prem_spike_pct is not None and not df_puts_daily_oi.empty:
        put_prem_spike_date_dt = pd.to_datetime(put_prem_spike_date)
        oi_series = df_puts_daily_oi[df_puts_daily_oi['trading_day_dt'] == put_prem_spike_date_dt]['oi_thousands']
        if not oi_series.empty:
            oi_val = oi_series.iloc[0]
            fig.add_annotation(
                x=put_prem_spike_date_dt, y=oi_val,
                text=f"Max Prem Spike: {put_prem_spike_pct:.1f}%",
                showarrow=True, arrowhead=2, arrowcolor="grey", ax=0, ay=-35,
                font=dict(color=annotation_font_color, size=9), bgcolor="rgba(50,50,50,0.7)" if is_dark_theme else "rgba(230,230,230,0.7)",
                borderpad=2, bordercolor="grey", row=2, col=1
            )

    fig.update_layout(
        title={'text': title_main, 'y':0.97, 'x':0.5, 'xanchor': 'center', 'yanchor': 'top', 'font': {'color': subplot_title_color, 'size': 15}},
        height=600, # Per image
        template=template,
        barmode='group',
        legend=dict(orientation="h", yanchor="bottom", y=-0.25, xanchor="center", x=0.5, font={'color': annotation_font_color}, bgcolor='rgba(0,0,0,0)'),
        hovermode='x unified',
        margin=dict(l=70, r=30, t=100, b=100) # Adjusted margins
    )
    # Update subplot titles font color
    for i, ann in enumerate(fig.layout.annotations):
        # Subplot titles are typically the first few annotations
        if i < 2 : # Assuming first two are subplot titles
             ann.update(font=dict(color=subplot_title_color, size=13))


    y_axis_config = dict(title_font={'color': subplot_title_color}, tickfont={'color': annotation_font_color}, gridcolor=gridcolor, zerolinecolor=gridcolor, tickformat=".0f")
    fig.update_yaxes(title_text="Open Interest (Thousands)", **y_axis_config, row=1, col=1)
    fig.update_yaxes(title_text="Open Interest (Thousands)", **y_axis_config, row=2, col=1)
    
    fig.update_xaxes(title_text="Date (UTC)", title_font={'color': subplot_title_color}, tickfont={'color': annotation_font_color}, gridcolor=grid_color, 
                     tickformat="%m/%d", # Matches image: "06/15"
                     dtick="D1", # One tick per day
                     row=2, col=1)
    fig.update_xaxes(showticklabels=True, tickformat="%m/%d", dtick="D1", row=1, col=1) # Ensure top x-axis also shows labels and format

    st.plotly_chart(fig, use_container_width=True)
def plot_intraday_premium_spikes_with_net_flow(
    df_options_hist: pd.DataFrame, # MUST have a 'net_volume_signal' column (-1 for net sell, 1 for net buy, 0 for neutral/unknown)
                                   # and 'pct_change' for premium spikes
    df_spot_hist: pd.DataFrame,
    coin_symbol: str,
    spot_price_latest: float,
    selected_expiry_str: str,
    spike_threshold_pct: float = 5.0 # Example: highlight spikes > 5%
):
    st.subheader(f"Intraday Premium Spikes (Net Flow Colored) & Spot - {selected_expiry_str}")

    if df_options_hist.empty or 'pct_change' not in df_options_hist.columns:
        st.info("Net Flow Spikes: Option data or 'pct_change' column is missing.")
        return
    if 'net_volume_signal' not in df_options_hist.columns:
        st.warning("Net Flow Spikes: 'net_volume_signal' column missing. Spikes will not be color-coded by flow.")
        df_options_hist['net_volume_signal'] = 0 # Default to neutral if missing

    # Filter for significant spikes
    df_spikes = df_options_hist[df_options_hist['pct_change'].abs() >= spike_threshold_pct].copy()
    if df_spikes.empty:
        st.info(f"No premium spikes >= {spike_threshold_pct}% found for this period.")
        return

    # Separate calls and puts
    df_call_spikes = df_spikes[df_spikes['option_type'] == 'C'].copy()
    df_put_spikes = df_spikes[df_spikes['option_type'] == 'P'].copy()

    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.05,
        subplot_titles=("Call Option Premium Spikes (Net Flow Colored)", "Put Option Premium Spikes (Net Flow Colored)"),
        specs=[[{"secondary_y": True}], [{"secondary_y": True}]]
    )

    min_ts = df_spikes['date_time'].min()
    max_ts = df_spikes['date_time'].max()
    df_spot_plot = df_spot_hist[(df_spot_hist['date_time'] >= min_ts) & (df_spot_hist['date_time'] <= max_ts)].copy() if not df_spot_hist.empty else pd.DataFrame()

    # Plotting function for spikes
    def plot_spikes_for_type(df_type_spikes, row, legend_group_prefix, color_buy='green', color_sell='red', color_neutral='grey'):
        if df_type_spikes.empty:
            return

        # Separate by net flow signal
        df_buy_pressure = df_type_spikes[df_type_spikes['net_volume_signal'] > 0]
        df_sell_pressure = df_type_spikes[df_type_spikes['net_volume_signal'] < 0]
        df_neutral_pressure = df_type_spikes[df_type_spikes['net_volume_signal'] == 0]

        for strike_label in df_type_spikes['strike_label'].unique(): # Assuming 'strike_label' exists
            df_strike_buy = df_buy_pressure[df_buy_pressure['strike_label'] == strike_label]
            df_strike_sell = df_sell_pressure[df_sell_pressure['strike_label'] == strike_label]
            df_strike_neutral = df_neutral_pressure[df_neutral_pressure['strike_label'] == strike_label]

            if not df_strike_buy.empty:
                fig.add_trace(go.Scatter(x=df_strike_buy['date_time'], y=df_strike_buy['pct_change'], mode='lines+markers', name=f"{strike_label} (Buy Flow)", line=dict(color=color_buy, width=1.5), marker=dict(size=5), legendgroup=f"{legend_group_prefix}_buy"), row=row, col=1, secondary_y=False)
            if not df_strike_sell.empty:
                fig.add_trace(go.Scatter(x=df_strike_sell['date_time'], y=df_strike_sell['pct_change'], mode='lines+markers', name=f"{strike_label} (Sell Flow)", line=dict(color=color_sell, width=1.5), marker=dict(size=5), legendgroup=f"{legend_group_prefix}_sell"), row=row, col=1, secondary_y=False)
            if not df_strike_neutral.empty:
                 fig.add_trace(go.Scatter(x=df_strike_neutral['date_time'], y=df_strike_neutral['pct_change'], mode='lines+markers', name=f"{strike_label} (Neutral/Unk)", line=dict(color=color_neutral, width=1, dash='dot'), marker=dict(size=4), legendgroup=f"{legend_group_prefix}_neutral"), row=row, col=1, secondary_y=False)


    # Add 'strike_label' if it doesn't exist
    if 'strike_label' not in df_call_spikes.columns and 'k' in df_call_spikes.columns:
        df_call_spikes['strike_label'] = df_call_spikes['k'].apply(lambda x: f"K {int(x)}")
    if 'strike_label' not in df_put_spikes.columns and 'k' in df_put_spikes.columns:
        df_put_spikes['strike_label'] = df_put_spikes['k'].apply(lambda x: f"K {int(x)}")

    plot_spikes_for_type(df_call_spikes, 1, "call")
    plot_spikes_for_type(df_put_spikes, 2, "put")

    # Add spot price
    if not df_spot_plot.empty:
        fig.add_trace(go.Scatter(x=df_spot_plot['date_time'], y=df_spot_plot['close'], name=f"{coin_symbol} Spot", line=dict(color='orange', dash='dash')), row=1, col=1, secondary_y=True)
        fig.add_trace(go.Scatter(x=df_spot_plot['date_time'], y=df_spot_plot['close'], name=f"{coin_symbol} Spot", line=dict(color='orange', dash='dash'), showlegend=False), row=2, col=1, secondary_y=True) # Duplicate for second plot without legend

    fig.update_layout(height=800, title_text=f"Intraday Premium Spikes (Net Flow) - {selected_expiry_str}", hovermode='x unified', template="plotly_dark" if st.get_option("theme.base") == "dark" else "plotly_white")
    fig.update_yaxes(title_text="Premium % Change", row=1, col=1, secondary_y=False)
    fig.update_yaxes(title_text="Spot Price ($)", row=1, col=1, secondary_y=True, showgrid=False)
    fig.update_yaxes(title_text="Premium % Change", row=2, col=1, secondary_y=False)
    fig.update_yaxes(title_text="Spot Price ($)", row=2, col=1, secondary_y=True, showgrid=False)
    fig.update_xaxes(title_text="Timestamp (UTC)", row=2, col=1)
    st.plotly_chart(fig, use_container_width=True)

    # Example call (you'd need to prepare df_options_hist with 'pct_change' and 'net_volume_signal'):
    # simulate_net_flow_and_plot() # You'd call this from main
def calculate_aggregated_spike_activity(
    df_options_live: pd.DataFrame, # DataFrame with latest N minutes of data
    spot_price: float,
    spike_threshold_pct: float = 2.0, # e.g., spike is > 2% change
    time_window_minutes: int = 5      # Look at spikes in the last 5 mins
):
    if df_options_live.empty:
        return {"total_spikes": 0, "call_spikes": 0, "put_spikes": 0, "call_spike_ratio": 0,
                "otm_call_spikes": 0, "atm_put_spikes": 0, "summary_string": "No data"}

    # Ensure 'date_time' is datetime
    df_options_live['date_time'] = pd.to_datetime(df_options_live['date_time'])
    
    # Calculate premium change over the window (simplistic: price_now vs price_N_mins_ago)
    # A more robust way is groupby instrument and then pct_change over rolling window or first/last in window
    
    # For this example, let's assume 'mark_price_close' is the current price
    # and we need a previous price. This part is complex for true real-time without proper state management.
    # Let's assume df_options_live is ALREADY filtered for the last N minutes and has 'prev_mark_price'.
    # In a real system, you'd fetch data periodically and compare.
    
    # --- This part needs robust implementation for fetching previous prices ---
    # Simplified: assume 'pct_change_N_min' is pre-calculated for this example
    if 'pct_change_N_min' not in df_options_live.columns:
        # Simulate: In a real scenario, this would be based on comparing current
        # price to price from N minutes ago for each instrument.
        df_options_live['pct_change_N_min'] = (np.random.rand(len(df_options_live)) - 0.5) * spike_threshold_pct * 2.5
        logging.warning("AggregatedSpikes: 'pct_change_N_min' not found, using random data for demo.")


    significant_spikes_df = df_options_live[df_options_live['pct_change_N_min'].abs() >= spike_threshold_pct].copy()

    total_spikes = len(significant_spikes_df)
    call_spikes = len(significant_spikes_df[significant_spikes_df['option_type'] == 'C'])
    put_spikes = len(significant_spikes_df[significant_spikes_df['option_type'] == 'P'])
    call_spike_ratio = call_spikes / total_spikes if total_spikes > 0 else 0

    # Moneyness for OTM/ATM classification (requires 'k' and 'spot_price')
    if 'k' in significant_spikes_df.columns and pd.notna(spot_price):
        significant_spikes_df['moneyness'] = significant_spikes_df['k'] / spot_price
        otm_calls = significant_spikes_df[
            (significant_spikes_df['option_type'] == 'C') & (significant_spikes_df['moneyness'] > 1.02) # Example: 2% OTM
        ]
        atm_puts = significant_spikes_df[ # Example: ATM within +/- 2%
            (significant_spikes_df['option_type'] == 'P') & (significant_spikes_df['moneyness'].between(0.98, 1.02))
        ]
        otm_call_spikes_count = len(otm_calls)
        atm_put_spikes_count = len(atm_puts)
    else:
        otm_call_spikes_count = "N/A (Missing K/Spot)"
        atm_put_spikes_count = "N/A (Missing K/Spot)"

    summary = (
        f"Spikes (>{spike_threshold_pct}% in last {time_window_minutes}m): Total={total_spikes} | "
        f"Calls={call_spikes} ({call_spike_ratio:.0%}) | Puts={put_spikes} | "
        f"OTM-C Spikes={otm_call_spikes_count} | ATM-P Spikes={atm_put_spikes_count}"
    )
    
    results = {
        "total_spikes": total_spikes, "call_spikes": call_spikes, "put_spikes": put_spikes,
        "call_spike_ratio": call_spike_ratio, "otm_call_spikes": otm_call_spikes_count,
        "atm_put_spikes": atm_put_spikes_count, "summary_string": summary
    }
    return results

# In main(), you would periodically fetch latest data and call this:
# latest_options_data = fetch_recent_option_data(minutes_lookback=5) # Your function to get recent data
# spot_price_now = get_current_spot()
# spike_activity = calculate_aggregated_spike_activity(latest_options_data, spot_price_now)
# st.text(spike_activity['summary_string'])
# st.metric("Call Spike Ratio (last 5m)", f"{spike_activity['call_spike_ratio']:.0%}")
from scipy.stats import linregress

def calculate_option_beta(
    df_option_hist_instrument: pd.DataFrame, # Historical data for ONE instrument ('mark_price_close')
    df_spot_hist_aligned: pd.DataFrame,    # Spot history ('close') aligned to option timestamps
    rolling_window: int = 12 # e.g., 12 * 5min = 1 hour window
):
    if df_option_hist_instrument.empty or df_spot_hist_aligned.empty:
        return pd.Series(dtype=float) # Return empty series
    if len(df_option_hist_instrument) < rolling_window:
        return pd.Series(dtype=float) # Not enough data

    # Ensure indices are aligned for correct calculation if not already merged
    # This assumes df_spot_hist_aligned is already merged or perfectly aligned
    
    option_returns = df_option_hist_instrument['mark_price_close'].pct_change().fillna(0)
    spot_returns = df_spot_hist_aligned['close'].pct_change().fillna(0)

    # Rolling Beta calculation
    # Beta = Cov(OptionReturns, SpotReturns) / Var(SpotReturns)
    cov_series = option_returns.rolling(window=rolling_window).cov(spot_returns)
    var_spot_series = spot_returns.rolling(window=rolling_window).var()
    
    beta_series = cov_series / var_spot_series
    beta_series = beta_series.replace([np.inf, -np.inf], np.nan) # Handle potential division by zero

    return beta_series # This will be a Series of beta values over time

# In main() or analysis loop for a specific instrument:
# Assume 'dft_instrument' is historical data for one option, and 'df_spot_for_instrument' is aligned spot data
# option_beta_ts = calculate_option_beta(dft_instrument, df_spot_for_instrument)
# if not option_beta_ts.empty:
#     latest_beta = option_beta_ts.iloc[-1]
#     theoretical_delta = dft_instrument['delta'].iloc[-1] # Assuming delta is available
#     st.write(f"Instrument: {instr_name}, Latest Beta (1hr): {latest_beta:.2f}, Theoretical Delta: {theoretical_delta:.2f}")
#     if pd.notna(latest_beta) and pd.notna(theoretical_delta) and abs(latest_beta - theoretical_delta) > 0.1: # Example threshold
#         st.warning(f"ALERT: Beta ({latest_beta:.2f}) significantly different from Delta ({theoretical_delta:.2f}) for {instr_name}")
def calculate_flow_residual(
    df_instrument_hist: pd.DataFrame # Must contain 'mark_price_close', 'delta', 'gamma', 'theta', 'vega', 'iv_close', 'date_time', 'spot_hist'
):
    if df_instrument_hist.empty or len(df_instrument_hist) < 2:
        logging.warning("FlowResidual: Input df is empty or too short.")
        return pd.Series(dtype=float), pd.Series(dtype=float) # Return two empty series

    df = df_instrument_hist.copy()
    df = df.sort_values('date_time').reset_index(drop=True) # Ensure sorted index for shift

    # Actual premium change
    df['actual_prem_change'] = df['mark_price_close'].diff()

    # Changes in market variables
    df['spot_change'] = df['spot_hist'].diff()
    df['iv_change_points'] = df['iv_close'].diff() # IV change is in absolute terms (e.g., 0.51 - 0.50 = 0.01)
    df['dt_days'] = df['date_time'].diff().dt.total_seconds() / (365 * 24 * 3600 * 365) # Time passed in days for daily theta

    # Use greeks from the PREVIOUS period (t-1) to predict change from t-1 to t
    # This aligns with how greeks are typically used for P&L explanation
    delta_t_minus_1 = df['delta'].shift(1)
    gamma_t_minus_1 = df['gamma'].shift(1)
    theta_t_minus_1 = df['theta'].shift(1) # Assuming Theta is per day
    vega_t_minus_1 = df['vega'].shift(1)   # Assuming Vega is per 1 vol point (0.01 change in IV)

    # Expected premium change components
    df['exp_delta_change'] = delta_t_minus_1 * df['spot_change']
    df['exp_gamma_change'] = 0.5 * gamma_t_minus_1 * (df['spot_change']**2)
    df['exp_theta_change'] = theta_t_minus_1 * df['dt_days'] 
    df['exp_vega_change']  = vega_t_minus_1 * (df['iv_change_points'] * 100) # Vega is per 1% IV (1 vol point)

    df['expected_prem_change_total_greeks'] = (
        df['exp_delta_change'].fillna(0) +
        df['exp_gamma_change'].fillna(0) +
        df['exp_theta_change'].fillna(0) +
        df['exp_vega_change'].fillna(0)
    )
    
    df['flow_residual'] = df['actual_prem_change'] - df['expected_prem_change_total_greeks']
    
    # For a simpler "Spot-Adjusted Flow": Actual Change - Delta-Predicted Change
    df['spot_adjusted_flow'] = df['actual_prem_change'] - df['exp_delta_change']

    # Return both the full flow residual and the simpler spot-adjusted flow
    return df['flow_residual'], df['spot_adjusted_flow']
def display_mm_gamma_adjustment_analysis(dft_latest_snap, spot_price, snapshot_time_utc, risk_free_rate=0.0):
    st.subheader("MM Indicative Delta-Gamma Hedge Adjustment (Selected Expiry)")
    st.caption("Assumes Market Maker is short the entire displayed option book for this expiry. "
               "Shows theoretical adjustment using a near-ATM call from the same expiry to hedge gamma.")

    log_prefix = "MM_DG_Adjust:"

    required_cols = ['instrument_name', 'k', 'option_type', 'iv_close', 'open_interest', 'expiry_datetime_col']
    if dft_latest_snap.empty or not all(c in dft_latest_snap.columns for c in required_cols):
        st.warning(f"{log_prefix} Cannot perform analysis: Latest snapshot data missing required columns or empty.")
        logging.warning(f"{log_prefix} dft_latest_snap empty or missing columns.")
        return
    if pd.isna(spot_price) or spot_price <= 0:
        st.warning(f"{log_prefix} Invalid spot price: {spot_price}.")
        return

    df_book = dft_latest_snap.copy()
    df_book['open_interest'] = pd.to_numeric(df_book['open_interest'], errors='coerce').fillna(0)
    df_book = df_book[df_book['open_interest'] > 0]

    if df_book.empty:
        st.info(f"{log_prefix} No options with open interest in the latest snapshot for this expiry.")
        return

    st.write("Calculating MM Book Greeks (assuming MM is short the book)...")
    df_book['mm_delta_pos'] = -1 * df_book.apply(
        lambda r: compute_delta(r, spot_price, snapshot_time_utc, risk_free_rate), axis=1
    ) * df_book['open_interest']

    df_book['mm_gamma_pos'] = -1 * df_book.apply(
        lambda r: compute_gamma(r, spot_price, snapshot_time_utc, risk_free_rate), axis=1
    ) * df_book['open_interest']

    mm_net_delta_initial = df_book['mm_delta_pos'].sum(skipna=True)
    mm_net_gamma_initial = df_book['mm_gamma_pos'].sum(skipna=True)

    if pd.isna(mm_net_delta_initial) or pd.isna(mm_net_gamma_initial):
        st.error(f"{log_prefix} Failed to calculate initial MM book greeks. Check option data.")
        return

    st.metric("MM Initial Net Delta (Book)", f"{mm_net_delta_initial:,.2f}")
    st.metric("MM Initial Net Gamma (Book)", f"{mm_net_gamma_initial:,.4f}")

    gamma_hedger_selected = None

    if df_book.empty or 'option_type' not in df_book.columns:
        logging.warning(f"{log_prefix} df_book is empty or missing 'option_type'. Cannot select calls.")
        all_calls_in_book = pd.DataFrame() # Define it as an empty DataFrame
    else:
        all_calls_in_book = df_book[df_book['option_type'] == 'C'].copy()

    if not all_calls_in_book.empty:
        all_calls_in_book['moneyness_dist'] = abs(all_calls_in_book['k'] - spot_price)
        atm_ish_calls = all_calls_in_book[all_calls_in_book['k'] >= spot_price].sort_values('moneyness_dist')
        if not atm_ish_calls.empty:
            gamma_hedger_selected_name = atm_ish_calls['instrument_name'].iloc[0]
        else:
            atm_ish_calls = all_calls_in_book.sort_values('moneyness_dist')
            if not atm_ish_calls.empty:
                gamma_hedger_selected_name = atm_ish_calls['instrument_name'].iloc[0]
            else: gamma_hedger_selected_name = None

        if gamma_hedger_selected_name:
            gamma_hedger_selected_row_data = df_book[df_book['instrument_name'] == gamma_hedger_selected_name].iloc[[0]]
            if not gamma_hedger_selected_row_data.empty:
                 gamma_hedger_selected = gamma_hedger_selected_row_data.iloc[0].copy()

    if gamma_hedger_selected is None or gamma_hedger_selected.empty:
        st.warning(f"{log_prefix} Could not select a suitable Call option from the book for gamma hedging.")
        return

    hedger_details_name = gamma_hedger_selected['instrument_name']
    st.info(f"Selected Gamma Hedging Instrument: {hedger_details_name}")

    D_h = compute_delta(gamma_hedger_selected, spot_price, snapshot_time_utc, risk_free_rate)
    G_h = compute_gamma(gamma_hedger_selected, spot_price, snapshot_time_utc, risk_free_rate)

    if pd.isna(D_h) or pd.isna(G_h) or abs(G_h) < 1e-7:
        st.error(f"{log_prefix} Invalid greeks for selected gamma hedging instrument ({hedger_details_name}): Delta={D_h}, Gamma={G_h}")
        return

    N_h = -mm_net_gamma_initial / G_h
    delta_from_gamma_hedge = N_h * D_h
    mm_net_delta_post_gamma_hedge = mm_net_delta_initial + delta_from_gamma_hedge
    underlying_hedge_qty = -mm_net_delta_post_gamma_hedge

    st.markdown("#### Indicative Gamma Hedge Adjustment:")
    cols_gamma_hedge = st.columns(3)
    with cols_gamma_hedge[0]:
        st.metric("Gamma Hedger Delta (Dₕ)", f"{D_h:.4f}")
    with cols_gamma_hedge[1]:
        st.metric("Gamma Hedger Gamma (Gₕ)", f"{G_h:.6f}")
    with cols_gamma_hedge[2]:
        action_gh = "Buy" if N_h > 0 else "Sell" if N_h < 0 else "Hold"
        st.metric(f"Hedge Option Qty ({action_gh})", f"{abs(N_h):,.2f} units")

    st.metric("Delta Change from Gamma Hedge", f"{delta_from_gamma_hedge:,.2f}")

    st.markdown("---")
    st.markdown("#### Indicative Final Delta Hedge (Post-Gamma Adj.):")
    st.metric("MM Net Delta (After Gamma Hedge)", f"{mm_net_delta_post_gamma_hedge:,.2f}")

    action_underlying = "Buy" if underlying_hedge_qty > 0 else "Sell" if underlying_hedge_qty < 0 else "Hold"
    st.metric(f"Final Underlying Hedge ({action_underlying} Spot/Perp)", f"{abs(underlying_hedge_qty):,.2f} {st.session_state.selected_coin}")

    final_net_delta_book = mm_net_delta_post_gamma_hedge + underlying_hedge_qty
    st.success(f"**Resulting Book Net Delta (Post-All Adjustments):** {final_net_delta_book:,.4f} (should be ~0)")
    st.caption("This indicates the spot/perp hedge needed for the MM to become delta-neutral *after* also neutralizing gamma with the chosen option.")
    logging.info(f"{log_prefix} Displayed MM gamma adjustment analysis.")
def plot_daily_oi_spikes_with_premium_comparison(
    df_options_hist: pd.DataFrame,
    df_spot_hist: pd.DataFrame,
    coin_symbol: str,
    spot_price_latest: float,
    selected_expiry_str: str,
    premium_spike_info: dict = None
):
    """
    Plots daily open interest spikes for call and put options with strikes below the spot price,
    and compares with intraday premium spikes if data is provided.

    Parameters:
    - df_options_hist: DataFrame with historical option data (dft_with_hist_greeks).
    - df_spot_hist: DataFrame with historical spot prices (df_krak_5m).
    - coin_symbol: Symbol of the cryptocurrency (e.g., 'BTC').
    - spot_price_latest: Latest spot price for title display.
    - selected_expiry_str: Expiry date string (e.g., '27JUN25').
    - premium_spike_data: Optional dict containing max premium spike data (from plot_intraday_premium_spikes).
    """
    st.subheader(f"Daily OI Spikes vs Premium Spikes for {coin_symbol} Options (Expiry: {selected_expiry_str})")
    st.caption("Shows daily open interest spikes for options with strikes below spot price, with markers for highest spikes. Optional comparison with intraday premium spikes.")

    # Validate inputs
    if df_options_hist.empty or df_spot_hist.empty:
        st.info("OI Spikes: Historical option or spot data is empty.")
        logging.warning("plot_daily_oi_spikes_with_premium_comparison: df_options_hist or df_spot_hist is empty.")
        return

    required_cols = ['date_time', 'instrument_name', 'k', 'option_type', 'mark_price_close', 'open_interest', 'spot_hist']
    if not all(col in df_options_hist.columns for col in required_cols):
        missing = [col for col in required_cols if col not in df_options_hist.columns]
        st.warning(f"OI Spikes: Missing required columns in option data: {missing}")
        logging.warning(f"plot_daily_oi_spikes_with_premium_comparison: Missing columns: {missing}")
        return

    # Filter for options with strikes below spot price
    df_filtered = df_options_hist[df_options_hist['k'] < df_options_hist['spot_hist']].copy()
    if df_filtered.empty:
        st.info("OI Spikes: No options with strikes below spot price in historical data.")
        logging.info("plot_daily_oi_spikes_with_premium_comparison: No options with K < spot_hist.")
        return

    # Aggregate daily open interest
    df_filtered['trading_day'] = df_filtered['date_time'].dt.date
    # Split into calls and puts
    df_calls_daily = df_daily_oi[df_daily_oi['option_type'] == 'C'].copy()
    df_puts_daily = df_daily_oi[df_daily_oi['option_type'] == 'P'].copy()

    # Convert trading_day to datetime for plotting
    df_calls_daily['trading_day'] = pd.to_datetime(df_calls_daily['trading_day'])
    df_puts_daily['trading_day'] = pd.to_datetime(df_puts_daily['trading_day'])

    # Initialize subplots
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.1,
        subplot_titles=(f"{coin_symbol} Call Options OI Spikes", f"{coin_symbol} Put Options OI Spikes")
    )

    # Define spike threshold (e.g., top 10% of daily OI values)
    def plot_oi_spikes(df_daily, row_num, color_base, marker_color, premium_spike_ref=None):
        if df_daily.empty:
            fig.add_annotation(
                text="No Data Available",
                xref="paper", yref="paper",
                x=0.5, y=0.5,
                showarrow=False,
                font=dict(size=12, color="grey"),
                row=row_num, col=1
            )
            return

        # Normalize OI to thousands
        df_daily['oi_thousands'] = df_daily['open_interest'] / 1000

        # Calculate mean and standard deviation for spike detection
        mean_oi = df_daily['oi_thousands'].mean()
        std_oi = df_daily['oi_thousands'].std()
        spike_threshold = mean_oi + std_oi  # Simple threshold for spikes

        # Plot bars
        fig.add_trace(
            go.Bar(
                x=df_daily['trading_day'],
                y=df_daily['oi_thousands'],
                name=f"{coin_symbol} {('Calls' if row_num == 1 else 'Puts')} OI",
                marker_color=color_base,
                opacity=0.6,
                showlegend=True
            ),
            row=row_num, col=1
        )

        # Identify and mark highest spikes
        max_oi = df_daily['oi_thousands'].max()
        if max_oi > 0:
            max_oi_date = df_daily.loc[df_daily['oi_thousands'].idxmax(), 'trading_day']
            fig.add_trace(
                go.Scatter(
                    x=[max_oi_date],
                    y=[max_oi],
                    mode='markers',
                    name=f"Max OI Spike ({max_oi:.1f}K)",
                    marker=dict(size=10, color=marker_color, symbol='triangle-up'),
                    showlegend=True
                ),
                row=row_num, col=1
            )

        # Optional comparison with premium spikes
        if premium_spike_ref and row_num == 1 and 'max_spike_call' in premium_spike_ref:
            max_premium_spike = premium_spike_ref['max_spike_call']
            fig.add_annotation(
                text=f"Max Prem Spike: {max_premium_spike:.1f}%",
                x=max_oi_date,
                y=max_oi,
                xanchor="left",
                yanchor="bottom",
                showarrow=True,
                arrowhead=2,
                ax=20,
                ay=-30,
                font=dict(size=10, color="white"),
                row=row_num, col=1
            )
        elif premium_spike_ref and row_num == 2 and 'max_spike_put' in premium_spike_ref:
            max_premium_spike = premium_spike_ref['max_spike_put']
            fig.add_annotation(
                text=f"Max Prem Spike: {max_premium_spike:.1f}%",
                x=max_oi_date,
                y=max_oi,
                xanchor="left",
                yanchor="bottom",
                showarrow=True,
                arrowhead=2,
                ax=20,
                ay=-30,
                font=dict(size=10, color="white"),
                row=row_num, col=1
            )

    # Plot Calls (top subplot)
    plot_oi_spikes(df_calls_daily, 1, 'blue', 'green', premium_spike_info)

    # Plot Puts (bottom subplot)
    plot_oi_spikes(df_puts_daily, 2, 'purple', 'red', premium_spike_info)

    # Update layout with dark theme
    fig.update_layout(
        title=f"Daily OI Spikes vs Premium Spikes for {coin_symbol} (Spot: ${spot_price_latest:,.2f}, Expiry: {selected_expiry_str})",
        height=600,
        plot_bgcolor='rgba(14, 17, 23, 1)',
        paper_bgcolor='rgba(14, 17, 23, 1)',
        font_color='rgb(220,220,220)',
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.2,
            xanchor="center",
            x=0.5,
            bgcolor='rgba(40,40,40,0.85)',
            bordercolor='rgba(100,100,100,0.5)',
            font=dict(color='rgb(220,220,220)')
        ),
        hovermode='x unified',
        margin=dict(l=40, r=40, t=60, b=40)
    )

    # Update axes
    fig.update_yaxes(title_text="Open Interest (Thousands)", row=1, col=1, tickformat=".0f")
    fig.update_yaxes(title_text="Open Interest (Thousands)", row=2, col=1, tickformat=".0f")
    fig.update_xaxes(title_text="Date (UTC)", row=2, col=1, tickformat="%m/%d")

    # Display plot
    st.plotly_chart(fig, use_container_width=True)

    # Additional metrics
    if not df_calls_daily.empty:
        max_oi_call = df_calls_daily['oi_thousands'].max()
        st.metric("Max Call OI Spike", f"{max_oi_call:.1f}K")
    if not df_puts_daily.empty:
        max_oi_put = df_puts_daily['oi_thousands'].max()
        st.metric("Max Put OI Spike", f"{max_oi_put:.1f}K")     
# --- START: New Plotting Function (Dark Style) with Y-Axis Fix ---

def plot_hedging_summary_dashboard_dark_style(
    portfolio_history_df: pd.DataFrame,
    hedge_actions_df: pd.DataFrame,
    base_hedging_threshold: float,
    is_dynamic_threshold_used: bool,
    asset_symbol: str,
    current_spot_price_for_title: float
):
    if portfolio_history_df.empty:
        st.info("No portfolio history data to plot for the dark-style dashboard.")
        return

    plot_df = portfolio_history_df.copy()
    if 'timestamp' in plot_df.columns:
        plot_df['timestamp'] = pd.to_datetime(plot_df['timestamp'])
        plot_df = plot_df.sort_values('timestamp')
    else:
        st.error("Dark Dashboard: 'timestamp' column missing in portfolio_history_df.")
        return

    primary_delta_col = 'net_portfolio_delta'
    # Ensure primary_delta_col is usable if 'net_portfolio_delta_after_step' is not chosen or not present
    if primary_delta_col not in plot_df.columns:
        if 'net_portfolio_delta_after_step' in plot_df.columns :
             # If primary is missing but after_step exists, we might use after_step later
             pass
        else: # Neither primary nor after_step exists
            st.error(f"Dark Dashboard: Essential delta columns ('{primary_delta_col}', 'net_portfolio_delta_after_step') are missing.")
            return


    # M2M Calculations (copied from your provided code)
    if 'cumulative_hedge_delta' in plot_df.columns and 'spot_price' in plot_df.columns:
        if 'hedge_position_value' not in plot_df.columns:
            plot_df['hedge_position_value'] = plot_df['cumulative_hedge_delta'] * plot_df['spot_price']
    else:
        if 'hedge_position_value' not in plot_df.columns:
            plot_df['hedge_position_value'] = np.nan
            logging.warning("Dark Dashboard: 'cumulative_hedge_delta' or 'spot_price' missing, cannot calculate 'hedge_position_value'.")

    if all(c in plot_df.columns for c in ['mm_option_book_value', 'hedge_position_value', 'cumulative_trading_costs']):
        if 'total_portfolio_value_net_cost' not in plot_df.columns:
             plot_df['total_portfolio_value_net_cost'] = plot_df['mm_option_book_value'] + plot_df['hedge_position_value'] - plot_df['cumulative_trading_costs']
    else:
        if 'total_portfolio_value_net_cost' not in plot_df.columns:
            plot_df['total_portfolio_value_net_cost'] = np.nan
            missing_for_total_pnl = [c for c in ['mm_option_book_value', 'hedge_position_value', 'cumulative_trading_costs'] if c not in plot_df.columns]
            logging.warning(f"Dark Dashboard: Columns {missing_for_total_pnl} missing, cannot calculate 'total_portfolio_value_net_cost'.")

    # --- MODIFICATION HERE ---
    required_cols_plot_df = [
        'timestamp', primary_delta_col, 'net_portfolio_delta_after_step', # Added 'net_portfolio_delta_after_step'
        'spot_price', 'cumulative_pnl', 'cumulative_trading_costs',
        'mm_option_book_value', 'hedge_position_value', 'total_portfolio_value_net_cost'
    ]
    # Filter out any columns from required_cols_plot_df that are not actually in plot_df.columns
    # This prevents KeyErrors if a "required" column is completely missing from the input dataframe.
    actual_required_cols = [col for col in required_cols_plot_df if col in plot_df.columns]
    
    plottable_cols = {
        col: plot_df[col].notna().any() for col in actual_required_cols
    }
    # Ensure all keys from actual_required_cols are in plottable_cols, even if they are all NaN (value will be False)
    for col in actual_required_cols:
        if col not in plottable_cols:
            plottable_cols[col] = False


    plot_start_time = plot_df['timestamp'].min() if 'timestamp' in plot_df.columns and not plot_df.empty else None
    plot_end_time = plot_df['timestamp'].max() if 'timestamp' in plot_df.columns and not plot_df.empty else None

    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.03,
                        subplot_titles=("Net Portfolio Delta & Spot Price", "Cumulative P&L and Trading Costs", "Portfolio M2M Components"),
                        specs=[[{"secondary_y": True}], [{"secondary_y": True}], [{"secondary_y": True}]])

    delta_line_col = 'net_portfolio_delta_after_step' if 'net_portfolio_delta_after_step' in plot_df.columns and plot_df['net_portfolio_delta_after_step'].notna().any() else primary_delta_col
    
    # Check plottability for the *chosen* delta_line_col
    if delta_line_col in plottable_cols and plottable_cols[delta_line_col]:
        fig.add_trace(go.Scatter(x=plot_df['timestamp'], y=plot_df[delta_line_col], name='Net Portfolio Delta', line=dict(color='blue', width=1.5)), row=1, col=1, secondary_y=False)
    elif primary_delta_col in plottable_cols and plottable_cols[primary_delta_col]: # Fallback if chosen delta_line_col isn't plottable but primary is
        fig.add_trace(go.Scatter(x=plot_df['timestamp'], y=plot_df[primary_delta_col], name='Net Portfolio Delta', line=dict(color='blue', width=1.5)), row=1, col=1, secondary_y=False)
        logging.warning(f"Dark Dashboard: Plotting with '{primary_delta_col}' as '{delta_line_col}' was not plottable.")
    else:
        logging.warning(f"Dark Dashboard: Neither '{delta_line_col}' nor '{primary_delta_col}' are plottable.")


    if 'spot_price' in plottable_cols and plottable_cols['spot_price']: # Check generic 'spot_price' key
        fig.add_trace(go.Scatter(x=plot_df['timestamp'], y=plot_df['spot_price'], name='Spot Price', line=dict(color='orange', width=1.5)), row=1, col=1, secondary_y=True)

    # ... (rest of your plotting logic, using similar checks for other columns from plottable_cols)
    # Example for cumulative_pnl:
    if 'cumulative_pnl' in plottable_cols and plottable_cols['cumulative_pnl']:
        fig.add_trace(go.Scatter(x=plot_df['timestamp'], y=plot_df['cumulative_pnl'], name='Cumulative P&L (Net)', line=dict(color='green', width=1.5)), row=2, col=1, secondary_y=False)
    # ... and so on for other traces ...

    # Ensure hedge_actions_df checks are also robust
    if not hedge_actions_df.empty and 'timestamp' in hedge_actions_df.columns:
        triggers_df = hedge_actions_df.copy()
        if 'timestamp' in triggers_df.columns: # Ensure timestamp column exists
            triggers_df['timestamp'] = pd.to_datetime(triggers_df['timestamp'])
            if plot_start_time and plot_end_time:
                triggers_df = triggers_df[(triggers_df['timestamp'] >= plot_start_time) & (triggers_df['timestamp'] <= plot_end_time)]
        
            if 'delta_before_trade_in_step' in triggers_df.columns and \
               'size_underlying' in triggers_df.columns and \
               'spot_price_at_trade' in triggers_df.columns and \
               'action' in triggers_df.columns: # Added check for 'action'
                
                buys = triggers_df[triggers_df['action'] == 'buy']
                sells = triggers_df[triggers_df['action'] == 'sell']
                
                if not buys.empty and buys['delta_before_trade_in_step'].notna().any() and buys['size_underlying'].notna().any() and buys['spot_price_at_trade'].notna().any():
                    buy_marker_sizes = get_scaled_marker_sizes(buys['size_underlying'])
                    fig.add_trace(go.Scatter(x=buys['timestamp'], y=buys['delta_before_trade_in_step'], mode='markers', name='Buy Hedge Triggered', marker=dict(symbol='triangle-up', size=buy_marker_sizes, color='green'), hoverinfo='text', text=[f"Buy {s:.3f} @{p:,.2f}" for s, p in zip(buys['size_underlying'], buys['spot_price_at_trade'])]), row=1, col=1, secondary_y=False)
                if not sells.empty and sells['delta_before_trade_in_step'].notna().any() and sells['size_underlying'].notna().any() and sells['spot_price_at_trade'].notna().any():
                    sell_marker_sizes = get_scaled_marker_sizes(sells['size_underlying'])
                    fig.add_trace(go.Scatter(x=sells['timestamp'], y=sells['delta_before_trade_in_step'], mode='markers', name='Sell Hedge Triggered', marker=dict(symbol='triangle-down', size=sell_marker_sizes, color='red'), hoverinfo='text', text=[f"Sell {s:.3f} @{p:,.2f}" for s, p in zip(sells['size_underlying'], sells['spot_price_at_trade'])]), row=1, col=1, secondary_y=False)
            else:
                logging.warning("Dark Dashboard: Hedge action data missing required columns for plotting markers.")
        else:
            logging.warning("Dark Dashboard: Hedge action data missing 'timestamp' column.")


    if is_dynamic_threshold_used and 'threshold_used' in plot_df.columns and plot_df['threshold_used'].notna().any():
        valid_threshold_data = plot_df.dropna(subset=['threshold_used'])
        if not valid_threshold_data.empty:
            fig.add_trace(go.Scatter(x=valid_threshold_data['timestamp'], y=valid_threshold_data['threshold_used'], name='Upper Threshold', line=dict(color='red', width=1, dash='dash'), connectgaps=False), row=1, col=1, secondary_y=False)
            fig.add_trace(go.Scatter(x=valid_threshold_data['timestamp'], y=-valid_threshold_data['threshold_used'], name='Lower Threshold', line=dict(color='red', width=1, dash='dash'), connectgaps=False), row=1, col=1, secondary_y=False)
    else:
        fig.add_hline(y=base_hedging_threshold, name='Upper Threshold', line=dict(color='red', width=1, dash='dash'), row=1, col=1)
        fig.add_hline(y=-base_hedging_threshold, name='Lower Threshold', line=dict(color='red', width=1, dash='dash'), row=1, col=1)
    fig.add_hline(y=0, line=dict(color='rgba(128,128,128,0.7)', width=1, dash='dash'), annotation_text="Neutral", annotation_position="bottom right", annotation_font_size=10, annotation_font_color='rgba(180,180,180,1)', row=1, col=1)

    if 'cumulative_trading_costs' in plottable_cols and plottable_cols['cumulative_trading_costs']:
        fig.add_trace(go.Scatter(x=plot_df['timestamp'], y=plot_df['cumulative_trading_costs'], name='Cumulative Trading Costs', line=dict(color='red', width=1.5, dash='dot')), row=2, col=1, secondary_y=True)
    
    if 'mm_option_book_value' in plottable_cols and plottable_cols['mm_option_book_value']:
        fig.add_trace(go.Scatter(x=plot_df['timestamp'], y=plot_df['mm_option_book_value'], name='MM Option Book Value', line=dict(color='purple', width=1.5)), row=3, col=1, secondary_y=False)
    if 'hedge_position_value' in plottable_cols and plottable_cols['hedge_position_value']:
        fig.add_trace(go.Scatter(x=plot_df['timestamp'], y=plot_df['hedge_position_value'], name='Hedge Position Value', line=dict(color='teal', width=1.5)), row=3, col=1, secondary_y=False)
    if 'total_portfolio_value_net_cost' in plottable_cols and plottable_cols['total_portfolio_value_net_cost']:
        fig.add_trace(go.Scatter(x=plot_df['timestamp'], y=plot_df['total_portfolio_value_net_cost'], name='Total Portfolio Value (Net Cost)', line=dict(color='darkorange', width=2)), row=3, col=1, secondary_y=True)


    # Layout update (copied from your previous code)
    fig.update_layout(
        title_text=f"MM Net Portfolio Delta & M2M ({asset_symbol}) | Spot: ${current_spot_price_for_title:,.2f}",
        title_x=0.5, 
        title_font_size=16,
        height=750, 
        plot_bgcolor='rgba(14, 17, 23, 1)',
        paper_bgcolor='rgba(14, 17, 23, 1)',
        font_color='rgb(220,220,220)',
        legend=dict(
            orientation='h', yanchor="bottom", y=-0.20, xanchor="center", x=0.5,
            bgcolor='rgba(40,40,40,0.85)', bordercolor='rgba(100,100,100,0.5)',
            font=dict(color='rgb(220,220,220)')
        ),
        hovermode='x unified',
        margin=dict(l=60, r=70, t=80, b=100)
    )
    for annotation in fig.layout.annotations:
        if annotation.text in ["Net Portfolio Delta & Spot Price", "Cumulative P&L and Trading Costs", "Portfolio M2M Components"]:
            annotation.font.color = 'rgb(220,220,220)'; annotation.font.size = 13; annotation.x = 0.01; annotation.xanchor = 'left'

    axis_style_primary = dict(gridcolor='rgba(80,80,80,0.5)', zerolinecolor='rgba(120,120,120,0.5)', linecolor='rgba(100,100,100,0.5)', tickfont=dict(color='rgb(180,180,180)'), title_font=dict(color='rgb(180,180,180)', size=11))
    axis_style_secondary = dict(showgrid=False, zeroline=False, linecolor='rgba(100,100,100,0.5)', tickfont=dict(color='rgb(180,180,180)'), title_font=dict(color='rgb(180,180,180)', size=11))
    
    effective_threshold_val = base_hedging_threshold
    if is_dynamic_threshold_used and 'threshold_used' in plot_df.columns and plot_df['threshold_used'].notna().any():
        valid_thresholds = plot_df.loc[plot_df['threshold_used'].notna(), 'threshold_used'].abs()
        if not valid_thresholds.empty:
            max_dyn_thresh = valid_thresholds.max()
            if pd.notna(max_dyn_thresh) and max_dyn_thresh > 0 :
                effective_threshold_val = max(effective_threshold_val, max_dyn_thresh)

    y_half_span_delta_view = max(0.4, effective_threshold_val * 2.0)
    delta_final_yaxis_range = [-y_half_span_delta_view, y_half_span_delta_view]
    fig.update_yaxes(title_text="Net Delta", range=delta_final_yaxis_range, row=1, col=1, secondary_y=False, **axis_style_primary, tickformat=".1f")
    
    spot_min_val = plot_df['spot_price'].min() if 'spot_price' in plot_df.columns and plot_df['spot_price'].notna().any() else np.nan
    spot_max_val = plot_df['spot_price'].max() if 'spot_price' in plot_df.columns and plot_df['spot_price'].notna().any() else np.nan
    spot_range_plot = None
    if pd.notna(spot_min_val) and pd.notna(spot_max_val):
        if spot_max_val > spot_min_val: spot_range_plot = [spot_min_val * 0.999, spot_max_val * 1.001]
        else: spot_range_plot = [spot_min_val * 0.99, spot_max_val * 1.01]
    fig.update_yaxes(title_text=f"Spot Price (USD)", range=spot_range_plot, row=1, col=1, secondary_y=True, **axis_style_secondary, tickformat=".3s" if (spot_max_val > 1000 if pd.notna(spot_max_val) else False) else ".2f")
    
    fig.update_yaxes(title_text="P&L ($)", row=2, col=1, secondary_y=False, **axis_style_primary, tickformat="$,.0f")
    fig.update_yaxes(title_text="Costs ($)", row=2, col=1, secondary_y=True, **axis_style_secondary, tickformat="$,.0f")
    fig.update_yaxes(title_text="Component Value ($)", row=3, col=1, secondary_y=False, **axis_style_primary, tickformat="$.2s")
    fig.update_yaxes(title_text="Total Portfolio Value ($)", row=3, col=1, secondary_y=True, **axis_style_secondary, tickformat="$.2s")
    fig.update_xaxes(title_text="Timestamp (UTC)", row=3, col=1, tickformat="%Y-%m-%d\n%H:%M", **axis_style_primary)
    for i in range(1, 3): fig.update_xaxes(row=i, col=1, showticklabels=False, gridcolor='rgba(80,80,80,0.5)', linecolor='rgba(100,100,100,0.5)')

    st.plotly_chart(fig, use_container_width=True)
# --- END: New Plotting Function (Dark Style) ---
def plot_matrix_hedge_thalex(portfolio_state_df, hedge_actions_df, symbol):
    # (Full function definition - THIS IS THE ONE CAUSING THE ERROR in the traceback)
    st.subheader(f"Matrix Delta Hedging Simulation ({symbol} - MM Short Book)")
    if portfolio_state_df.empty: 
        st.info("No data for Matrix Delta Hedging plot.")
        return
    
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True,
                        specs=[[{"secondary_y": False}], [{"secondary_y": True}], [{"secondary_y": True}]],
                        subplot_titles=("Net Portfolio Delta & Components", f"Hedge Position ({symbol}) & Spot Price", "Cumulative P&L and Costs"),
                        vertical_spacing=0.08) 

    # Plot 1: Net Portfolio Delta & Components
    if 'net_delta_final' in portfolio_state_df:
        fig.add_trace(go.Scatter(x=portfolio_state_df['timestamp'], y=portfolio_state_df['net_delta_final'], name='Net Portfolio Delta', line=dict(color='lightskyblue', width=2)), row=1, col=1)
    if 'mm_book_delta' in portfolio_state_df:
        fig.add_trace(go.Scatter(x=portfolio_state_df['timestamp'], y=portfolio_state_df['mm_book_delta'], name='MM Option Book Delta', line=dict(dash='dot', color='dodgerblue')), row=1, col=1)
    if 'current_n1' in portfolio_state_df: # This represents the delta contribution from the underlying hedge
        fig.add_trace(go.Scatter(x=portfolio_state_df['timestamp'], y=portfolio_state_df['current_n1'], name='Underlying Hedge (n1) Contribution', line=dict(dash='dash', color='lightcoral')), row=1, col=1)
    fig.add_hline(y=0, line_dash="solid", line_color="grey", row=1, col=1, annotation_text="Zero Delta")

    # Plot 2: Hedge Position (Underlying Qty) & Spot Price
    if 'current_n1' in portfolio_state_df: 
        fig.add_trace(go.Scatter(x=portfolio_state_df['timestamp'], y=portfolio_state_df['current_n1'], name='Underlying Hedge Qty (n1)', line=dict(color='lightcoral')), row=2, col=1, secondary_y=False)
    if 'spot_price' in portfolio_state_df:
        fig.add_trace(go.Scatter(x=portfolio_state_df['timestamp'], y=portfolio_state_df['spot_price'], name='Spot Price', line=dict(color='red')), row=2, col=1, secondary_y=True)

    # Plot 3: Cumulative P&L and Costs
    if 'cumulative_pnl' in portfolio_state_df:
        fig.add_trace(go.Scatter(x=portfolio_state_df['timestamp'], y=portfolio_state_df['cumulative_pnl'], name='Cumulative P&L', line=dict(color='limegreen')), row=3, col=1, secondary_y=False)
    if 'cumulative_trading_costs' in portfolio_state_df:
        fig.add_trace(go.Scatter(x=portfolio_state_df['timestamp'], y=portfolio_state_df['cumulative_trading_costs'], name='Cumulative Costs', line=dict(dash='dot', color='turquoise')), row=3, col=1, secondary_y=True)

    fig.update_layout(height=800, legend_title_text='Metrics', hovermode='x unified')
    fig.update_yaxes(title_text="Delta Units", row=1, col=1)
    fig.update_yaxes(title_text="Underlying Qty", row=2, col=1, secondary_y=False)
    fig.update_yaxes(title_text="Spot Price ($)", row=2, col=1, secondary_y=True, showgrid=False)
    fig.update_yaxes(title_text="P&L ($)", row=3, col=1, secondary_y=False)
    fig.update_yaxes(title_text="Costs ($)", row=3, col=1, secondary_y=True, showgrid=False)
    fig.update_xaxes(title_text="Timestamp (UTC)", row=3, col=1)

    st.plotly_chart(fig, use_container_width=True)
def display_mm_gamma_adjustment_analysis(dft_latest_snap, spot_price, snapshot_time_utc, risk_free_rate=0.0):
    st.subheader("MM Indicative Delta-Gamma Hedge Adjustment (Selected Expiry)")
    st.caption("Assumes Market Maker is short the entire displayed option book for this expiry. "
               "Shows theoretical adjustment using a near-ATM call from the same expiry to hedge gamma.")

    log_prefix = "MM_DG_Adjust:"

    required_cols = ['instrument_name', 'k', 'option_type', 'iv_close', 'open_interest', 'expiry_datetime_col']
    if dft_latest_snap.empty or not all(c in dft_latest_snap.columns for c in required_cols):
        st.warning(f"{log_prefix} Cannot perform analysis: Latest snapshot data missing required columns or empty.")
        logging.warning(f"{log_prefix} dft_latest_snap empty or missing columns.")
        return
    if pd.isna(spot_price) or spot_price <= 0:
        st.warning(f"{log_prefix} Invalid spot price: {spot_price}.")
        return

    df_book = dft_latest_snap.copy()
    df_book['open_interest'] = pd.to_numeric(df_book['open_interest'], errors='coerce').fillna(0)
    df_book = df_book[df_book['open_interest'] > 0] # Consider only options with OI

    if df_book.empty:
        st.info(f"{log_prefix} No options with open interest in the latest snapshot for this expiry.")
        return

    st.write("Calculating MM Book Greeks (assuming MM is short the book)...")
    # Calculate Greeks for each option in the book
    # MM is short, so their delta/gamma contributions are negative of the option's delta/gamma
    df_book['mm_delta_pos'] = -1 * df_book.apply(
        lambda r: compute_delta(r, spot_price, snapshot_time_utc, risk_free_rate), axis=1
    ) * df_book['open_interest']

    df_book['mm_gamma_pos'] = -1 * df_book.apply(
        lambda r: compute_gamma(r, spot_price, snapshot_time_utc, risk_free_rate), axis=1
    ) * df_book['open_interest']

    # Sum up to get net book greeks
    mm_net_delta_initial = df_book['mm_delta_pos'].sum(skipna=True)
    mm_net_gamma_initial = df_book['mm_gamma_pos'].sum(skipna=True)

    if pd.isna(mm_net_delta_initial) or pd.isna(mm_net_gamma_initial):
        st.error(f"{log_prefix} Failed to calculate initial MM book greeks. Check option data.")
        return

    st.metric("MM Initial Net Delta (Book)", f"{mm_net_delta_initial:,.2f}")
    st.metric("MM Initial Net Gamma (Book)", f"{mm_net_gamma_initial:,.4f}")

    # Select a gamma hedging instrument (e.g., nearest OTM or ATM call from the same expiry)
    gamma_hedger_selected = None
    all_calls_in_book = df_book[df_book['option_type'] == 'C'].copy()
    if not all_calls_in_book.empty:
        all_calls_in_book['moneyness_dist'] = abs(all_calls_in_book['k'] - spot_price)
        # Prefer OTM or ATM calls (strike >= spot)
        atm_ish_calls = all_calls_in_book[all_calls_in_book['k'] >= spot_price].sort_values('moneyness_dist')
        if not atm_ish_calls.empty:
            gamma_hedger_selected_name = atm_ish_calls['instrument_name'].iloc[0]
        else:
            # Fallback to closest call if no OTM/ATM calls
            atm_ish_calls = all_calls_in_book.sort_values('moneyness_dist')
            if not atm_ish_calls.empty:
                gamma_hedger_selected_name = atm_ish_calls['instrument_name'].iloc[0]
            else: gamma_hedger_selected_name = None # Should not happen if all_calls_in_book was not empty

        if gamma_hedger_selected_name:
            # Get the full row data for the selected hedger from the original df_book
            gamma_hedger_selected_row_data = df_book[df_book['instrument_name'] == gamma_hedger_selected_name].iloc[[0]] # Ensure it's a DataFrame slice
            if not gamma_hedger_selected_row_data.empty:
                 gamma_hedger_selected = gamma_hedger_selected_row_data.iloc[0].copy() # Get as Series

    if gamma_hedger_selected is None or gamma_hedger_selected.empty: # Check if Series is empty
        st.warning(f"{log_prefix} Could not select a suitable Call option from the book for gamma hedging.")
        return

    hedger_details_name = gamma_hedger_selected['instrument_name']
    st.info(f"Selected Gamma Hedging Instrument: {hedger_details_name}")

    # Calculate Greeks of the hedging instrument
    D_h = compute_delta(gamma_hedger_selected, spot_price, snapshot_time_utc, risk_free_rate)
    G_h = compute_gamma(gamma_hedger_selected, spot_price, snapshot_time_utc, risk_free_rate)

    if pd.isna(D_h) or pd.isna(G_h) or abs(G_h) < 1e-7: # Check if gamma is too small or NaN
        st.error(f"{log_prefix} Invalid greeks for selected gamma hedging instrument ({hedger_details_name}): Delta={D_h}, Gamma={G_h}")
        return

    # Calculate quantity of hedging instrument needed to neutralize gamma
    # N_h = -Gamma_portfolio / Gamma_hedger
    N_h = -mm_net_gamma_initial / G_h

    # Calculate delta impact of this gamma hedge
    delta_from_gamma_hedge = N_h * D_h

    # New net delta of the portfolio after the gamma hedge
    mm_net_delta_post_gamma_hedge = mm_net_delta_initial + delta_from_gamma_hedge

    # Calculate final underlying hedge needed to neutralize the remaining delta
    underlying_hedge_qty = -mm_net_delta_post_gamma_hedge

    st.markdown("#### Indicative Gamma Hedge Adjustment:")
    cols_gamma_hedge = st.columns(3)
    with cols_gamma_hedge[0]:
        st.metric("Gamma Hedger Delta (Dₕ)", f"{D_h:.4f}")
    with cols_gamma_hedge[1]:
        st.metric("Gamma Hedger Gamma (Gₕ)", f"{G_h:.6f}")
    with cols_gamma_hedge[2]:
        action_gh = "Buy" if N_h > 0 else "Sell" if N_h < 0 else "Hold"
        st.metric(f"Hedge Option Qty ({action_gh})", f"{abs(N_h):,.2f} units")

    st.metric("Delta Change from Gamma Hedge", f"{delta_from_gamma_hedge:,.2f}")

    st.markdown("---")
    st.markdown("#### Indicative Final Delta Hedge (Post-Gamma Adj.):")
    st.metric("MM Net Delta (After Gamma Hedge)", f"{mm_net_delta_post_gamma_hedge:,.2f}")

    action_underlying = "Buy" if underlying_hedge_qty > 0 else "Sell" if underlying_hedge_qty < 0 else "Hold"
    # Assuming st.session_state.selected_coin holds the current coin (e.g., "BTC")
    st.metric(f"Final Underlying Hedge ({action_underlying} Spot/Perp)", f"{abs(underlying_hedge_qty):,.2f} {st.session_state.selected_coin}")

    final_net_delta_book = mm_net_delta_post_gamma_hedge + underlying_hedge_qty
    st.success(f"**Resulting Book Net Delta (Post-All Adjustments):** {final_net_delta_book:,.4f} (should be ~0)")
    st.caption("This indicates the spot/perp hedge needed for the MM to become delta-neutral *after* also neutralizing gamma with the chosen option.")
    logging.info(f"{log_prefix} Displayed MM gamma adjustment analysis.")    
def main():
    st.set_page_config(layout="wide", page_title="Advanced Options Hedging & MM Dashboard")

    if 'selected_coin' not in st.session_state: st.session_state.selected_coin = "BTC"
    if 'snapshot_time' not in st.session_state: st.session_state.snapshot_time = dt.datetime.now(dt.timezone.utc)
    if 'risk_free_rate_input' not in st.session_state: st.session_state.risk_free_rate_input = 0.01 # Default RF rate
    # Initialize session state for premium spike data if not already present
    if 'max_spike_call' not in st.session_state: st.session_state.max_spike_call = 0.0
    if 'max_spike_put' not in st.session_state: st.session_state.max_spike_put = 0.0

    delta_df_for_dark_plot = pd.DataFrame()
    hedge_actions_for_dark_plot = pd.DataFrame()
    base_thresh_for_dark_plot = 0.2
    is_dyn_thresh_for_dark_plot = False

    st.title(f"{st.session_state.selected_coin} Options: Advanced Hedging & MM Perspective")
    if st.sidebar.button("Logout"): st.session_state.logged_in = False; st.rerun()

    st.sidebar.header("Configuration")
    coin_options = ["BTC", "ETH"]
    current_coin_idx = coin_options.index(st.session_state.selected_coin) if st.session_state.selected_coin in coin_options else 0
    selected_coin_widget = st.sidebar.selectbox("Cryptocurrency", coin_options, index=current_coin_idx, key="main_coin_select_adv_vFull2_final")
    if selected_coin_widget != st.session_state.selected_coin:
        st.session_state.selected_coin = selected_coin_widget; st.rerun()
    coin = st.session_state.selected_coin

    st.session_state.risk_free_rate_input = st.sidebar.number_input("Risk-Free Rate (Annualized)", value=st.session_state.risk_free_rate_input, min_value=0.0, max_value=0.2, step=0.001, format="%.3f", key="main_rf_rate_adv_vFull2_final")
    risk_free_rate = st.session_state.risk_free_rate_input
    st.session_state.snapshot_time = dt.datetime.now(dt.timezone.utc)

    # ... (sidebar config for coin, RF rate, lookback_days) ...
    coin = st.session_state.selected_coin # Make sure coin is defined


    pair_sim_lookback_days = st.sidebar.number_input("Hist. Lookback (days)", min_value=7, max_value=365, value=30, step=7, key="pair_sim_lookback_days_adv_vFull2_final")
    spot_merge_tolerance_minutes = st.sidebar.number_input("Spot Merge Tolerance (minutes)", min_value=1, max_value=240, value=15, step=1, key="spot_merge_tolerance_adv_vFull2_final")
    df_krak_5m = fetch_kraken_data(coin=coin, days=max(10, pair_sim_lookback_days + 2))
    
    # >>> EXPLICITLY DEFINE df_spot_hist HERE, BEFORE IT'S USED <<<
    df_spot_hist = df_krak_5m 
    # Now df_spot_hist exists

    spot_price = df_krak_5m["close"].iloc[-1] if not df_krak_5m.empty else np.nan
    all_instruments_list = fetch_instruments()
    if not all_instruments_list: st.error("Failed to fetch instruments list."); st.stop()
    
    current_snapshot_time = st.session_state.snapshot_time # Use a local variable
    valid_expiries = get_valid_expiration_options(current_snapshot_time, all_instruments_list, coin)
    if not valid_expiries: st.error(f"No valid expiries for {coin}."); st.stop()

    # --- New Logic to Find Expiry with Highest OI for Default ---
    default_exp_idx = 0 # Fallback default index
    if valid_expiries: # Proceed only if there are valid expiries
        expiry_oi_map = {} # To store total OI for each expiry date

        with st.spinner("Fetching OI for default expiry selection..."): # Give user feedback
            for expiry_dt_obj in valid_expiries:
                expiry_str_for_filter = expiry_dt_obj.strftime("%d%b%y").upper()
                # Get all instruments (calls and puts) for this specific expiry string and coin
                instruments_for_this_expiry = [
                    i["instrument_name"] for i in all_instruments_list 
                    if i.get("instrument_name","").startswith(f"{coin}-{expiry_str_for_filter}-")
                ]
                
                total_oi_for_expiry = 0
                # Fetch tickers for these instruments (this can be slow if many instruments per expiry)
                # Consider limiting the number of tickers fetched per expiry or fetching a subset
                # For a very large number of expiries/instruments, this part needs optimization.
                tickers_to_fetch_for_expiry = instruments_for_this_expiry[:50] # Limit to 50 per expiry for speed

                for instr_name in tickers_to_fetch_for_expiry:
                    ticker_info = fetch_ticker(instr_name) # Your existing cached function
                    if ticker_info and pd.notna(ticker_info.get('open_interest')):
                        total_oi_for_expiry += float(ticker_info.get('open_interest', 0))
                
                expiry_oi_map[expiry_dt_obj] = total_oi_for_expiry
                time.sleep(0.05) # Small sleep to avoid hitting API rate limits if fetch_ticker isn't fully rate-limited

        if expiry_oi_map: # If we successfully got OI for some expiries
            # Find the expiry_dt_obj with the maximum total OI
            best_expiry_by_oi = max(expiry_oi_map, key=expiry_oi_map.get)
            
            if best_expiry_by_oi in valid_expiries:
                try:
                    default_exp_idx = valid_expiries.index(best_expiry_by_oi)
                    logging.info(f"Default expiry set to {best_expiry_by_oi.strftime('%d%b%y')} with OI: {expiry_oi_map[best_expiry_by_oi]}")
                except ValueError:
                    logging.warning(f"Could not find best OI expiry {best_expiry_by_oi} in valid_expiries list. Using fallback default.")
                    # Fallback to your original logic if something goes wrong
                    if len(valid_expiries) > 1: default_exp_idx = min(1, len(valid_expiries)-1)
                    elif valid_expiries: default_exp_idx = 0

            else: # Fallback if best_expiry_by_oi somehow isn't in valid_expiries (shouldn't happen)
                logging.warning("Best OI expiry not in valid_expiries. Using fallback.")
                if len(valid_expiries) > 1: default_exp_idx = min(1, len(valid_expiries)-1)
                elif valid_expiries: default_exp_idx = 0
        else: # Fallback if no OI data could be fetched
            logging.warning("No OI data fetched for any expiry. Using fallback default expiry logic.")
            if len(valid_expiries) > 1: default_exp_idx = min(1, len(valid_expiries)-1)
            elif valid_expiries: default_exp_idx = 0
    # --- End of New Logic for Default Expiry ---

    selected_expiry = st.sidebar.selectbox(
        "Choose Expiry",
        valid_expiries,
        index=default_exp_idx, # Use the determined default_exp_idx
        format_func=lambda d: d.strftime("%d %b %Y"),
        key=f"main_expiry_select_adv_vFull2_final_{coin}_oi_default" # New unique key
    )
    e_str = selected_expiry.strftime("%d%b%y").upper() if selected_expiry else "N/A"
    all_calls_expiry = get_option_instruments(all_instruments_list, "C", e_str, coin)
    all_puts_expiry = get_option_instruments(all_instruments_list, "P", e_str, coin)
    all_instr_selected_expiry = sorted(all_calls_expiry + all_puts_expiry)
    
    # PASTE THE MOVED SIDEBAR CODE HERE, INDENTED:
    st.sidebar.markdown("---")
    st.sidebar.subheader("Pair Delta Hedge Sim (OTM)")
    sel_call_pair_default_idx = min(len(all_calls_expiry)-1, int(len(all_calls_expiry)*0.7)) if all_calls_expiry else 0
    sel_call_pair = st.sidebar.selectbox("OTM Call:", options=sorted(all_calls_expiry, key=lambda x: int(x.split('-')[2])), index=sel_call_pair_default_idx, key=f"main_pair_call_adv_vFull2_final_{e_str}_{coin}", disabled=not all_calls_expiry)
    sel_put_pair_default_idx = max(0, int(len(all_puts_expiry)*0.3)-1) if all_puts_expiry else 0
    sel_put_pair = st.sidebar.selectbox("OTM Put:", options=sorted(all_puts_expiry, key=lambda x: int(x.split('-')[2])), index=sel_put_pair_default_idx, key=f"main_pair_put_adv_vFull2_final_{e_str}_{coin}", disabled=not all_puts_expiry)

    df_krak_5m = fetch_kraken_data(coin=coin, days=max(10, pair_sim_lookback_days + 2))
    spot_price = df_krak_5m["close"].iloc[-1] if not df_krak_5m.empty else np.nan
    st.header(f"Analysis: {coin} | Expiry: {e_str} | Spot: ${spot_price:,.2f}" if pd.notna(spot_price) else f"Analysis: {coin} | Expiry: {e_str} | Spot: N/A")
    st.markdown(f"*Snapshot: {st.session_state.snapshot_time.strftime('%Y-%m-%d %H:%M:%S UTC')} | RF Rate: {risk_free_rate:.3%}*")

    if not all_instr_selected_expiry: st.error(f"No options for {e_str}."); st.stop()
    dft_raw = fetch_data(tuple(all_instr_selected_expiry), historical_lookback_days=pair_sim_lookback_days)
    ticker_data = {instr: fetch_ticker(instr) for instr in all_instr_selected_expiry}
    valid_tickers = {k for k,v in ticker_data.items() if v and isinstance(v.get('iv'), (int, float)) and v.get('iv',0) > 1e-4 and pd.notna(v.get('open_interest'))}
    dft = dft_raw[dft_raw['instrument_name'].isin(valid_tickers)].copy() if not dft_raw.empty else pd.DataFrame()
    if not dft.empty: dft['open_interest'] = dft['instrument_name'].map(lambda x: ticker_data.get(x,{}).get('open_interest',0.0)); dft['iv_close'] = pd.to_numeric(dft['iv_close'], errors='coerce')

    dft_with_hist_greeks = pd.DataFrame()
    if not dft.empty and not df_krak_5m.empty:
        # Ensure 'date_time' is datetime for merging
        if not pd.api.types.is_datetime64_any_dtype(dft['date_time']):
            dft['date_time'] = pd.to_datetime(dft['date_time'])
        if not pd.api.types.is_datetime64_any_dtype(df_krak_5m['date_time']):
            df_krak_5m['date_time'] = pd.to_datetime(df_krak_5m['date_time'])

        merged_hist = pd.merge_asof(
            dft.sort_values('date_time'), 
            df_krak_5m[['date_time','close']].rename(columns={'close':'spot_hist'}), 
            on='date_time', 
            direction='nearest', 
            tolerance=pd.Timedelta(minutes=spot_merge_tolerance_minutes)
        ).dropna(subset=['spot_hist'])
        
        if not merged_hist.empty:
            with st.spinner("Calculating Greeks (Delta, Gamma, Vega, Theta, IV) on historical data..."):
                temp_merged_hist = merged_hist.copy()
                
                # Ensure 'iv_close' column exists and is numeric.
                # 'iv_close' is crucial for Vega and other calculations.
                # It's used by compute_delta, compute_gamma, compute_vega, compute_theta (implicitly if they use T dependent on sigma)
                if 'iv_close' not in temp_merged_hist.columns:
                    if 'iv' in temp_merged_hist.columns: # Check for common alternative name
                        temp_merged_hist.rename(columns={'iv': 'iv_close'}, inplace=True)
                    else: # If no IV column found, create it as NaN and log a warning
                        logging.warning("Historical data missing 'iv_close' or 'iv'. Greeks requiring IV will be NaN.")
                        temp_merged_hist['iv_close'] = np.nan
                temp_merged_hist['iv_close'] = pd.to_numeric(temp_merged_hist['iv_close'], errors='coerce')


                # Calculate all necessary Greeks historically using r['spot_hist']
                temp_merged_hist['delta'] = temp_merged_hist.apply(
                    lambda r: compute_delta(r, r['spot_hist'], r['date_time'], risk_free_rate), axis=1
                )
                temp_merged_hist['gamma'] = temp_merged_hist.apply(
                    lambda r: compute_gamma(r, r['spot_hist'], r['date_time'], risk_free_rate), axis=1
                )
                temp_merged_hist['vega'] = temp_merged_hist.apply(
                    lambda r: compute_vega(r, r['spot_hist'], r['date_time'], risk_free_rate), axis=1
                )
                
                # Placeholder for compute_theta - YOU NEED TO DEFINE compute_theta FUNCTION
                # It will be similar to other Greek functions.
                # For now, if you don't have it, we'll create a placeholder column.
                if 'compute_theta' in globals() and callable(globals()['compute_theta']):
                    temp_merged_hist['theta'] = temp_merged_hist.apply(
                        lambda r: compute_theta(r, r['spot_hist'], r['date_time'], risk_free_rate), axis=1
                    )
                else:
                    logging.warning("Function 'compute_theta' not found. Creating placeholder 'theta' column with dummy values for historical data. Flow residual will be less accurate.")
                    # Example: A very rough theta estimate (e.g., option price / (days_to_expiry * 2) ) - this is highly simplified!
                    # Or just a small negative number. For proper calculation, you need the BS theta formula.
                    # For now, using a small negative value if TTM is positive, else 0.
                    temp_merged_hist['theta_placeholder_days_to_expiry'] = (pd.to_datetime(temp_merged_hist['expiry_datetime_col']) - pd.to_datetime(temp_merged_hist['date_time'])).dt.total_seconds() / (24*3600)
                    temp_merged_hist['theta'] = np.where(temp_merged_hist['theta_placeholder_days_to_expiry'] > 0, -0.005 * temp_merged_hist['mark_price_close'] / temp_merged_hist['theta_placeholder_days_to_expiry'], 0)
                    temp_merged_hist['theta'] = temp_merged_hist['theta'].fillna(0) # fill any NaNs from division by zero
                    temp_merged_hist.drop(columns=['theta_placeholder_days_to_expiry'], inplace=True)


                # Define which columns are essential for dft_with_hist_greeks to be useful later
                # If any of these are all NaN after calculation, it might indicate issues with input data (e.g., missing iv_close)
                essential_greeks = ['delta', 'gamma', 'vega', 'theta', 'iv_close']
                dft_with_hist_greeks = temp_merged_hist.dropna(subset=['delta', 'gamma']) # Keep rows if at least delta/gamma are valid
                                                                                          # Other greeks might be NaN if inputs were missing
                
                for greek in essential_greeks:
                    if greek not in dft_with_hist_greeks.columns:
                        logging.warning(f"'{greek}' column is missing from dft_with_hist_greeks after calculations.")
                    elif dft_with_hist_greeks[greek].isnull().all():
                        logging.warning(f"'{greek}' column in dft_with_hist_greeks is entirely NaN. Check input data (e.g. 'iv_close' for vega/theta).")

    else:
        if dft.empty:
            logging.info("dft is empty, cannot create dft_with_hist_greeks.")
        if df_krak_5m.empty:
            logging.info("df_krak_5m is empty, cannot create dft_with_hist_greeks.")
    
    # dft_latest creation (this part seems fine for its purpose)
    dft_latest = pd.DataFrame()
    if not dft.empty and pd.notna(spot_price):
        # Ensure 'date_time' is datetime for idxmax
        if not pd.api.types.is_datetime64_any_dtype(dft['date_time']):
            dft['date_time'] = pd.to_datetime(dft['date_time'])

        dft_latest_idx = dft.groupby('instrument_name')['date_time'].idxmax()
        dft_latest = dft.loc[dft_latest_idx].copy()
        
        if not dft_latest.empty:
            # Ensure 'iv_close' is present and numeric for dft_latest as well
            if 'iv_close' not in dft_latest.columns and 'iv' in dft_latest.columns:
                dft_latest.rename(columns={'iv': 'iv_close'}, inplace=True)
            elif 'iv_close' not in dft_latest.columns:
                dft_latest['iv_close'] = np.nan
            dft_latest['iv_close'] = pd.to_numeric(dft_latest['iv_close'], errors='coerce')

            # Calculate Greeks for the latest snapshot using current spot_price
            dft_latest['delta'] = dft_latest.apply(lambda r: compute_delta(r, spot_price, st.session_state.snapshot_time, risk_free_rate), axis=1)
            dft_latest['gamma'] = dft_latest.apply(lambda r: compute_gamma(r, spot_price, st.session_state.snapshot_time, risk_free_rate), axis=1)
            dft_latest['vega'] = dft_latest.apply(lambda r: compute_vega(r, spot_price, st.session_state.snapshot_time, risk_free_rate), axis=1)
            dft_latest['charm'] = dft_latest.apply(lambda r: compute_charm(r, spot_price, st.session_state.snapshot_time, risk_free_rate), axis=1)
            dft_latest['vanna'] = dft_latest.apply(lambda r: compute_vanna(r, spot_price, st.session_state.snapshot_time, risk_free_rate), axis=1)
            
            # GEX requires 'gamma' and 'open_interest'. 'open_interest' is added to 'dft' earlier.
            if 'open_interest' not in dft_latest.columns and 'open_interest' in dft.columns:
                # If dft_latest was a subset, map OI again or ensure it was carried over
                oi_map = dft.set_index('instrument_name')['open_interest']
                dft_latest['open_interest'] = dft_latest['instrument_name'].map(oi_map)

            dft_latest['gex'] = dft_latest.apply(lambda r: compute_gex(r, spot_price, r.get('open_interest', np.nan)), axis=1)
            
            dft_latest = dft_latest.dropna(subset=['delta','gamma','vega']) # Base set of greeks for dft_latest to be useful

    def safe_plot_exec(plot_func, *args, **kwargs):
        try: plot_func(*args, **kwargs)
        except Exception as e: st.error(f"Plot error in {plot_func.__name__}: {e}"); logging.error(f"Plot error in {plot_func.__name__}", exc_info=True)

    if not dft_latest.empty:
        ticker_list_latest_snap = build_ticker_list(dft_latest, ticker_data)
        if ticker_list_latest_snap:
            safe_plot_exec(plot_open_interest_delta, ticker_list_latest_snap, spot_price)
            safe_plot_exec(plot_delta_balance, ticker_list_latest_snap, spot_price)
    st.markdown("---"); st.header(f"ITM Gamma Exposure Analysis (Expiry: {e_str})")
    if not dft_with_hist_greeks.empty and not df_krak_5m.empty and pd.notna(spot_price) and selected_expiry:
        plot_data_for_gex_adv = compute_and_plot_itm_gex_ratio(dft=dft_with_hist_greeks, df_krak_5m=df_krak_5m, spot_price_latest=spot_price, selected_expiry_obj=selected_expiry)
    else: st.warning("Data insufficient for ITM GEX Analysis.")
    st.markdown("---"); st.header("Standard Delta Hedging Simulations")
    show_std_dh_sims = st.sidebar.checkbox("Show Standard Delta Hedging Simulations", True, key="adv_show_std_dh_sims_vFull2_final")
    if show_std_dh_sims:
        if not dft_with_hist_greeks.empty and not df_krak_5m.empty and pd.notna(spot_price):
            tc_bps_val_sidebar = st.sidebar.number_input("Transaction Cost (bps) for Sims", 0, 10, TRANSACTION_COST_BPS, 1, key="adv_tc_bps_val_sidebar_vFull2_final")
            use_dyn_thresh_sidebar = st.sidebar.checkbox("Use Dynamic Threshold for Sims", True, key="adv_dh_dyn_thr_val_sidebar_vFull2_final")
            
            hedge_instance_std = HedgeThalex(dft_with_hist_greeks, df_krak_5m, coin, use_dynamic_threshold=use_dyn_thresh_sidebar, transaction_cost_bps=tc_bps_val_sidebar)
            delta_df_std, hedge_actions_std = hedge_instance_std.run_loop(days=min(7, pair_sim_lookback_days))
            
            delta_df_for_dark_plot = delta_df_std.copy() 
            hedge_actions_for_dark_plot = hedge_actions_std.copy() 
            base_thresh_for_dark_plot = hedge_instance_std.base_threshold 
            is_dyn_thresh_for_dark_plot = hedge_instance_std.use_dynamic_threshold 

            if not delta_df_std.empty : 
                plot_delta_hedging_thalex(delta_df_std, hedge_actions_std, hedge_instance_std.base_threshold, use_dyn_thresh_sidebar, coin, spot_price, df_krak_5m)

            matrix_instance_std = MatrixHedgeThalex(dft_with_hist_greeks, df_krak_5m, coin, transaction_cost_bps=tc_bps_val_sidebar)
            state_df_mat_std, actions_df_mat_std = matrix_instance_std.run_loop(days=min(7, pair_sim_lookback_days))
            if not state_df_mat_std.empty: plot_matrix_hedge_thalex(state_df_mat_std, actions_df_mat_std, coin)
            
    st.markdown("---")
    if st.sidebar.checkbox("Show MM D-G Hedge Sim Plot", value=True, key="show_mm_dg_sim_main_plot_vFull2_final"):
        st.header("MM Delta-Gamma Hedging Simulation (Historical)")
        if not dft_with_hist_greeks.empty and not df_krak_5m.empty and selected_expiry and not dft_latest.empty:
            gamma_hedger_candidate_df = dft_latest[(dft_latest['option_type'] == 'C') & (dft_latest['k'] >= spot_price)].sort_values('k')
            if gamma_hedger_candidate_df.empty and not dft_latest[dft_latest['option_type'] == 'C'].empty : 
                gamma_hedger_candidate_df = dft_latest[dft_latest['option_type'] == 'C'].loc[[abs(dft_latest[dft_latest['option_type'] == 'C']['k'] - spot_price).idxmin()]]
            
            if not gamma_hedger_candidate_df.empty:
                gamma_hedger_row_sim = gamma_hedger_candidate_df.iloc[0]
                gamma_hedger_details_sim = {
                    'name': gamma_hedger_row_sim['instrument_name'], 
                    'k': gamma_hedger_row_sim['k'], 
                    'option_type': gamma_hedger_row_sim['option_type'], 
                    'expiry_datetime_col': gamma_hedger_row_sim['expiry_datetime_col']
                }
                try:
                    mm_dg_sim_instance = MatrixDeltaGammaHedgeSimple(
                        df_portfolio_options=dft_with_hist_greeks, 
                        spot_df=df_krak_5m, 
                        symbol=coin, 
                        risk_free_rate=risk_free_rate, 
                        gamma_hedge_instrument_details=gamma_hedger_details_sim
                    )
                    with st.spinner("Running MM Delta-Gamma Hedge Simulation..."): 
                        mm_dg_portfolio_state_df_sim, mm_dg_hedge_actions_df_sim = mm_dg_sim_instance.run_loop(days=min(5, pair_sim_lookback_days))
                    
                    if not mm_dg_portfolio_state_df_sim.empty: 
                        plot_mm_delta_gamma_hedge( # Using your provided plotting function
                            mm_dg_portfolio_state_df_sim, 
                            mm_dg_hedge_actions_df_sim, 
                            coin
                        )
                    else: st.info("MM D-G Sim: Simulation produced no data.")
                except ValueError as ve: 
                    st.error(f"MM D-G Sim Initialization Error: {ve}", icon="⚠️")
                    logging.error(f"MM D-G Sim Init Error: {ve}", exc_info=True)
                except Exception as e_mm_sim: 
                    st.error(f"MM D-G Sim Runtime Error: {e_mm_sim}", icon="⚠️")
                    logging.error(f"MM D-G Sim Runtime Error: {e_mm_sim}", exc_info=True)
            else: st.warning("MM D-G Sim: Could not find suitable Call option from latest snapshot to use as gamma hedger.")
        else: st.warning(f"MM D-G Sim: Cannot run simulation. Data missing (dft_with_hist_greeks, df_krak_5m, selected_expiry, or dft_latest).")
        

    st.markdown("---"); st.header("Delta Hedging M2M Dashboard (Dark Theme)")
    if st.sidebar.checkbox("Show Delta Hedging M2M Dashboard (Dark Style)", True, key="adv_show_dh_m2m_dark_dashboard_main_vFull3_final"):
        if not delta_df_for_dark_plot.empty and pd.notna(spot_price) and \
           base_thresh_for_dark_plot is not None and is_dyn_thresh_for_dark_plot is not None:
            plot_hedging_summary_dashboard_dark_style(
                portfolio_history_df=delta_df_for_dark_plot,
                hedge_actions_df=hedge_actions_for_dark_plot,
                base_hedging_threshold=base_thresh_for_dark_plot,
                is_dynamic_threshold_used=is_dyn_thresh_for_dark_plot,
                asset_symbol=coin,
                current_spot_price_for_title=spot_price
            )
        else:
            st.info("Dark Dashboard: Data from 'Standard Delta Hedging Simulations' is not available or incomplete. Ensure standard simulation runs first.")
    
# --- Section 4: Intraday Premium Spikes Analysis ---


    st.markdown("---"); st.header("Market Maker Perspective")
    if not dft_latest.empty:
        st.subheader("Net Greek Exposures (Latest Snapshot - MM Short Book)")
        cols_greeks_adv = st.columns(5)
        net_d_mm = -(dft_latest['delta'] * dft_latest.get('open_interest', pd.Series(0, index=dft_latest.index))).sum()
        cols_greeks_adv[0].metric("Net Delta", f"{net_d_mm:,.2f}" if pd.notna(net_d_mm) else "N/A")
        net_g_mm = -(dft_latest['gamma'] * dft_latest.get('open_interest', pd.Series(0, index=dft_latest.index))).sum()
        cols_greeks_adv[1].metric("Net Gamma", f"{net_g_mm:,.4f}" if pd.notna(net_g_mm) else "N/A")
        net_v_mm = -(dft_latest['vega'] * dft_latest.get('open_interest', pd.Series(0, index=dft_latest.index))).sum()
        cols_greeks_adv[2].metric("Net Vega", f"{net_v_mm:,.0f}" if pd.notna(net_v_mm) else "N/A")
        net_va_mm = -(dft_latest.get('vanna', pd.Series(0, index=dft_latest.index)) * dft_latest.get('open_interest', pd.Series(0, index=dft_latest.index))).sum()
        cols_greeks_adv[3].metric("Net Vanna", f"{net_va_mm:,.0f}" if pd.notna(net_va_mm) else "N/A")
        net_ch_mm = -(dft_latest.get('charm', pd.Series(0, index=dft_latest.index)) * dft_latest.get('open_interest', pd.Series(0, index=dft_latest.index))).sum()
        cols_greeks_adv[4].metric("Net Charm", f"{net_ch_mm:,.2f}" if pd.notna(net_ch_mm) else "N/A")
        display_mm_gamma_adjustment_analysis(dft_latest, spot_price, st.session_state.snapshot_time, risk_free_rate)
    else: st.warning("Latest snapshot data (dft_latest) is empty for MM Perspective.")
    # Inside main() function, ensure this block is correctly indented
    # relative to the rest of your main() function's code.
    # It should come after dft_with_hist_greeks, df_spot_hist, spot_price, 
    # and dft_latest are defined and populated.

    st.markdown("---")
    st.header("Intraday Option Flow Indicators (Last 500 Mins)")

    # 0. Prepare recent data
    if not dft_with_hist_greeks.empty:
        # Ensure 'date_time' is datetime before comparison
        if not pd.api.types.is_datetime64_any_dtype(dft_with_hist_greeks['date_time']):
            dft_with_hist_greeks['date_time'] = pd.to_datetime(dft_with_hist_greeks['date_time'])

        current_time = dft_with_hist_greeks['date_time'].max()
        
        df_recent_options = dft_with_hist_greeks[
            dft_with_hist_greeks['date_time'] > (current_time - pd.Timedelta(minutes=500))
        ].copy()
        
        # Simulate 'pct_change_N_min' for demo if not present
        # In a real system, this would involve comparing current prices to prices N minutes ago.
        if 'pct_change_N_min' not in df_recent_options.columns and not df_recent_options.empty:
            if 'mark_price_close' in df_recent_options.columns and 'instrument_name' in df_recent_options.columns:
                df_recent_options = df_recent_options.sort_values(['instrument_name', 'date_time'])
                # Calculate pct_change relative to the first price in this 30-min window for each instrument
                df_recent_options['start_price_window'] = df_recent_options.groupby('instrument_name')['mark_price_close'].transform('first')
                
                # Avoid division by zero or NaN if start_price_window is 0 or NaN
                df_recent_options['pct_change_N_min'] = np.where(
                    (df_recent_options['start_price_window'].notna()) & (df_recent_options['start_price_window'] != 0),
                    ((df_recent_options['mark_price_close'] - df_recent_options['start_price_window']) / df_recent_options['start_price_window']) * 100,
                    0 # Default to 0 if start price is invalid
                )
                df_recent_options['pct_change_N_min'] = df_recent_options['pct_change_N_min'].fillna(0)
            else:
                df_recent_options['pct_change_N_min'] = 0.0 # Default if necessary columns are missing
                logging.warning("Flow Indicators: Could not calculate 'pct_change_N_min' due to missing 'mark_price_close' or 'instrument_name'.")


        # 1. Aggregated Spike Activity
        if not df_recent_options.empty and pd.notna(spot_price):
            # Ensure necessary columns for calculate_aggregated_spike_activity are present
            # 'option_type', 'k' are needed for OTM/ATM classification
            if 'option_type' in df_recent_options.columns and 'k' in df_recent_options.columns:
                spike_activity_results = calculate_aggregated_spike_activity(
                    df_recent_options, 
                    spot_price,
                    spike_threshold_pct=1.0, 
                    time_window_minutes=30 
                )
                st.text(spike_activity_results['summary_string'])
                col1, col2, col3 = st.columns(3)
                col1.metric("Total Spikes (1%)", spike_activity_results['total_spikes'])
                col2.metric("Call Spike Ratio", f"{spike_activity_results['call_spike_ratio']:.0%}")
                col3.metric("OTM Call Spikes", str(spike_activity_results['otm_call_spikes']))
            else:
                st.warning("Flow Indicators: Missing 'option_type' or 'k' in recent options data for full spike activity analysis.")
        elif df_recent_options.empty:
             st.info("No option data within the last 30 minutes to calculate spike activity.")
        elif pd.isna(spot_price):
             st.warning("Spot price is N/A, cannot fully calculate spike activity (moneyness).")

    else:
        st.info("Historical option data (dft_with_hist_greeks) is empty. Cannot prepare recent data for flow indicators.")

    # 2. Option Beta and Flow Residual (Example for a few selected strikes)
    st.markdown("---")
    st.subheader("Option Beta & Flow Residuals (Selected Strikes - Historical Window)")
    if not dft_with_hist_greeks.empty and not df_spot_hist.empty: # df_spot_hist should be alias for df_krak_5m
        example_instruments = []
        if not dft_latest.empty and pd.notna(spot_price) and 'option_type' in dft_latest.columns and 'k' in dft_latest.columns:
            atm_call_candidates = dft_latest[dft_latest['option_type']=='C']
            if not atm_call_candidates.empty:
                atm_call = atm_call_candidates.iloc[(atm_call_candidates['k'] - spot_price).abs().argsort()[:1]]
                if not atm_call.empty: example_instruments.append(atm_call['instrument_name'].iloc[0])

            atm_put_candidates = dft_latest[dft_latest['option_type']=='P']
            if not atm_put_candidates.empty:
                atm_put = atm_put_candidates.iloc[(atm_put_candidates['k'] - spot_price).abs().argsort()[:1]]
                if not atm_put.empty: example_instruments.append(atm_put['instrument_name'].iloc[0])

            otm_call_candidates = dft_latest[(dft_latest['option_type']=='C') & (dft_latest['k'] > spot_price * 1.05)]
            if not otm_call_candidates.empty: 
                example_instruments.append(otm_call_candidates.sort_values('k')['instrument_name'].iloc[0])
        
        if not example_instruments and 'instrument_name' in dft_with_hist_greeks.columns:
            unique_instruments = dft_with_hist_greeks['instrument_name'].unique()
            if len(unique_instruments) > 0:
                example_instruments = list(unique_instruments[:min(3, len(unique_instruments))]) # Take up to 3
        
        if not example_instruments:
            st.info("Could not select example instruments for Beta/Residual analysis.")

        for instr_name in example_instruments:
            st.markdown(f"--- \n#### Analysis for: `{instr_name}`")
            df_instr_hist_full = dft_with_hist_greeks[dft_with_hist_greeks['instrument_name'] == instr_name].copy()
            
            if df_instr_hist_full.empty or len(df_instr_hist_full) < 20: # Need enough data
                st.caption(f"Not enough historical data points for {instr_name} for detailed analysis.")
                continue

            # Ensure 'date_time' is datetime for merging
            df_instr_hist_full['date_time'] = pd.to_datetime(df_instr_hist_full['date_time'])
            df_spot_hist['date_time'] = pd.to_datetime(df_spot_hist['date_time']) # df_spot_hist is alias for df_krak_5m

            # Data for Beta: Needs option price and spot price aligned
            df_beta_data = pd.merge_asof(
                df_instr_hist_full[['date_time', 'mark_price_close', 'delta']].sort_values('date_time'),
                df_spot_hist[['date_time', 'close']].sort_values('date_time'),
                on='date_time', direction='nearest', tolerance=pd.Timedelta(minutes=10)
            ).dropna(subset=['mark_price_close', 'close', 'delta'])

            if len(df_beta_data) > 12 : # Need more than window size for beta
                beta_ts = calculate_option_beta(
                    df_beta_data, # Pass the merged dataframe for option price and delta
                    df_beta_data, # Pass it again for spot price (it has 'close' column)
                    rolling_window=12 # e.g., 1 hour for 5-min data
                )
                if not beta_ts.empty and beta_ts.notna().any():
                    latest_beta = beta_ts.iloc[-1]
                    latest_delta = df_beta_data['delta'].iloc[-1]
                    beta_diff_delta = latest_beta - latest_delta
                    
                    cols_beta = st.columns(2)
                    cols_beta[0].metric(f"Latest Beta (1hr roll)", f"{latest_beta:.2f}")
                    cols_beta[1].metric(f"Theoretical Delta", f"{latest_delta:.2f}")

                    if abs(beta_diff_delta) > (abs(latest_delta) * 0.5) and abs(latest_delta) > 0.05 : # Significant if >50% of delta's value (and delta isn't tiny)
                        pressure_type = "Buying" if beta_diff_delta > 0 else "Selling"
                        cols_beta[0].warning(f"Beta deviates significantly! Suggests {pressure_type} pressure or IV change.")
                        cols_beta[1].info(f"Beta - Delta: {beta_diff_delta:.2f}")
                else:
                    st.caption(f"Could not calculate Beta for {instr_name}.")
            else:
                st.caption(f"Not enough aligned data points for Beta calculation for {instr_name}.")

            # Data for Flow Residual: Needs all greeks, IV, and spot_hist on the instrument df
            required_cols_residual = ['date_time', 'mark_price_close', 'delta', 'gamma', 'theta', 'vega', 'iv_close']
            df_flow_input = pd.merge_asof(
                df_instr_hist_full[required_cols_residual].sort_values('date_time'),
                df_spot_hist[['date_time', 'close']].rename(columns={'close':'spot_hist'}).sort_values('date_time'),
                on='date_time', direction='nearest', tolerance=pd.Timedelta(minutes=10)
            ).dropna(subset=['spot_hist'] + required_cols_residual) # Drop if any essential is NaN after merge

            if len(df_flow_input) > 20:
                flow_residual_full_greeks_ts, spot_adjusted_flow_ts = calculate_flow_residual(df_flow_input)
                
                if spot_adjusted_flow_ts.notna().any():
                    cumulative_spot_adjusted_flow = spot_adjusted_flow_ts.cumsum()
                    latest_spot_adj_flow = spot_adjusted_flow_ts.iloc[-1]
                    
                    fig_spot_adj_flow = go.Figure()
                    fig_spot_adj_flow.add_trace(go.Scatter(
                        x=df_flow_input['date_time'].iloc[1:], # as diff() makes first NaN
                        y=cumulative_spot_adjusted_flow.iloc[1:],
                        mode='lines', name='Cumulative Spot-Adjusted Flow'
                    ))
                    fig_spot_adj_flow.update_layout(
                        title=f"Cumulative Spot-Adjusted Flow (Actual PremΔ - Delta-Predicted PremΔ)", 
                        height=250, margin=dict(t=40,b=10,l=10,r=10), 
                        template="plotly_dark" if st.get_option("theme.base") == "dark" else "plotly_white"
                    )
                    st.plotly_chart(fig_spot_adj_flow, use_container_width=True)
                    
                    pressure_interpretation = "Neutral"
                    if pd.notna(latest_spot_adj_flow):
                        if latest_spot_adj_flow > 0.01 * df_flow_input['mark_price_close'].iloc[-1] : # Example: residual > 1% of price
                            pressure_interpretation = "Recent Buying Pressure Indicated"
                        elif latest_spot_adj_flow < -0.01 * df_flow_input['mark_price_close'].iloc[-1] :
                            pressure_interpretation = "Recent Selling Pressure Indicated"
                    st.caption(f"Latest Spot-Adjusted Flow: {latest_spot_adj_flow:.4f}. Interpretation: {pressure_interpretation}")

                else:
                    st.caption(f"Spot-Adjusted Flow could not be calculated (all NaN) for {instr_name}.")
                
                # Optionally plot full greeks residual if useful
                # if flow_residual_full_greeks_ts.notna().any():
                # ... similar plotting logic for flow_residual_full_greeks_ts ...
            else:
                st.caption(f"Not enough data or missing greeks after merge for Flow Residual calculation for {instr_name}.")
    else:
        st.info("Historical option data (dft_with_hist_greeks) or spot data (df_spot_hist) is missing for detailed flow analysis.")
# Inside main(), after dft_with_hist_greeks and df_krak_5m (aliased as df_spot_hist) are ready:

    st.markdown("---")
    st.header("Aggregated Intraday Premium Activity")

# Sidebar controls for the new plot
    agg_method = st.sidebar.selectbox("Premium Aggregation Method", ['mean', 'sum'], index=0, key="agg_prem_method")
    rolling_window_agg = st.sidebar.slider("Rolling Window for StdDev (periods)", 5, 60, 20, 5, key="rolling_window_agg_prem")
    std_dev_agg = st.sidebar.number_input("StdDev Threshold for Spikes", 1.0, 5.0, 2.0, 0.1, key="std_dev_agg_prem")

    if not dft_with_hist_greeks.empty and not df_spot_hist.empty: # df_spot_hist is df_krak_5m
        safe_plot_exec(
            plot_aggregated_intraday_premium_activity,
            df_options_hist=dft_with_hist_greeks,
            df_spot_hist=df_spot_hist, # Pass your Kraken data
            coin_symbol=coin,
            selected_expiry_str=e_str,
            rolling_window_for_norm=rolling_window_agg,
            std_dev_threshold=std_dev_agg,
            aggregation_method=agg_method
        )
    else:
        st.warning("Data insufficient for Aggregated Intraday Premium Activity plot.")
    st.markdown("---")
    st.header(f"Intraday Premium Spikes Analysis (Expiry: {e_str})")
# Initialize session state keys more comprehensively
    if 'max_spike_call_pct' not in st.session_state: st.session_state.max_spike_call_pct = 0.0
    if 'max_spike_call_date' not in st.session_state: st.session_state.max_spike_call_date = None
    if 'max_spike_put_pct' not in st.session_state: st.session_state.max_spike_put_pct = 0.0
    if 'max_spike_put_date' not in st.session_state: st.session_state.max_spike_put_date = None

    if not dft_with_hist_greeks.empty and not df_krak_5m.empty and pd.notna(spot_price) and e_str:
        safe_plot_exec(
            plot_intraday_premium_spikes, # Your modified version that sets session_state with dates
            df_options_hist=dft_with_hist_greeks,
            df_spot_hist=df_krak_5m,
            coin_symbol=coin,
            spot_price_latest=spot_price,
            selected_expiry_str=e_str
        )
    else:
        st.warning("Premium Spikes Analysis: Data insufficient for Intraday Premium Spikes.")
        logging.warning(f"main: Skipping Premium Spikes: dft_with_hist_greeks empty? {dft_with_hist_greeks.empty}, df_krak_5m empty? {df_krak_5m.empty}, spot_price NaN? {pd.isna(spot_price)}, no expiry? {not e_str}")

    st.markdown("---"); st.header("Raw Data Tables (Debug)")
    with st.expander("dft_raw (Initial Fetch - Head)"): st.dataframe(dft_raw.head(20))
    with st.expander("dft (After Current Ticker Filter - Head)"): st.dataframe(dft.head(20))
    with st.expander("dft_with_hist_greeks (For Sims - Head)"): st.dataframe(dft_with_hist_greeks.head(20))

    gc.collect()
    logging.info(f"--- ADVANCED Dashboard rendering complete for {coin} {e_str} ---")
if __name__ == "__main__":
    main()    
