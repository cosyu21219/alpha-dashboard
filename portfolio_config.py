"""Default configuration for the HKD 1.5M Core-Satellite US Stock & ETF Dashboard."""

DEFAULT_CAPITAL_HKD = 1_500_000.0
DEFAULT_HKD_PER_USD = 7.80
BENCHMARK_TICKER = "SPY"
RISK_FREE_RATE_ANNUAL = 0.045  # ~4.5% US T-Bill proxy

# Default Core-Satellite allocation (weights must sum to 1.0)
DEFAULT_HOLDINGS = [
    # Core (55%): Broad US Market + Factor Tilts
    {"ticker": "VOO", "sleeve": "Core", "target_weight": 0.35, "name": "Vanguard S&P 500 ETF"},
    {"ticker": "QQQ", "sleeve": "Core", "target_weight": 0.10, "name": "Invesco QQQ Trust"},
    {"ticker": "QUAL", "sleeve": "Core", "target_weight": 0.10, "name": "iShares MSCI USA Quality Factor"},
    # Satellite (35%): Active Alpha / Sector & Stock Picks
    {"ticker": "XLK", "sleeve": "Satellite", "target_weight": 0.10, "name": "Technology Select Sector SPDR"},
    {"ticker": "XLF", "sleeve": "Satellite", "target_weight": 0.08, "name": "Financial Select Sector SPDR"},
    {"ticker": "MSFT", "sleeve": "Satellite", "target_weight": 0.06, "name": "Microsoft Corp."},
    {"ticker": "NVDA", "sleeve": "Satellite", "target_weight": 0.06, "name": "NVIDIA Corp."},
    {"ticker": "BRK-B", "sleeve": "Satellite", "target_weight": 0.05, "name": "Berkshire Hathaway Inc."},
    # Cash / Dry Powder (10%): Short-Term US T-Bills
    {"ticker": "SGOV", "sleeve": "Cash", "target_weight": 0.10, "name": "iShares 0-3 Month Treasury Bond"},
]
