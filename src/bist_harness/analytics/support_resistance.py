import math

from .indicators import price_frame, result


def pivots(values, i, low):
    """At close i, test the center of the last five observations."""
    if i < 4:
        return False
    window = values.iloc[i-4:i+1]
    other = window.iloc[[0, 1, 3, 4]]
    if window.isna().any():
        return False
    return window.iloc[2] < other.min() if low else window.iloc[2] > other.max()


def level_events(f, tolerance):
    if not math.isfinite(tolerance) or not 0 <= tolerance < 1:
        raise ValueError("tolerance must be a fraction in [0,1)")
    zones = {"support": [], "resistance": []}
    events = []
    for i, bar in f.iterrows():
        for side, levels in zones.items():
            for level in levels:
                price = level["price"]
                if bar.low <= price*(1+tolerance) and bar.high >= price*(1-tolerance):
                    level["touches"] += 1
                    events.append(dict(kind=side+"_touch", event_date=bar.session_date,
                                       known_at=bar.session_date, **level))
            lows = side == "support"
            s = f.low if lows else f.high
            if pivots(s, i, lows):
                price = float(s[i-2])
                existing = next((z for z in levels if abs(price/z["price"]-1) <= tolerance), None)
                if existing is None:
                    existing = dict(price=price, touches=0, pivots=0)
                    levels.append(existing)
                existing["pivots"] += 1
                events.append(dict(kind=side+"_pivot", event_date=f.session_date[i-2],
                                   known_at=bar.session_date, **existing))
    return events


def find_support_resistance(series, tolerance):
    return result("find_support_resistance", level_events(price_frame(series, {}), tolerance),
                  {"tolerance": tolerance}, series)
