#rum_point.py
from src.visualizer import point_forecast
import json
res = point_forecast(-32.0, -56.0, "2025-12-31", method="climatology")
print(json.dumps(res, ensure_ascii=False, indent=2))
